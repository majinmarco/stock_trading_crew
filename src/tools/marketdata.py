# pyproject deps: crewai>=0.51 pydantic>=2 alpaca-py>=0.21 backoff>=2 pandas>=2
from typing import List, Optional, Dict, Any, Literal, Sequence, Tuple, cast
from pydantic import BaseModel, Field, field_validator
from crewai.tools import BaseTool
import pandas as pd
from pandas import DatetimeIndex
import backoff
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# Alpaca Data API v2
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import Adjustment, DataFeed

# ---------- Input / Output Schemas ----------

# Keep only Alpaca-native granularities (no emulation)
ValidIntervals = Literal["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]
ValidPeriods = Literal[
    "1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"
]


class MarketDataRequest(BaseModel):
    tickers: List[str] = Field(..., description="e.g. ['AAPL','MSFT']")
    period: ValidPeriods = Field("1mo", description="Lookback window")
    interval: ValidIntervals = Field("1d", description="Bar interval")
    auto_adjust: bool = Field(True, description="Adjust for splits/dividends")
    prepost: bool = Field(False, description="Include pre/post for intraday intervals")
    fields: Optional[
        List[Literal["open", "high", "low", "close", "adj_close", "volume"]]
    ] = None
    max_rows: int = Field(5000, ge=1, le=200000)

    @field_validator("tickers")
    @classmethod
    def _normalize_tickers(cls, v: List[str]) -> List[str]:
        uniq: List[str] = []
        for t in v:
            t2 = t.strip().upper()
            if t2 and t2 not in uniq:
                uniq.append(t2)
        if not uniq:
            raise ValueError("Provide at least one valid ticker")
        return uniq


class Bar(BaseModel):
    ts: str
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    adj_close: Optional[float] = None
    volume: Optional[float] = None


class TickerResult(BaseModel):
    ticker: str
    items: List[Bar] = Field(default_factory=list)
    error: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict)


class MarketDataResponse(BaseModel):
    results: List[TickerResult]
    note: Optional[str] = None


# ---------- Helpers ----------

ET = ZoneInfo("America/New_York")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _period_to_start_end(period: ValidPeriods) -> Tuple[datetime, datetime]:
    now = _now_utc()
    if period == "1d":
        start = now - timedelta(days=2)
    elif period == "5d":
        start = now - timedelta(days=8)
    elif period == "1mo":
        start = now - timedelta(days=35)
    elif period == "3mo":
        start = now - timedelta(days=110)
    elif period == "6mo":
        start = now - timedelta(days=220)
    elif period == "1y":
        start = now - timedelta(days=370)
    elif period == "2y":
        start = now - timedelta(days=2 * 370)
    elif period == "5y":
        start = now - timedelta(days=5 * 370)
    elif period == "10y":
        start = now - timedelta(days=10 * 370)
    elif period == "ytd":
        start = datetime(now.year, 1, 1, tzinfo=timezone.utc)
    else:  # "max"
        start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return start, now


def _interval_to_timeframe(interval: ValidIntervals) -> TimeFrame:
    return {
        "1m": TimeFrame(1, cast(TimeFrameUnit, TimeFrameUnit.Minute)),
        "5m": TimeFrame(5, cast(TimeFrameUnit, TimeFrameUnit.Minute)),
        "15m": TimeFrame(15, cast(TimeFrameUnit, TimeFrameUnit.Minute)),
        "30m": TimeFrame(30, cast(TimeFrameUnit, TimeFrameUnit.Minute)),
        "1h": TimeFrame(1, cast(TimeFrameUnit, TimeFrameUnit.Hour)),
        "1d": TimeFrame(1, cast(TimeFrameUnit, TimeFrameUnit.Day)),
        "1wk": TimeFrame(1, cast(TimeFrameUnit, TimeFrameUnit.Week)),
        "1mo": TimeFrame(1, cast(TimeFrameUnit, TimeFrameUnit.Month)),
    }[interval]


def _filter_regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep 09:30–16:00 ET bars for intraday."""
    if df.empty:
        return df
    local = df.copy()

    # Ensure DatetimeIndex with tz
    idx = cast(DatetimeIndex, DatetimeIndex(local.index))
    if idx.tz is None:
        idx = cast(DatetimeIndex, idx.tz_localize(timezone.utc))
    local.index = cast(DatetimeIndex, idx.tz_convert(ET))

    intraday = local.between_time("09:30", "16:00")

    # Convert back to UTC safely
    idx2 = cast(DatetimeIndex, DatetimeIndex(intraday.index))
    if idx2.tz is None:
        idx2 = cast(DatetimeIndex, idx2.tz_localize(ET))
    intraday.index = cast(DatetimeIndex, idx2.tz_convert(timezone.utc))
    return intraday


def _bars_to_df(bars_map) -> Dict[str, pd.DataFrame]:
    """Convert symbol->list[Bar] to per-symbol DataFrame with UTC index."""
    out: Dict[str, pd.DataFrame] = {}
    for sym, bars in bars_map.items():
        if not bars:
            out[sym] = pd.DataFrame()
            continue
        rows = []
        for b in bars:
            ts_val: Any = getattr(b, "timestamp", None)
            ts = pd.to_datetime(ts_val, utc=True)
            rows.append(
                {
                    "ts": ts,
                    "open": float(b.open)
                    if getattr(b, "open", None) is not None
                    else None,
                    "high": float(b.high)
                    if getattr(b, "high", None) is not None
                    else None,
                    "low": float(b.low)
                    if getattr(b, "low", None) is not None
                    else None,
                    "close": float(b.close)
                    if getattr(b, "close", None) is not None
                    else None,
                    "volume": float(b.volume)
                    if getattr(b, "volume", None) is not None
                    else None,
                }
            )
        df = pd.DataFrame(rows).set_index("ts").sort_index()
        out[sym] = df
    return out


# ---------- The Tool ----------


class FetchMarketDataTool(BaseTool):
    """
    Retrieve OHLCV bars from Alpaca Data API v2 for one or more tickers.
    Only uses Alpaca-native intervals; no resampling or emulation.
    """

    name: str = "fetch_market_data"
    description: str = (
        "Fetch OHLCV bars from Alpaca Data API v2 for 1..N tickers. "
        "Intervals: 1m,5m,15m,30m,1h,1d,1wk,1mo. "
        "Auto-adjust (splits/dividends) and optional regular-hours-only filtering. "
        "Returns per-ticker typed rows with ISO timestamps."
    )
    args_schema = MarketDataRequest

    def _client(self) -> StockHistoricalDataClient:
        key = os.getenv("APCA_API_KEY_ID")
        secret = os.getenv("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("Missing APCA_API_KEY_ID / APCA_API_SECRET_KEY in env")
        return StockHistoricalDataClient(key, secret)

    @backoff.on_exception(
        backoff.expo, Exception, max_tries=3, jitter=backoff.full_jitter
    )
    def _download(self, req: MarketDataRequest) -> Dict[str, pd.DataFrame]:
        tf = _interval_to_timeframe(req.interval)
        start, end = _period_to_start_end(req.period)

        client = self._client()
        adjustment = Adjustment.ALL if req.auto_adjust else Adjustment.RAW

        bars_req = StockBarsRequest(
            symbol_or_symbols=req.tickers,
            timeframe=tf,
            start=start,
            end=end,
            adjustment=adjustment,
            feed=DataFeed.IEX,  # use SIP if you have it
        )
        bars = client.get_stock_bars(bars_req)
        df_map = _bars_to_df(bars)

        # Filter regular session for intraday if prepost=False
        if req.interval in {"1m", "5m", "15m", "30m", "1h"} and not req.prepost:
            for sym in df_map.keys():
                df_map[sym] = _filter_regular_hours(df_map[sym])

        # Add adj_close field: when adjusted, close is already adjusted; mirror into adj_close
        for sym, df in df_map.items():
            if df.empty:
                continue
            df["adj_close"] = df["close"] if req.auto_adjust else None

        return df_map

    def _row_to_payload(self, row: pd.Series) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for k in ("open", "high", "low", "close", "adj_close", "volume"):
            v = row.get(k, pd.NA)
            out[k] = None if pd.isna(v) else float(v)
        return out

    def _run(
        self,
        tickers: List[str],
        period: ValidPeriods = "1mo",
        interval: ValidIntervals = "1d",
        auto_adjust: bool = True,
        prepost: bool = False,
        fields: Optional[
            List[Literal["open", "high", "low", "close", "adj_close", "volume"]]
        ] = None,
        max_rows: int = 5000,
    ) -> Dict[str, Any]:
        req = MarketDataRequest(
            tickers=tickers,
            period=period,
            interval=interval,
            auto_adjust=auto_adjust,
            prepost=prepost,
            fields=fields,
            max_rows=max_rows,
        )

        try:
            df_map = self._download(req)
        except Exception as e:
            return MarketDataResponse(
                results=[TickerResult(ticker=t, error=str(e)) for t in req.tickers],
                note="Alpaca data fetch failed",
            ).model_dump()

        results: List[TickerResult] = []
        desired_cols: Sequence[str] = fields or (
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
        )

        for t in req.tickers:
            df = df_map.get(t, pd.DataFrame())
            if df.empty:
                results.append(TickerResult(ticker=t, error="No data returned"))
                continue

            keep = [c for c in desired_cols if c in df.columns]
            sub = df[keep] if keep else df

            if len(sub) > req.max_rows:
                sub = sub.iloc[-req.max_rows :]

            items = []
            for ts, row in sub.iterrows():
                ts_obj = pd.to_datetime(cast(Any, ts), utc=True)
                ts_iso = ts_obj.to_pydatetime().isoformat()
                payload = self._row_to_payload(row)
                items.append(Bar(ts=ts_iso, **payload))

            meta = {
                "rows": len(items),
                "period": req.period,
                "interval": req.interval,
                "auto_adjust": req.auto_adjust,
                "prepost": req.prepost,
                "source": "alpaca-data-v2",
            }
            results.append(TickerResult(ticker=t, items=items, meta=meta))

        return MarketDataResponse(results=results).model_dump()
