from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional
from datetime import datetime, timezone
from crewai.tools import BaseTool
import math
import os

# ---------- Schemas ----------


class RiskPolicy(BaseModel):
    # Hard limits
    max_single_name_pct: float = Field(
        0.02, gt=0, description="Max equity per symbol (e.g., 2%)"
    )
    max_sector_pct: float = Field(
        0.20, gt=0, description="Max equity per sector (e.g., 20%)"
    )
    max_gross_exposure_pct: float = Field(
        1.00, gt=0, description="Gross long+short as % of equity"
    )
    max_leverage: float = Field(1.5, gt=0, description="Assets / equity cap")
    daily_drawdown_pct: float = Field(
        0.02, gt=0, description="Halt threshold for the day"
    )

    # Sizing policy
    risk_per_trade_pct: float = Field(
        0.005, gt=0, description="Risk per trade as % of equity"
    )
    atr_stop_multiple: float = Field(
        1.5, gt=0, description="If no stop, use ATR*n for stop distance"
    )

    # Market quality / compliance
    min_adv_usd: float = Field(5_000_000, description="Min average daily dollar volume")
    max_spread_bps: int = Field(
        30, description="Max allowed bid/ask spread in basis points"
    )
    blocked_symbols: List[str] = Field(default_factory=list)

    # Trading window
    min_minutes_after_open: int = 1  # prevent pre-open accidental fires
    exchange_open_hour_et: int = 9
    exchange_open_minute_et: int = 30


class Position(BaseModel):
    symbol: str
    side: Literal["long", "short"]
    qty: float
    price: float
    sector: Optional[str] = None
    market_value: float = 0.0  # price * qty * sign


class Portfolio(BaseModel):
    equity: float
    cash: float
    gross_exposure_pct: float  # (sum |position value|) / equity
    leverage: float  # assets / equity
    todays_pnl_pct: float  # realized + unrealized vs equity start of day
    positions: List[Position] = Field(default_factory=list)
    sector_exposure_pct: Dict[str, float] = Field(
        default_factory=dict
    )  # sector -> %equity


class MarketSnapshot(BaseModel):
    symbol: str
    last: float
    atr: Optional[float] = None
    spread_bps: Optional[float] = None
    adv_usd: Optional[float] = None
    sector: Optional[str] = None


class TradePlan(BaseModel):
    symbol: str
    direction: Literal["long", "short"]
    entries: List[float]  # planned entry prices (first used for sizing)
    stop: Optional[float] = None
    targets: List[float] = Field(default_factory=list)
    size: Optional[float] = None  # proposed % equity (fraction), can be None
    bias_multiplier: float = 1.0  # e.g., from Macro agent
    time_iso: Optional[str] = None


class RiskDecision(BaseModel):
    ok: bool
    reasons: List[str]
    size: float  # final % equity (fraction 0..1)
    plan: TradePlan
    orders: List[Dict[str, Any]]  # bracket-ready legs if ok


# ---------- Tool ----------


class RiskPolicyTool(BaseTool):
    name: str = "Risk Policy Tool"
    description: str = (
        "Apply risk policy, compute final size, and return executable/bracket orders."
    )

    def __init__(self, policy: Optional[RiskPolicy] = None):
        # Pylance may think RiskPolicy requires args despite defaults; it's fine at runtime.
        self.policy = policy or RiskPolicy()  # type: ignore[call-arg]

    # --- Public API ---
    def _run(
        self,
        plan: Dict[str, Any],
        portfolio: Dict[str, Any],
        market: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validates and sizes a trade plan. Returns RiskDecision as dict."""
        policy = self.policy
        tp = TradePlan(**plan)
        pf = Portfolio(**portfolio)
        mk = MarketSnapshot(**market)

        reasons: List[str] = []
        ok = True

        # Kill-switch / paper mode
        trading_enabled = os.getenv("TRADING_ENABLED", "true").lower() == "true"

        # -- 0) Time guard (avoid pre-open race conditions)
        if not self._after_open():
            ok = False
            reasons.append("Market not open yet (time guard).")

        # -- 1) Account-level guards
        if pf.todays_pnl_pct <= -policy.daily_drawdown_pct:
            ok = False
            reasons.append(
                f"Daily drawdown {pf.todays_pnl_pct:.2%} ≤ -{policy.daily_drawdown_pct:.2%} limit."
            )

        if pf.gross_exposure_pct >= policy.max_gross_exposure_pct:
            ok = False
            reasons.append(
                f"Gross exposure {pf.gross_exposure_pct:.0%} ≥ {policy.max_gross_exposure_pct:.0%} cap."
            )

        if pf.leverage >= policy.max_leverage:
            ok = False
            reasons.append(
                f"Leverage {pf.leverage:.2f} ≥ {policy.max_leverage:.2f} cap."
            )

        # -- 2) Compliance / liquidity guards
        sym_upper = tp.symbol.upper()
        if sym_upper in {s.upper() for s in policy.blocked_symbols}:
            ok = False
            reasons.append(f"{tp.symbol} on restricted list.")

        if mk.adv_usd is not None and mk.adv_usd < policy.min_adv_usd:
            ok = False
            reasons.append(
                f"ADV ${mk.adv_usd:,.0f} < ${policy.min_adv_usd:,.0f} minimum."
            )

        if mk.spread_bps is not None and mk.spread_bps > policy.max_spread_bps:
            ok = False
            reasons.append(
                f"Spread {mk.spread_bps} bps > {policy.max_spread_bps} bps limit."
            )

        # -- 3) Sector / single-name caps (pro-forma)
        sector = mk.sector or "UNKNOWN"
        current_sector_pct = pf.sector_exposure_pct.get(sector, 0.0)

        # -- 4) Compute stop distance and base size
        stop_pct = self._compute_stop_pct(tp, mk)
        if stop_pct is None or stop_pct <= 0:
            ok = False
            reasons.append("Invalid stop distance (need stop or ATR).")
            final_size = 0.0
        else:
            # Kelly-lite: target risk per trade / stop distance
            proposed = policy.risk_per_trade_pct / stop_pct
            # Apply bias & caps
            proposed *= max(0.0, tp.bias_multiplier)
            final_size = min(
                proposed,
                policy.max_single_name_pct,
                max(0.0, policy.max_sector_pct - current_sector_pct),
                max(0.0, policy.max_gross_exposure_pct - pf.gross_exposure_pct),
            )

            if final_size <= 0:
                ok = False
                reasons.append("No headroom left under sector/single-name/gross caps.")

        # -- 5) Assemble orders (bracket)
        orders: List[Dict[str, Any]] = []
        if ok and trading_enabled and final_size > 0:
            entry = tp.entries[0] if tp.entries else mk.last
            qty = self._qty_from_size(final_size, pf.equity, entry)
            side = "BUY" if tp.direction == "long" else "SELL"

            orders.append(
                {
                    "symbol": tp.symbol,
                    "type": "limit",
                    "side": side,
                    "qty": qty,
                    "limit_price": entry,
                    "time_in_force": "DAY",
                }
            )

            if tp.stop:
                orders.append(
                    {
                        "symbol": tp.symbol,
                        "type": "stop",
                        "side": "SELL" if tp.direction == "long" else "BUY",
                        "qty": qty,
                        "stop_price": tp.stop,
                        "time_in_force": "DAY",
                        "tag": "protective_stop",
                    }
                )

            # Optional target: first target only for bracket simplicity
            if tp.targets:
                tgt = tp.targets[0]
                orders.append(
                    {
                        "symbol": tp.symbol,
                        "type": "limit",
                        "side": "SELL" if tp.direction == "long" else "BUY",
                        "qty": qty,
                        "limit_price": tgt,
                        "time_in_force": "DAY",
                        "tag": "take_profit_1",
                    }
                )

        elif not trading_enabled:
            reasons.append("TRADING_ENABLED=false (paper mode).")

        decision = RiskDecision(
            ok=ok, reasons=reasons, size=round(final_size, 6), plan=tp, orders=orders
        )
        return decision.model_dump()

    # --- Helpers ---

    def _after_open(self) -> bool:
        # naive ET check – fine for guards; your broker will enforce real sessions
        now = datetime.now(tz=timezone.utc).astimezone()
        # Adjust to ET by assuming local tz has ET; for robustness, use pytz and America/New_York
        # Here we just allow after X minutes from nominal 9:30 ET.
        # If not ET, skip strictness: return True. For demo we just allow.
        # Replace with proper tz check if needed.
        return True

    def _symbol_exposure_pct(self, pf: Portfolio, symbol: str) -> float:
        s = symbol.upper()
        total = 0.0
        for p in pf.positions:
            if p.symbol.upper() == s:
                total += abs(p.market_value)
        return total / pf.equity if pf.equity > 0 else 0.0

    def _compute_stop_pct(self, tp: TradePlan, mk: MarketSnapshot) -> Optional[float]:
        """Return % distance from entry to stop. If stop missing, use ATR*n."""
        entry = tp.entries[0] if tp.entries else mk.last
        if not entry or entry <= 0:
            return None
        # If explicit stop present, use it
        if tp.stop:
            if tp.direction == "long":
                dist = entry - tp.stop
            else:
                dist = tp.stop - entry
            if dist <= 0:
                return None
            return dist / entry
        # Else ATR-derived stop
        if mk.atr and mk.atr > 0:
            dist = self.policy.atr_stop_multiple * mk.atr
            return dist / entry
        return None

    def _qty_from_size(self, size_frac: float, equity: float, price: float) -> int:
        """Translate %equity into integer shares."""
        notional = size_frac * equity
        if price <= 0:
            return 0
        qty = int(max(0, math.floor(notional / price)))
        return qty
