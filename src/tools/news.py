from typing import List, Optional, Dict, Any, Literal, Mapping, Sequence
from pydantic import BaseModel, Field, field_validator
from datetime import datetime, timezone
from crewai.tools import BaseTool
import yfinance as yf


class YFNewsTool(BaseTool):
    name: str = "Yahoo Finance News Tool"
    description: str = "Fetch news from yahoo finance related to one or more tickers"

    def _run(
        self, symbols: List[str], limit: int = 10
    ) -> Dict[str, List[Dict[str, Any]]]:
        news_per_symbol = {symbol: yf.Ticker(symbol).news for symbol in symbols}
        out = {}
        for symbol in symbols:
            articles = news_per_symbol[symbol]
            out[symbol] = []
            for article in articles:
                out[symbol].append(
                    {
                        "symbol": symbol,
                        "title": article.get("title"),
                        "publisher": article.get("publisher"),
                        "link": article.get("link"),
                        "uuid": article.get("uuid"),
                        "type": article.get("type"),
                        "related": article.get("relatedTickers"),
                        "published_at": datetime.fromtimestamp(
                            article.get("providerPublishTime", 0), tz=timezone.utc
                        ).isoformat(),
                    }
                )
        return out
