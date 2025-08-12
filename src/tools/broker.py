from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional
from datetime import datetime, timezone
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pathlib import Path

import os
from alpaca_trade_api.rest import REST


class BrokerTool(BaseTool):
    name: str = "Broker Tool"
    description: str = "Place/cancel/replace orders on Alpaca paper trading."

    def __init__(self):
        # Get the root directory (parent of current file's folder)
        root_dir = Path(__file__).resolve().parent.parent
        # Load the .env file from root
        load_dotenv(root_dir / ".env")
        self.api = REST(
            key_id=os.getenv("ALPACA_KEY_ID") or "",  # type: ignore[arg-type]
            secret_key=os.getenv("ALPACA_SECRET_KEY") or "",  # type: ignore[arg-type]
            base_url="https://paper-api.alpaca.markets/v2",  # type: ignore[arg-type]
        )

    def _run(self, order: dict):
        side = (order.get("side") or "").lower()
        symbol = str(order.get("symbol") or "")
        qty = float(order.get("qty") or 0)
        order_type = str(order.get("type", "market"))
        time_in_force = str(order.get("time_in_force", "day"))
        limit_price = str(order.get("limit_price") or "")

        resp = self.api.submit_order(
            symbol=symbol,
            qty=qty,
            side=side,
            type=order_type,
            time_in_force=time_in_force,
            limit_price=limit_price,
        )
        return getattr(resp, "_raw", None)
