from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field, field_validator
from crewai.tools import BaseTool
from datetime import datetime, timezone
import json
import os
import uuid
import pathlib
import backoff

# -------------------- Models --------------------

Kind = Literal[
    "event",  # incoming trigger/event payload
    "plan",  # strategist plan
    "risk_decision",  # risk tool decision (ok/reasons/size)
    "order",  # submitted order request
    "fill",  # broker fill/ack
    "metric",  # computed stats
    "note",  # freeform notes
    "error",  # exception trace, etc.
]


class JournalRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = Field(..., description="Logical run correlation id")
    symbol: Optional[str] = Field(None, description="Ticker symbol if applicable")
    agent: Optional[str] = Field(None, description="Which agent wrote this")
    kind: Kind
    payload: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @field_validator("run_id")
    @classmethod
    def _validate_run_id(cls, v: str) -> str:
        return v


# -------------------- Tool --------------------


class JournalTool(BaseTool):
    """
    Persist structured records (plans, decisions, orders, fills, notes) to a JSONL file.
    Path is set via JOURNAL_PATH env var or defaults to ./data/journal.jsonl
    """

    name: str = "Journal Tool"
    description: str = (
        "Write structured journal entries to a JSONL file for audits and post-mortems."
    )

    def __init__(self):
        super().__init__(
            name="Journal Tool",
            description="Write structured journal entries to a JSONL file for audits and post-mortems.",
        )
        self._path = pathlib.Path(os.getenv("JOURNAL_PATH", "./data/journal.jsonl"))
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _run(self, record: Dict[str, Any]) -> Dict[str, Any]:
        rec = self._coerce_record(record)
        self._write_jsonl(rec)
        return {"ok": True, "path": str(self._path), "id": rec.id, "run_id": rec.run_id}

    # --- helpers to create common record shapes ---
    @staticmethod
    def new_run_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def from_event(
        run_id: str, event: Dict[str, Any], tags: List[str] | None = None
    ) -> Dict[str, Any]:
        return JournalRecord(
            run_id=run_id,
            kind="event",
            symbol=event.get("symbol"),
            payload=event,
            tags=tags or [],
            agent="system",
        ).model_dump()

    @staticmethod
    def from_plan(
        run_id: str, symbol: str, plan: Dict[str, Any], tags: List[str] | None = None
    ) -> Dict[str, Any]:
        return JournalRecord(
            run_id=run_id,
            kind="plan",
            symbol=symbol,
            payload=plan,
            tags=tags or [],
            agent="manager",
        ).model_dump()

    @staticmethod
    def from_risk_decision(
        run_id: str,
        symbol: str,
        decision: Dict[str, Any],
        tags: List[str] | None = None,
    ) -> Dict[str, Any]:
        return JournalRecord(
            run_id=run_id,
            kind="risk_decision",
            symbol=symbol,
            payload=decision,
            tags=tags or [],
            agent="risk_analyst",
        ).model_dump()

    @staticmethod
    def from_order(
        run_id: str,
        symbol: str,
        order: Dict[str, Any],
        agent: str = "Executioner",
        tags: List[str] | None = None,
    ) -> Dict[str, Any]:
        return JournalRecord(
            run_id=run_id,
            kind="order",
            symbol=symbol,
            agent=agent,
            payload=order,
            tags=tags or [],
        ).model_dump()

    @staticmethod
    def from_fill(
        run_id: str, symbol: str, fill: Dict[str, Any], tags: List[str] | None = None
    ) -> Dict[str, Any]:
        return JournalRecord(
            run_id=run_id,
            kind="fill",
            symbol=symbol,
            payload=fill,
            tags=tags or [],
            agent="broker",
        ).model_dump()

    @staticmethod
    def from_error(
        run_id: str,
        symbol: Optional[str],
        err: str,
        extra: Dict[str, Any] | None = None,
        tags: List[str] | None = None,
    ) -> Dict[str, Any]:
        payload = {"error": err, **(extra or {})}
        return JournalRecord(
            run_id=run_id,
            kind="error",
            symbol=symbol,
            payload=payload,
            tags=tags or [],
            agent="system",
        ).model_dump()

    # --- internals ---
    def _coerce_record(self, data: Dict[str, Any]) -> JournalRecord:
        if "run_id" not in data or "kind" not in data:
            raise ValueError("JournalTool requires at least 'run_id' and 'kind'")
        return JournalRecord(**data)

    @backoff.on_exception(
        backoff.expo, Exception, max_tries=3, jitter=backoff.full_jitter
    )
    def _write_jsonl(self, rec: JournalRecord) -> None:
        line = json.dumps(rec.model_dump(), ensure_ascii=False)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
