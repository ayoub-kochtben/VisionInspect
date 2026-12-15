"""Modèles Pydantic des requêtes / réponses de l'API."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from app.graph.workflow import STEPS
from app.services.db import InspectionRecord

Status = Literal["pending", "running", "done", "failed"]


class InspectionCreated(BaseModel):
    id: str
    status: Status


class InspectionSummary(BaseModel):
    id: str
    kind: str
    filename: str
    status: Status
    current_step: str | None
    anomaly_count: int
    max_severity: str | None
    low_confidence: bool
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: InspectionRecord) -> InspectionSummary:
        return cls(
            id=record.id,
            kind=record.kind,
            filename=record.filename,
            status=record.status,  # type: ignore[arg-type]
            current_step=record.current_step,
            anomaly_count=record.anomaly_count,
            max_severity=record.max_severity,
            low_confidence=record.low_confidence,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class InspectionDetail(InspectionSummary):
    progress_note: str | None
    steps: list[str]
    steps_completed: list[str]
    error: str | None
    result: dict[str, Any] | None

    @classmethod
    def from_record(cls, record: InspectionRecord) -> InspectionDetail:
        summary = InspectionSummary.from_record(record)
        return cls(
            **summary.model_dump(),
            progress_note=record.progress_note,
            steps=list(STEPS),
            steps_completed=[s for s in record.steps_completed.split(",") if s],
            error=record.error,
            result=json.loads(record.result_json) if record.result_json else None,
        )


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    mock_llm: bool
    components_loaded: bool
    detector: str | None = None
    llm: str | None = None
    documents_indexed: int | None = None
