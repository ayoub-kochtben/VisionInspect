"""Persistance de l'historique des inspections (SQLite via SQLModel)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine, inspect, text
from sqlmodel import Field, Session, SQLModel, create_engine, select


def utcnow() -> datetime:
    return datetime.now(UTC)


class InspectionRecord(SQLModel, table=True):
    __tablename__ = "inspections"

    id: str = Field(primary_key=True)
    kind: str = "image"  # image | video
    filename: str
    stored_path: str
    output_dir: str
    status: str = "pending"  # pending | running | done | failed
    current_step: str | None = None
    progress_note: str | None = None  # ex. « Image 3/12 » pour une vidéo
    steps_completed: str = ""  # liste séparée par des virgules
    error: str | None = None
    result_json: str | None = None
    anomaly_count: int = 0
    max_severity: str | None = None
    low_confidence: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class InspectionRepository:
    def __init__(self, database_url: str) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(database_url, connect_args=connect_args)
        SQLModel.metadata.create_all(self.engine)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Migration minimale : ajoute les colonnes apparues après la création de la base."""
        existing = {c["name"] for c in inspect(self.engine).get_columns("inspections")}
        table = InspectionRecord.__table__  # type: ignore[attr-defined]
        with self.engine.begin() as connection:
            for column in table.columns:
                if column.name not in existing:
                    column_type = column.type.compile(dialect=self.engine.dialect)
                    connection.execute(
                        text(f"ALTER TABLE inspections ADD COLUMN {column.name} {column_type}")
                    )

    def add(self, record: InspectionRecord) -> InspectionRecord:
        with Session(self.engine) as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def get(self, inspection_id: str) -> InspectionRecord | None:
        with Session(self.engine) as session:
            return session.get(InspectionRecord, inspection_id)

    def update(self, inspection_id: str, **fields: object) -> InspectionRecord | None:
        with Session(self.engine) as session:
            record = session.get(InspectionRecord, inspection_id)
            if record is None:
                return None
            for key, value in fields.items():
                setattr(record, key, value)
            record.updated_at = utcnow()
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def list(self, limit: int = 100) -> list[InspectionRecord]:
        with Session(self.engine) as session:
            statement = (
                select(InspectionRecord).order_by(InspectionRecord.created_at.desc()).limit(limit)  # type: ignore[attr-defined]
            )
            return list(session.exec(statement))

    def fail_unfinished(self, message: str) -> int:
        """Marque en échec les inspections interrompues (redémarrage du serveur)."""
        with Session(self.engine) as session:
            records = session.exec(
                select(InspectionRecord).where(
                    InspectionRecord.status.in_(["pending", "running"])  # type: ignore[attr-defined]
                )
            ).all()
            for record in records:
                record.status = "failed"
                record.error = message
                record.updated_at = utcnow()
                session.add(record)
            session.commit()
            return len(records)
