"""Orchestration d'une inspection : validation, exécution du graphe, persistance."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np

from app.agents.report_agent import ReportAgent
from app.config import Settings
from app.domain import SEVERITY_ORDER, severity_rank
from app.graph.state import InspectionState, initial_state
from app.graph.workflow import (
    STEPS,
    Agents,
    Components,
    build_agents,
    build_components,
    build_workflow,
)
from app.logging_utils import get_logger
from app.services.db import InspectionRecord, InspectionRepository
from app.services.video import (
    ALLOWED_VIDEO_TYPES,
    Frame,
    VideoError,
    aggregate,
    extract_frames,
    sniff_video_type,
)

logger = get_logger("service")

ALLOWED_IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


class UploadError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sniff_image_type(data: bytes) -> str | None:
    """Type MIME réel d'après les octets de signature (pas l'extension)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def serialize_state(state: InspectionState) -> dict[str, Any]:
    """Résultat JSON exposé par l'API (sans chemins locaux)."""
    return {
        "image_size": list(state["image_size"]) if state.get("image_size") else None,
        "image_description": state.get("image_description"),
        "detections": [d.model_dump() for d in state.get("detections", [])],
        "anomalies": [a.model_dump() for a in state.get("anomalies", [])],
        "references": {
            key: [ref.model_dump() for ref in refs]
            for key, refs in state.get("references", {}).items()
        },
        "recommendations": state.get("recommendations", []),
        "evaluation": state.get("evaluation"),
        "retry_count": state.get("retry_count", 0),
        "low_confidence": state.get("low_confidence", False),
        "errors": state.get("errors", []),
        "has_annotated_image": bool(state.get("annotated_image_path")),
        "has_report": bool(state.get("report_pdf_path")),
    }


def max_severity(anomalies: list[Any]) -> str | None:
    ranks = [severity_rank(getattr(a, "severity", None)) for a in anomalies]
    best = max(ranks, default=-1)
    return SEVERITY_ORDER[best] if best >= 0 else None


class InspectionService:
    def __init__(
        self,
        settings: Settings,
        repository: InspectionRepository | None = None,
        components_factory: Callable[[], Components] | None = None,
        agents_factory: Callable[[Components], Agents] | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository or InspectionRepository(settings.resolved_database_url)
        self.upload_dir = settings.resolve(settings.upload_dir)
        self.output_root = settings.resolve(settings.output_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._components_factory = components_factory or (lambda: build_components(settings))
        self._agents_factory = agents_factory or (lambda c: build_agents(settings, c))
        self._components: Components | None = None
        self._lock = threading.Lock()

    # -- dépendances -------------------------------------------------------------

    @property
    def components(self) -> Components:
        with self._lock:
            if self._components is None:
                self._components = self._components_factory()
            return self._components

    @property
    def components_loaded(self) -> bool:
        return self._components is not None

    # -- création ------------------------------------------------------------------

    def validate_image(self, data: bytes, content_type: str | None) -> str:
        if not data:
            raise UploadError("Fichier vide.")
        if len(data) > self.settings.max_upload_bytes:
            raise UploadError(
                f"Fichier trop volumineux (max {self.settings.max_upload_mb} Mo).", 413
            )
        if content_type and content_type not in ALLOWED_IMAGE_TYPES:
            raise UploadError("Type de fichier non supporté (JPEG, PNG ou WEBP attendu).", 415)
        real_type = sniff_image_type(data)
        if real_type is None:
            raise UploadError(
                "Le contenu du fichier n'est pas une image JPEG, PNG ou WEBP valide.", 415
            )
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            raise UploadError("Image illisible ou corrompue.", 422)
        return real_type

    def create(
        self, data: bytes, filename: str | None, content_type: str | None
    ) -> InspectionRecord:
        real_type = self.validate_image(data, content_type)
        inspection_id = uuid.uuid4().hex
        stored = self.upload_dir / f"{inspection_id}{ALLOWED_IMAGE_TYPES[real_type]}"
        stored.write_bytes(data)
        output_dir = self.output_root / inspection_id
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename or "image").name[:200]
        record = InspectionRecord(
            id=inspection_id,
            filename=safe_name,
            stored_path=str(stored),
            output_dir=str(output_dir),
        )
        return self.repository.add(record)

    # -- exécution -----------------------------------------------------------------

    def _tracked(
        self, inspection_id: str, name: str, node: Any, accumulated: dict[str, Any]
    ) -> Any:
        def run(state: InspectionState) -> dict[str, Any]:
            self.repository.update(inspection_id, current_step=name)
            update = node(state)
            accumulated.update(update)
            record = self.repository.get(inspection_id)
            done = [s for s in (record.steps_completed.split(",") if record else []) if s]
            if name not in done:
                done.append(name)
            self.repository.update(inspection_id, steps_completed=",".join(done))
            return update

        return run

    def run(self, inspection_id: str) -> None:
        """Exécute le graphe (appelé en tâche de fond)."""
        record = self.repository.get(inspection_id)
        if record is None:
            return
        self.repository.update(inspection_id, status="running", current_step="vision")
        state = initial_state(
            inspection_id, record.stored_path, record.output_dir, source_filename=record.filename
        )
        accumulated: dict[str, Any] = dict(state)
        try:
            agents = self._agents_factory(self.components)
            tracked = Agents(
                **{
                    name: self._tracked(inspection_id, name, getattr(agents, name), accumulated)
                    for name in STEPS
                }
            )
            final: InspectionState = build_workflow(tracked).invoke(state)
            self.repository.update(
                inspection_id,
                status="done",
                current_step=None,
                result_json=json.dumps(serialize_state(final), ensure_ascii=False),
                anomaly_count=len(final.get("anomalies", [])),
                max_severity=max_severity(final.get("anomalies", [])),
                low_confidence=bool(final.get("low_confidence")),
            )
        except Exception as exc:  # un échec n'écrase pas les résultats déjà obtenus
            logger.exception("inspection_failed", extra={"data": {"id": inspection_id}})
            partial = serialize_state(accumulated)  # type: ignore[arg-type]
            current = self.repository.get(inspection_id)
            step = current.current_step if current else None
            self.repository.update(
                inspection_id,
                status="failed",
                error=f"Échec à l'étape « {step} » : {exc}",
                result_json=json.dumps(partial, ensure_ascii=False),
                anomaly_count=len(accumulated.get("anomalies", [])),
            )

    # -- vidéo (phase 9) ------------------------------------------------------------

    def create_video(
        self, source: BinaryIO, filename: str | None, content_type: str | None
    ) -> InspectionRecord:
        """Enregistre une vidéo par blocs (taille limitée) puis vérifie son type réel."""
        if content_type and content_type not in ALLOWED_VIDEO_TYPES:
            raise UploadError("Type de vidéo non supporté (MP4, MOV, AVI ou WEBM attendu).", 415)
        limit = self.settings.max_video_upload_mb * 1024 * 1024
        inspection_id = uuid.uuid4().hex
        temporary = self.upload_dir / f"{inspection_id}.part"
        size = 0
        header = b""
        with open(temporary, "wb") as handle:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    handle.close()
                    temporary.unlink(missing_ok=True)  # fichier temporaire créé par ce service
                    raise UploadError(
                        f"Vidéo trop volumineuse (max {self.settings.max_video_upload_mb} Mo).",
                        413,
                    )
                if len(header) < 16:
                    header += chunk[:16]
                handle.write(chunk)
        real_type = sniff_video_type(header)
        if size == 0 or real_type is None:
            temporary.unlink(missing_ok=True)
            raise UploadError("Le contenu du fichier n'est pas une vidéo MP4/MOV/AVI/WEBM.", 415)
        stored = temporary.with_suffix(ALLOWED_VIDEO_TYPES[real_type])
        temporary.rename(stored)
        output_dir = self.output_root / inspection_id
        output_dir.mkdir(parents=True, exist_ok=True)
        record = InspectionRecord(
            id=inspection_id,
            kind="video",
            filename=Path(filename or "video").name[:200],
            stored_path=str(stored),
            output_dir=str(output_dir),
        )
        return self.repository.add(record)

    def run_video(self, inspection_id: str) -> None:
        """Extrait les images clés, exécute le graphe sur chacune, agrège un rapport unique."""
        record = self.repository.get(inspection_id)
        if record is None:
            return
        output_dir = Path(record.output_dir)
        update = self.repository.update
        update(
            inspection_id,
            status="running",
            current_step="vision",
            progress_note="Extraction des images clés…",
        )
        try:
            frames, duration = extract_frames(
                Path(record.stored_path),
                output_dir / "frames",
                self.settings.video_frames_per_second,
                self.settings.video_max_frames,
            )
            agents = self._agents_factory(self.components)
            per_frame = Agents(
                vision=agents.vision,
                classification=agents.classification,
                rag=agents.rag,
                evaluation=agents.evaluation,
                report=lambda state: {"current_step": "report"},  # rapport agrégé à la fin
            )
            results: list[tuple[Frame, InspectionState]] = []
            failures: list[str] = []
            for frame in frames:
                note = f"Image {frame.index}/{len(frames)} (t = {frame.timestamp:.1f} s)"
                tracked = Agents(
                    **{
                        name: self._noted(inspection_id, name, note, getattr(per_frame, name))
                        for name in STEPS
                    }
                )
                frame_dir = output_dir / "frames" / f"{frame.index:03d}"
                frame_dir.mkdir(parents=True, exist_ok=True)
                state = initial_state(
                    inspection_id, str(frame.path), str(frame_dir), record.filename
                )
                try:
                    results.append((frame, build_workflow(tracked).invoke(state)))
                except Exception as exc:  # une image en échec n'arrête pas la vidéo
                    failures.append(f"[t = {frame.timestamp:.1f} s] image ignorée : {exc}")
            if not results:
                raise VideoError("Aucune image de la vidéo n'a pu être analysée.")

            update(
                inspection_id,
                steps_completed="vision,classification,rag,evaluation",
                current_step="report",
                progress_note="Agrégation du rapport…",
            )
            base = initial_state(
                inspection_id, record.stored_path, str(output_dir), record.filename
            )
            merged, extra = aggregate(
                results, base, duration, self.settings.video_frames_per_second
            )
            merged["errors"] = merged.get("errors", []) + failures
            reporter = agents.report if isinstance(agents.report, ReportAgent) else None
            reporter = reporter or ReportAgent(
                {
                    "detector": "?",
                    "llm": "?",
                    "mock": self.settings.use_mock_llm,
                    "max_retries": self.settings.max_eval_retries,
                }
            )
            merged.update(reporter.render(merged, extra["montage_path"]))
            merged.pop("_pdf_engine", None)  # type: ignore[misc]
            result = serialize_state(merged)
            result["frames"] = extra["frames"]
            result["duration"] = duration
            result["image_size"] = None  # la planche ne correspond pas aux coordonnées des boîtes
            update(
                inspection_id,
                status="done",
                current_step=None,
                progress_note=f"{len(results)} image(s) analysée(s) sur {duration:.1f} s",
                steps_completed=",".join(STEPS),
                result_json=json.dumps(result, ensure_ascii=False),
                anomaly_count=len(merged.get("anomalies", [])),
                max_severity=max_severity(merged.get("anomalies", [])),
                low_confidence=bool(merged.get("low_confidence")),
            )
        except Exception as exc:
            logger.exception("video_inspection_failed", extra={"data": {"id": inspection_id}})
            update(inspection_id, status="failed", error=f"Échec de l'analyse vidéo : {exc}")

    def _noted(self, inspection_id: str, name: str, note: str, node: Any) -> Any:
        def run(state: InspectionState) -> dict[str, Any]:
            self.repository.update(inspection_id, current_step=name, progress_note=note)
            return node(state)  # type: ignore[no-any-return]

        return run

    # -- lecture -------------------------------------------------------------------

    def get(self, inspection_id: str) -> InspectionRecord | None:
        return self.repository.get(inspection_id)

    def list(self, limit: int = 100) -> list[InspectionRecord]:
        return self.repository.list(limit)

    def output_file(self, inspection_id: str, name: str) -> Path | None:
        record = self.repository.get(inspection_id)
        if record is None:
            return None
        path = Path(record.output_dir) / name
        return path if path.is_file() else None
