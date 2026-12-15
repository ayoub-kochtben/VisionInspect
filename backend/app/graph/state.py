"""État partagé du graphe LangGraph et modèles de données des agents."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from app.domain import Severity


class Detection(BaseModel):
    id: str
    label: str  # ex. "longitudinal_crack", "pothole", "alligator_crack"
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 en pixels (image prétraitée)
    area_px: int
    length_px: int | None = None
    # "detector" : YOLO / OpenCV ; "vlm" : localisé par le modèle de vision en repli,
    # quand le détecteur ne trouve rien (sa confiance n'est alors pas un score mesuré)
    source: Literal["detector", "vlm"] = "detector"


class Anomaly(Detection):
    severity: Severity | None = None
    severity_reason: str | None = None
    timestamp: float | None = None  # position dans la vidéo (secondes), sinon None


class Reference(BaseModel):
    source: str  # nom du document
    page: int | None = None
    excerpt: str
    score: float


class Recommendation(BaseModel):
    anomaly_id: str
    action: str
    delay: str | None = None
    priority: int = Field(ge=1, le=4)
    sources: list[str] = Field(default_factory=list)
    quote: str | None = None  # extrait cité mot pour mot (vérifié par l'évaluation)
    grounded: bool = True  # False => « aucune référence trouvée dans la base »


class EvaluationIssue(BaseModel):
    check: str
    message: str
    blocking: bool = True
    target: Literal["classification", "rag"] | None = None
    anomaly_id: str | None = None


class InspectionState(TypedDict, total=False):
    inspection_id: str
    image_path: str
    source_filename: str | None
    output_dir: str
    image_size: tuple[int, int] | None  # (largeur, hauteur) de l'image prétraitée
    annotated_image_path: str | None
    image_description: str | None  # sortie VLM
    detections: list[Detection]
    anomalies: list[Anomaly]
    references: dict[str, list[Reference]]  # clé = id d'anomalie
    recommendations: list[dict[str, Any]]
    evaluation: dict[str, Any] | None  # {"valid", "issues", "target"}
    retry_count: int
    low_confidence: bool
    report_html_path: str | None
    report_pdf_path: str | None
    errors: list[str]
    current_step: str | None


def initial_state(
    inspection_id: str,
    image_path: str,
    output_dir: str,
    source_filename: str | None = None,
) -> InspectionState:
    return InspectionState(
        inspection_id=inspection_id,
        image_path=image_path,
        source_filename=source_filename,
        output_dir=output_dir,
        image_size=None,
        annotated_image_path=None,
        image_description=None,
        detections=[],
        anomalies=[],
        references={},
        recommendations=[],
        evaluation=None,
        retry_count=0,
        low_confidence=False,
        report_html_path=None,
        report_pdf_path=None,
        errors=[],
        current_step=None,
    )
