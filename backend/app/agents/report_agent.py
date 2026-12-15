"""Report Agent : image annotée par gravité + rapport HTML et PDF."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.agents.vision_agent import draw_annotations
from app.graph.state import Anomaly, InspectionState, Reference
from app.logging_utils import agent_step, get_logger
from app.reports.generator import html_to_pdf, image_data_uri, render_html
from app.vision.preprocess import ImageLoadError, load_image, preprocess, save_image

logger = get_logger("agent.report")


def zone_of(bbox: tuple[int, int, int, int], image_size: tuple[int, int]) -> str:
    """Position lisible d'une boîte dans une grille 3x3."""
    width, height = image_size
    cx = (bbox[0] + bbox[2]) / 2 / max(width, 1)
    cy = (bbox[1] + bbox[3]) / 2 / max(height, 1)
    rows = ("haut", "centre", "bas")
    cols = ("gauche", "centre", "droite")
    row, col = rows[min(int(cy * 3), 2)], cols[min(int(cx * 3), 2)]
    return "centre" if row == col == "centre" else f"{row} {col}".replace("centre centre", "centre")


def excerpt_groups(
    references: dict[str, list[Reference]],
    recommendations: list[dict[str, Any]],
    anomalies: list[Anomaly],
) -> list[dict[str, Any]]:
    """Pour chaque anomalie (ordre des recommandations), les extraits trouvés par la
    recherche et transmis au LLM, numérotés comme il les a reçus."""
    labels = {a.id: a.label for a in anomalies}
    groups = []
    for reco in recommendations:
        anomaly_id = reco.get("anomaly_id") or ""
        cited = set(reco.get("sources") or [])
        groups.append(
            {
                "anomaly_id": anomaly_id,
                "label": labels.get(anomaly_id, ""),
                "excerpts": [
                    {
                        "index": index,
                        "source": ref.source,
                        "page": ref.page,
                        "score": ref.score,
                        "cited": ref.source in cited,
                        "text": ref.excerpt.replace("**", ""),
                    }
                    for index, ref in enumerate(references.get(anomaly_id, []), start=1)
                ],
            }
        )
    return groups


class ReportAgent:
    def __init__(self, meta: dict[str, Any], max_image_side: int = 1280) -> None:
        self.meta = meta
        self.max_image_side = max_image_side

    def _annotate(self, state: InspectionState, anomalies: list[Anomaly]) -> str | None:
        output_dir = Path(state["output_dir"])
        processed = output_dir / "processed.jpg"
        try:
            image = (
                load_image(processed)
                if processed.is_file()
                else preprocess(load_image(state["image_path"]), self.max_image_side)
            )
        except ImageLoadError:
            return state.get("annotated_image_path")
        path = output_dir / "annotated.jpg"
        save_image(path, draw_annotations(image, anomalies, by_severity=True))
        return str(path)

    def build_context(self, state: InspectionState, annotated: str | None) -> dict[str, Any]:
        image_size = state.get("image_size") or (1, 1)
        anomalies = state.get("anomalies", [])
        evaluation = state.get("evaluation") or {}
        rows = []
        for anomaly in anomalies:
            row = anomaly.model_dump()
            row["zone"] = zone_of(anomaly.bbox, image_size)
            row["area_ratio"] = anomaly.area_px / max(1, image_size[0] * image_size[1])
            row.setdefault("timestamp", None)
            rows.append(row)
        recommendations = sorted(
            state.get("recommendations", []), key=lambda r: (r["priority"], r["anomaly_id"])
        )
        return {
            "inspection_id": state["inspection_id"],
            "generated_at": datetime.now().strftime("%d/%m/%Y %H:%M"),
            "source_filename": state.get("source_filename"),
            "image_uri": image_data_uri(annotated),
            "description": state.get("image_description"),
            "anomalies": rows,
            "recommendations": recommendations,
            "excerpt_groups": excerpt_groups(
                state.get("references", {}), recommendations, anomalies
            ),
            "low_confidence": state.get("low_confidence", False),
            "retry_count": state.get("retry_count", 0),
            "issues": evaluation.get("issues", []),
            "errors": state.get("errors", []),
            "meta": self.meta,
        }

    def render(self, state: InspectionState, annotated: str | None) -> dict[str, Any]:
        """Écrit le rapport HTML et PDF pour un état donné et une image déjà annotée."""
        output_dir = Path(state["output_dir"])
        html = render_html(self.build_context(state, annotated))
        html_path = output_dir / "report.html"
        html_path.write_text(html, encoding="utf-8")
        pdf_path = output_dir / "report.pdf"
        engine = html_to_pdf(html, pdf_path)
        return {
            "annotated_image_path": annotated,
            "report_html_path": str(html_path),
            "report_pdf_path": str(pdf_path),
            "current_step": "report",
            "_pdf_engine": engine,
        }

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        anomalies = state.get("anomalies", [])
        with agent_step(logger, "report", anomalies=len(anomalies)) as out:
            update = self.render(state, self._annotate(state, anomalies))
            out.update(
                pdf_engine=update.pop("_pdf_engine"),
                low_confidence=state.get("low_confidence", False),
            )
            return update
