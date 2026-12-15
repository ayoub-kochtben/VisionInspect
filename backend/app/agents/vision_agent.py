"""Vision Agent : prétraitement OpenCV, détection, mesures, annotation, description VLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain import CRACK_LABELS, SEVERITY_COLORS_BGR, label_fr
from app.graph.state import Anomaly, Detection, InspectionState
from app.logging_utils import agent_step, get_logger
from app.vision.detector import Detector
from app.vision.preprocess import encode_jpeg, load_image, measure_region, preprocess, save_image
from app.vision.vlm_client import LLMError, VLMClient

logger = get_logger("agent.vision")

NEUTRAL_COLOR_BGR = (255, 200, 0)


def draw_annotations(
    image: np.ndarray, items: list[Detection] | list[Anomaly], by_severity: bool = False
) -> np.ndarray:
    """Dessine les boîtes (couleur par gravité si `by_severity`)."""
    canvas = image.copy()
    for item in items:
        severity = getattr(item, "severity", None)
        color = SEVERITY_COLORS_BGR.get(severity or "", NEUTRAL_COLOR_BGR)
        if not by_severity:
            color = NEUTRAL_COLOR_BGR
        x1, y1, x2, y2 = item.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        caption = f"{item.id} {item.label}"
        (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(0, y1 - text_h - 8)
        cv2.rectangle(canvas, (x1, top), (x1 + text_w + 8, top + text_h + 8), color, -1)
        cv2.putText(
            canvas,
            caption,
            (x1 + 4, top + text_h + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return canvas


class VisionAgent:
    def __init__(self, detector: Detector, vlm: VLMClient, max_image_side: int = 1280) -> None:
        self.detector = detector
        self.vlm = vlm
        self.max_image_side = max_image_side

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        with agent_step(logger, "vision", image=Path(state["image_path"]).name) as out:
            image = preprocess(load_image(state["image_path"]), self.max_image_side)
            height, width = image.shape[:2]

            detections: list[Detection] = []
            for index, raw in enumerate(self.detector.detect(image), start=1):
                area, length = measure_region(image, raw.bbox, raw.label in CRACK_LABELS)
                detections.append(
                    Detection(
                        id=f"A{index}",
                        label=raw.label,
                        confidence=raw.confidence,
                        bbox=raw.bbox,
                        area_px=area,
                        length_px=length,
                    )
                )

            output_dir = Path(state["output_dir"])
            annotated_path = output_dir / "annotated.jpg"
            save_image(annotated_path, draw_annotations(image, detections))
            save_image(output_dir / "processed.jpg", image)

            errors = list(state.get("errors", []))
            try:
                description = self.vlm.describe_image(encode_jpeg(image)).strip()
            except LLMError as exc:  # la description est utile mais non bloquante
                description = None
                errors.append(f"vision: description VLM indisponible ({exc})")

            out.update(
                detections=len(detections),
                labels=sorted({label_fr(d.label) for d in detections}),
                detector=self.detector.name,
            )
            return {
                "image_size": (width, height),
                "detections": detections,
                "annotated_image_path": str(annotated_path),
                "image_description": description,
                "errors": errors,
                "current_step": "vision",
            }
