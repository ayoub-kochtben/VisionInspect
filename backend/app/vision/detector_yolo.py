"""Détecteur YOLO (Ultralytics). Nécessite l'extra `ml` (`pip install -e .[ml]`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO  # import volontairement au niveau module (ImportError géré)

from app.domain import RDD2022_CLASSES
from app.vision.detector import RawDetection


class YoloDetector:
    name = "yolo"

    def __init__(self, weights_path: str, conf_threshold: float = 0.35) -> None:
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.name = f"yolo:{Path(weights_path).name}"

    def _map_label(self, raw: str) -> str:
        return RDD2022_CLASSES.get(raw, raw.lower().replace(" ", "_"))

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        results = self.model.predict(image, conf=self.conf_threshold, verbose=False)
        detections: list[RawDetection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                label = self._map_label(str(names[int(box.cls[0])]))
                detections.append(
                    RawDetection(label, round(float(box.conf[0]), 3), (x1, y1, x2, y2))
                )
        return detections
