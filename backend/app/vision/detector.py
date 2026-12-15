"""Détection d'anomalies : wrapper YOLO + détecteur de repli OpenCV.

Le détecteur YOLO (Ultralytics) est utilisé si des poids existent et que le
paquet `ultralytics` est installé. Sinon, un détecteur heuristique OpenCV
(morphologie) sert de modèle de repli générique pour la démo et les tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.config import Settings
from app.logging_utils import get_logger
from app.vision.preprocess import crack_mask, skeletonize

logger = get_logger("detector")


@dataclass(frozen=True)
class RawDetection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray) -> list[RawDetection]: ...


class HeuristicDetector:
    """Détecteur de repli basé sur OpenCV (sans apprentissage).

    - nids-de-poule : grandes zones sombres compactes ;
    - fissures : structures fines sombres (black-hat), classées selon leur
      orientation (verticale = longitudinale, horizontale = transversale) ;
    - faïençage : réseau de fissures dense (squelette >> diagonale de la boîte).

    Ce n'est pas un modèle de production : il fonctionne bien sur des images
    nettes en vue plongeante et sert à démontrer la chaîne complète sans GPU.
    """

    name = "opencv-heuristic"

    def __init__(self, conf_threshold: float = 0.35) -> None:
        self.conf_threshold = conf_threshold

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        height, width = gray.shape[:2]
        potholes, pothole_mask = self._detect_potholes(gray)
        cracks = self._detect_cracks(gray, pothole_mask)
        detections = [d for d in potholes + cracks if d.confidence >= self.conf_threshold]
        detections = _suppress_contained(detections)
        detections.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
        logger.debug(
            "heuristic_detections",
            extra={"data": {"count": len(detections), "size": [width, height]}},
        )
        return detections

    # -- nids-de-poule ------------------------------------------------------------

    def _detect_potholes(self, gray: np.ndarray) -> tuple[list[RawDetection], np.ndarray]:
        height, width = gray.shape
        image_area = float(height * width)
        blurred = cv2.medianBlur(gray, 9)
        mean, std = float(blurred.mean()), float(blurred.std())
        threshold = max(25.0, mean - 1.8 * max(std, 8.0))
        dark = (blurred < threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        results: list[RawDetection] = []
        mask = np.zeros_like(gray)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 0.0015 * image_area:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(contour)) or 1.0
            solidity = area / hull_area
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / max(h, 1)
            if solidity < 0.6 or not 0.25 <= aspect <= 4.0:
                continue
            region = blurred[y : y + h, x : x + w]
            contrast = (mean - float(region.mean())) / 255.0
            confidence = float(np.clip(0.45 + solidity * 0.3 + contrast, 0.0, 0.95))
            results.append(RawDetection("pothole", round(confidence, 3), (x, y, x + w, y + h)))
            cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        return results, mask

    # -- fissures ---------------------------------------------------------------

    def _detect_cracks(self, gray: np.ndarray, exclude: np.ndarray) -> list[RawDetection]:
        height, width = gray.shape
        diagonal = float(np.hypot(width, height))
        image_area = float(height * width)
        mask = crack_mask(gray)
        if cv2.countNonZero(exclude):
            mask[cv2.dilate(exclude, np.ones((25, 25), np.uint8)) > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        results: list[RawDetection] = []
        for index in range(1, count):
            x, y, w, h, pixels = (int(v) for v in stats[index])
            span = float(np.hypot(w, h))
            if span < 0.06 * diagonal or pixels < 40:
                continue
            component = (labels[y : y + h, x : x + w] == index).astype(np.uint8) * 255
            skeleton_len = float(cv2.countNonZero(skeletonize(component)))
            thinness = skeleton_len / max(pixels, 1)  # proche de 1 => trait fin
            if thinness < 0.08:
                continue  # tache épaisse, pas une fissure
            is_network = (
                skeleton_len > 2.0 * span
                and min(w, h) > 0.08 * min(width, height)
                and (w * h) > 0.01 * image_area
            )
            if is_network:
                label = "alligator_crack"
            else:
                label = "longitudinal_crack" if h >= w else "transverse_crack"
            confidence = float(np.clip(0.4 + 0.5 * min(span / (0.4 * diagonal), 1.0), 0.0, 0.92))
            results.append(RawDetection(label, round(confidence, 3), (x, y, x + w, y + h)))
        return results


def _overlap_ratio(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    """Part de la boîte `inner` recouverte par `outer`."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return intersection / area


def _suppress_contained(detections: list[RawDetection]) -> list[RawDetection]:
    """Supprime les fissures isolées incluses dans une zone de faïençage ou un nid-de-poule."""
    zones = [d for d in detections if d.label in {"alligator_crack", "pothole"}]
    kept: list[RawDetection] = []
    for det in detections:
        if det.label in {"longitudinal_crack", "transverse_crack"} and any(
            _overlap_ratio(det.bbox, zone.bbox) > 0.6 for zone in zones
        ):
            continue
        kept.append(det)
    return kept


def build_detector(settings: Settings) -> Detector:
    """Choisit YOLO si possible, sinon le détecteur heuristique."""
    weights = settings.resolve(settings.yolo_weights_path)
    if Path(weights).is_file():
        try:
            from app.vision.detector_yolo import YoloDetector

            return YoloDetector(str(weights), settings.yolo_conf_threshold)
        except ImportError:
            logger.warning(
                "ultralytics non installé : utilisation du détecteur heuristique",
                extra={"data": {"weights": weights.name}},
            )
    else:
        logger.info(
            "Poids YOLO absents : utilisation du détecteur heuristique",
            extra={"data": {"weights": str(settings.yolo_weights_path)}},
        )
    return HeuristicDetector(settings.yolo_conf_threshold)
