"""Outil de mise au point : affiche les détections heuristiques sur les échantillons."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vision.detector import HeuristicDetector  # noqa: E402
from app.vision.preprocess import load_image, preprocess  # noqa: E402

samples = Path(__file__).resolve().parents[1] / "data" / "samples"
detector = HeuristicDetector(0.35)
for path in sorted(samples.glob("*.jpg")):
    image = preprocess(load_image(path))
    print(path.name, image.shape[:2])
    for det in detector.detect(image):
        print("   ", det)
