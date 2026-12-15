from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.agents.vision_agent import VisionAgent, draw_annotations
from app.vision.detector import HeuristicDetector, RawDetection, build_detector
from app.vision.preprocess import (
    ImageLoadError,
    apply_clahe,
    encode_jpeg,
    load_image,
    measure_region,
    resize_max_side,
    skeletonize,
)
from app.vision.vlm_client import LLMError, MockVLMClient, build_vlm_client, extract_json
from tests.conftest import make_detection, make_state


class StaticDetector:
    name = "static"

    def __init__(self, detections: list[RawDetection]) -> None:
        self._detections = detections

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        return list(self._detections)


# --- prétraitement ---------------------------------------------------------------


def test_load_image_rejects_missing_and_unsupported(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="introuvable"):
        load_image(tmp_path / "nope.jpg")
    bad_ext = tmp_path / "doc.gif"
    bad_ext.write_bytes(b"GIF89a")
    with pytest.raises(ImageLoadError, match="non supporté"):
        load_image(bad_ext)
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"pas une image")
    with pytest.raises(ImageLoadError, match="illisible"):
        load_image(corrupt)


def test_resize_and_clahe_keep_shape() -> None:
    image = np.full((2000, 1000, 3), 120, np.uint8)
    resized = resize_max_side(image, 1280)
    assert resized.shape[:2] == (1280, 640)
    assert resize_max_side(resized, 2000) is resized
    assert apply_clahe(resized).shape == resized.shape


def test_skeleton_and_measure_crack() -> None:
    image = np.full((200, 200, 3), 120, np.uint8)
    cv2.line(image, (100, 20), (100, 180), (25, 25, 25), 3)
    skeleton = skeletonize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 60)
    assert 140 <= cv2.countNonZero(skeleton) <= 200
    area, length = measure_region(image, (80, 10, 120, 190), is_crack=True)
    assert length is not None and 150 <= length <= 190
    assert area > 0
    area_box, no_length = measure_region(image, (10, 10, 50, 30), is_crack=False)
    assert area_box == 800 and no_length is None


# --- détecteur -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("road_longitudinal_crack.jpg", {"longitudinal_crack"}),
        ("road_pothole_transverse.jpg", {"pothole", "transverse_crack"}),
        ("road_alligator.jpg", {"alligator_crack"}),
        ("road_clean.jpg", set()),
    ],
)
def test_heuristic_detector_on_samples(
    samples_dir: Path, filename: str, expected: set[str]
) -> None:
    from app.vision.preprocess import preprocess

    image = preprocess(load_image(samples_dir / filename))
    labels = {d.label for d in HeuristicDetector(0.35).detect(image)}
    assert expected <= labels
    if not expected:
        assert labels == set()


def test_build_detector_falls_back_without_weights(test_settings) -> None:  # type: ignore[no-untyped-def]
    assert build_detector(test_settings).name == "opencv-heuristic"


# --- VLM ---------------------------------------------------------------------------


def test_mock_vlm_description_depends_on_image(samples_dir: Path) -> None:
    vlm = MockVLMClient()
    clean = vlm.describe_image(encode_jpeg(load_image(samples_dir / "road_clean.jpg")))
    cracked = vlm.describe_image(encode_jpeg(load_image(samples_dir / "road_alligator.jpg")))
    assert "bon état" in clean
    assert "fissures" in cracked
    with pytest.raises(LLMError):
        vlm.describe_image(b"garbage")
    with pytest.raises(LLMError):
        vlm.generate_json("unknown", "", "", {})


def test_extract_json_variants() -> None:
    assert extract_json('blabla ```json\n{"a": 1}\n``` fin') == {"a": 1}
    assert extract_json('Réponse : {"b": [1, 2]}') == {"b": [1, 2]}
    with pytest.raises(LLMError):
        extract_json("pas de json")
    with pytest.raises(LLMError):
        extract_json("{invalide}")


def test_build_vlm_client_mock(test_settings) -> None:  # type: ignore[no-untyped-def]
    assert build_vlm_client(test_settings).name == "mock"


# --- agent -------------------------------------------------------------------------


def test_vision_agent_on_sample(tmp_path: Path, samples_dir: Path) -> None:
    agent = VisionAgent(HeuristicDetector(0.35), MockVLMClient())
    state = make_state(tmp_path, samples_dir / "road_pothole_transverse.jpg")
    update = agent(state)
    labels = {d.label for d in update["detections"]}
    assert {"pothole", "transverse_crack"} <= labels
    assert all(d.id.startswith("A") for d in update["detections"])
    crack = next(d for d in update["detections"] if d.label == "transverse_crack")
    assert crack.length_px and crack.length_px > 100
    assert Path(update["annotated_image_path"]).is_file()
    assert "nid-de-poule" in update["image_description"]
    assert update["image_size"] == (960, 720)


def test_vision_agent_no_detection(tmp_path: Path, samples_dir: Path) -> None:
    agent = VisionAgent(StaticDetector([]), MockVLMClient())
    update = agent(make_state(tmp_path, samples_dir / "road_clean.jpg"))
    assert update["detections"] == []


def test_vision_agent_vlm_failure_is_not_blocking(tmp_path: Path, samples_dir: Path) -> None:
    class BrokenVLM(MockVLMClient):
        def describe_image(self, image_jpeg: bytes) -> str:
            raise LLMError("indisponible")

    agent = VisionAgent(StaticDetector([]), BrokenVLM())
    update = agent(make_state(tmp_path, samples_dir / "road_clean.jpg"))
    assert update["image_description"] is None
    assert any("VLM" in err for err in update["errors"])


def test_vision_agent_unreadable_image(tmp_path: Path) -> None:
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    agent = VisionAgent(StaticDetector([]), MockVLMClient())
    with pytest.raises(ImageLoadError):
        agent(make_state(tmp_path, bad))


def test_draw_annotations_by_severity() -> None:
    from app.graph.state import Anomaly

    image = np.zeros((100, 100, 3), np.uint8)
    det = make_detection("A1", "pothole", (10, 10, 60, 60))
    anomaly = Anomaly(**det.model_dump(), severity="critical")
    drawn = draw_annotations(image, [anomaly], by_severity=True)
    assert tuple(drawn[35, 10]) == (54, 67, 244)
