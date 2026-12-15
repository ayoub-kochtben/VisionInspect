from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from app.agents.vision_agent import VisionAgent, draw_annotations
from app.config import Settings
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
from app.vision.vlm_client import (
    LLMError,
    MockVLMClient,
    OllamaVLMClient,
    build_vlm_client,
    extract_json,
    has_cjk,
    parse_damages,
    strip_cjk,
)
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


# --- Ollama (HTTP simulé, aucun serveur requis) ------------------------------------


def _ollama(handler) -> OllamaVLMClient:  # type: ignore[no-untyped-def]
    return OllamaVLMClient(
        "http://ollama.test", "qwen2.5vl:3b", "qwen2.5:7b", transport=httpx.MockTransport(handler)
    )


def test_ollama_describe_image_sends_image_to_vision_model() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "Chaussée fissurée."}})

    assert _ollama(handler).describe_image(b"\xff\xd8jpeg") == "Chaussée fissurée."
    assert seen["model"] == "qwen2.5vl:3b" and seen["stream"] is False
    assert seen["messages"][-1]["images"] == [base64.b64encode(b"\xff\xd8jpeg").decode()]


def test_ollama_generate_json_uses_text_model_in_json_mode() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"anomalies": []}'}})

    assert _ollama(handler).generate_json("classify", "sys", "prompt", {}) == {"anomalies": []}
    assert seen["model"] == "qwen2.5:7b" and seen["format"] == "json"


def test_ollama_errors_become_llm_errors() -> None:
    missing = _ollama(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMError, match="ollama pull"):
        missing.describe_image(b"x")

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="injoignable"):
        _ollama(offline).describe_image(b"x")


def test_ollama_retries_once_when_model_loops_or_is_empty() -> None:
    replies = iter(
        [
            httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"}),
            httpx.Response(200, json={"message": {"content": "Chaussée fissurée."}}),
        ]
    )
    temperatures: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":  # déchargement du modèle
            return httpx.Response(200, json={})
        temperatures.append(json.loads(request.content)["options"]["temperature"])
        return next(replies)

    assert _ollama(handler).describe_image(b"x") == "Chaussée fissurée."
    assert len(temperatures) == 2 and temperatures[1] > temperatures[0]

    # sortie réelle d'un Qwen2.5-VL déréglé : déchargement du modèle puis second essai
    garbled = iter(["@" * 120, "Chaussée saine."])
    paths: list[str] = []

    def garbled_handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/generate":
            assert json.loads(request.content)["keep_alive"] == 0
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"message": {"content": next(garbled)}})

    assert _ollama(garbled_handler).describe_image(b"x") == "Chaussée saine."
    assert paths == ["/api/chat", "/api/generate", "/api/chat"]

    def empty(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"message": {"content": " "}})

    always_empty = _ollama(empty)
    with pytest.raises(LLMError, match="vide"):
        always_empty.describe_image(b"x")

    calls: list[int] = []

    def server_error(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={"error": "out of memory"})

    with pytest.raises(LLMError):
        _ollama(server_error).describe_image(b"x")
    assert len(calls) == 1  # erreur non liée à une boucle : pas de second essai


def test_strip_cjk() -> None:
    # sortie réelle de Qwen2.5-VL 3B
    text = "L'état général de la chaussée semble良好, sans grandes dégradations visibles."
    assert has_cjk(text)
    assert strip_cjk(text) == (
        "L'état général de la chaussée semble, sans grandes dégradations visibles."
    )
    clean = "Chaussée « fissurée » : état dégradé."
    assert not has_cjk(clean) and strip_cjk(clean) == clean


def test_ollama_describe_retries_once_then_strips_cjk() -> None:
    answers = iter(["Route en état 良好.", "Route en état 很好 général."])
    systems: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        systems.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, json={"message": {"content": next(answers)}})

    assert _ollama(handler).describe_image(b"x") == "Route en état général."
    assert len(systems) == 2 and "RAPPEL" in systems[1]


def test_ollama_describe_no_retry_when_french() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"message": {"content": "Chaussée fissurée."}})

    assert _ollama(handler).describe_image(b"x") == "Chaussée fissurée."
    assert len(calls) == 1


def test_build_vlm_client_ollama_defaults() -> None:
    settings = Settings(_env_file=None, use_mock_llm=False, llm_provider="ollama")
    client = build_vlm_client(settings)
    assert isinstance(client, OllamaVLMClient)
    assert (client.vlm_model, client.llm_model) == ("qwen2.5vl:3b", "qwen2.5:7b")
    claude = Settings(_env_file=None)
    assert claude.vlm_model == claude.llm_model == "claude-opus-5-5"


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


class LocatingVLM(MockVLMClient):
    """VLM simulé qui sait localiser (comme Qwen2.5-VL)."""

    def __init__(
        self, damages: list | Exception, description: str = "Un nid-de-poule est visible."
    ) -> None:
        super().__init__()
        self.damages = damages
        self.description = description
        self.locate_calls = 0

    def describe_image(self, image_jpeg: bytes) -> str:
        return self.description

    def locate_damages(self, image: np.ndarray):  # type: ignore[no-untyped-def]
        self.locate_calls += 1
        if isinstance(self.damages, Exception):
            raise self.damages
        return self.damages


def test_vlm_fallback_when_detector_finds_nothing(tmp_path: Path, samples_dir: Path) -> None:
    vlm = LocatingVLM([("pothole", (300, 200, 600, 450))])
    update = VisionAgent(StaticDetector([]), vlm)(
        make_state(tmp_path, samples_dir / "road_clean.jpg")
    )
    [det] = update["detections"]
    assert (det.id, det.label, det.source, det.bbox) == (
        "A1",
        "pothole",
        "vlm",
        (300, 200, 600, 450),
    )
    assert det.area_px > 0


@pytest.mark.parametrize(
    "description",
    [
        "Chaussée en bon état, sans dégradation visible.",  # décrite saine par le VLM
        "Revêtement bitumineux sec, marquages nets.",  # aucune dégradation mentionnée
    ],
)
def test_vlm_fallback_skipped_when_description_sees_no_damage(
    tmp_path: Path, samples_dir: Path, description: str
) -> None:
    vlm = LocatingVLM([("pothole", (0, 0, 300, 300))], description)
    update = VisionAgent(StaticDetector([]), vlm)(
        make_state(tmp_path, samples_dir / "road_clean.jpg")
    )
    assert update["detections"] == []
    assert vlm.locate_calls == 0


def test_vlm_fallback_not_used_when_detector_finds_something(
    tmp_path: Path, samples_dir: Path
) -> None:
    vlm = LocatingVLM([("pothole", (0, 0, 50, 50))])
    detector = StaticDetector([RawDetection("longitudinal_crack", 0.8, (10, 10, 20, 300))])
    update = VisionAgent(detector, vlm)(make_state(tmp_path, samples_dir / "road_clean.jpg"))
    assert [d.source for d in update["detections"]] == ["detector"]
    assert vlm.locate_calls == 0


def test_vlm_fallback_disabled_or_failing(tmp_path: Path, samples_dir: Path) -> None:
    vlm = LocatingVLM([("pothole", (0, 0, 50, 50))])
    state = make_state(tmp_path, samples_dir / "road_clean.jpg")
    assert VisionAgent(StaticDetector([]), vlm, vlm_fallback=False)(state)["detections"] == []

    update = VisionAgent(StaticDetector([]), LocatingVLM(LLMError("timeout")))(state)
    assert update["detections"] == []
    assert any("localisation de repli" in e for e in update["errors"])


@pytest.mark.parametrize(
    "data",
    [
        {"damages": [{"label": "pothole", "bbox_2d": [370, 189, 910, 750]}]},
        [{"label": "pothole", "bbox_2d": [370, 189, 910, 750]}],
        {"label": "pothole", "bbox_2d": [370, 189, 910, 750]},
        {"pothole": [{"bbox_2d": [370, 189, 910, 750]}]},
    ],
)
def test_parse_damages_accepts_qwen_formats(data) -> None:  # type: ignore[no-untyped-def]
    # boîtes renvoyées pour une image envoyée en 1288x952, image d'origine 1280x960
    damages = parse_damages(data, 1280 / 1288, 960 / 952, 1280, 960)
    assert damages == [("pothole", (368, 191, 904, 756))]


def test_parse_damages_rejects_invalid_items() -> None:
    data = {
        "damages": [
            {"label": "tree", "bbox_2d": [0, 0, 100, 100]},  # type inconnu
            {"label": "pothole", "bbox_2d": [0, 0, 3, 3]},  # boîte minuscule
            {"label": "pothole", "bbox_2d": "n/a"},
            {"label": "pothole", "bbox_2d": [900, 900, 2000, 2000]},  # rognée à l'image
        ]
    }
    assert parse_damages(data, 1.0, 1.0, 1000, 1000) == [("pothole", (900, 900, 1000, 1000))]
    # boîte couvrant presque toute l'image (hallucination observée sur vue de drone)
    whole = {"damages": [{"label": "pothole", "bbox_2d": [10, 10, 1282, 1282]}]}
    assert parse_damages(whole, 1.0, 1.0, 1288, 1288) == []
    assert parse_damages({"damages": []}, 1.0, 1.0, 100, 100) == []
    assert parse_damages("texte", 1.0, 1.0, 100, 100) == []


def test_ollama_locate_damages_sends_multiple_of_28_and_rescales() -> None:
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(body["messages"][0]["images"][0]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        sent.update(shape=image.shape[:2], model=body["model"], format=body.get("format"))
        reply = {"damages": [{"label": "pothole", "bbox_2d": [140, 140, 280, 280]}]}
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    damages = _ollama(handler).locate_damages(np.zeros((960, 1280, 3), np.uint8))
    assert sent == {"shape": (980, 1288), "model": "qwen2.5vl:3b", "format": "json"}
    assert damages == [("pothole", (139, 137, 278, 274))]

    # petite image : agrandie à 1288 px de grand côté avant envoi
    damages = _ollama(handler).locate_damages(np.zeros((600, 600, 3), np.uint8))
    assert sent["shape"] == (1288, 1288)
    assert damages == [("pothole", (65, 65, 130, 130))]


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
