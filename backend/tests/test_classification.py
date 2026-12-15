from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.agents.classification_agent import ClassificationAgent
from app.agents.severity_rules import SeverityRules
from app.config import BACKEND_DIR
from app.vision.vlm_client import LLMError, MockVLMClient
from tests.conftest import make_detection, make_state

RULES_PATH = BACKEND_DIR / "config" / "severity_rules.yaml"
IMAGE_SIZE = (1000, 1000)  # diagonale ≈ 1414 px, surface 1 000 000 px


@pytest.fixture
def rules() -> SeverityRules:
    return SeverityRules.from_yaml(RULES_PATH)


def run(agent: ClassificationAgent, tmp_path: Path, detections: list) -> dict[str, Any]:
    state = make_state(tmp_path)
    state["detections"] = detections
    state["image_size"] = IMAGE_SIZE
    state["image_description"] = "Chaussée fissurée."
    return agent(state)


@pytest.mark.parametrize(
    ("label", "bbox", "length", "expected"),
    [
        # fissure longitudinale : longueur relative 50 px / 1414 = 3,5 % -> low
        ("longitudinal_crack", (500, 100, 505, 150), 50, "low"),
        # 280 / 1414 = 19,8 % -> medium
        ("longitudinal_crack", (500, 100, 505, 380), 280, "medium"),
        # 600 / 1414 = 42 % -> high
        ("transverse_crack", (100, 500, 700, 505), 600, "high"),
        # 1000 / 1414 = 71 % -> critical
        ("longitudinal_crack", (500, 0, 505, 1000), 1000, "critical"),
        # nid-de-poule 40x40 = 0,16 % -> plancher medium
        ("pothole", (100, 100, 140, 140), None, "medium"),
        # nid-de-poule 250x250 = 6,25 % -> critical
        ("pothole", (100, 100, 350, 350), None, "critical"),
        # faïençage 200x200 = 4 % -> medium ; 300x300 = 9 % -> high
        ("alligator_crack", (0, 0, 200, 200), None, "medium"),
        ("alligator_crack", (0, 0, 300, 300), None, "high"),
    ],
)
def test_four_severity_levels(
    rules: SeverityRules,
    tmp_path: Path,
    label: str,
    bbox: tuple[int, int, int, int],
    length: int | None,
    expected: str,
) -> None:
    agent = ClassificationAgent(rules, MockVLMClient())
    update = run(agent, tmp_path, [make_detection("A1", label, bbox, 0.9, length)])
    anomaly = update["anomalies"][0]
    assert anomaly.severity == expected
    assert anomaly.severity_reason


def test_all_levels_covered(rules: SeverityRules) -> None:
    seen = set()
    for length in (50, 280, 600, 1000):
        det = make_detection("A1", "longitudinal_crack", (0, 0, 5, length), 0.9, length)
        seen.add(rules.evaluate(det, IMAGE_SIZE).severity)
    assert seen == {"low", "medium", "high", "critical"}


class ScriptedLLM(MockVLMClient):
    def __init__(self, answer: dict[str, Any]) -> None:
        super().__init__()
        self.answer = answer
        self.prompts: list[str] = []

    def generate_json(self, task: str, system: str, prompt: str, payload: dict[str, Any]):  # type: ignore[override]
        self.prompts.append(prompt)
        return self.answer


def test_llm_can_adjust_borderline_case_by_one_level_only(
    rules: SeverityRules, tmp_path: Path
) -> None:
    # 430 / 1414 = 30,4 % : juste au-dessus du seuil "high" (30 %) -> cas limite
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 430), 0.9, 430)
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "low", "reason": "fine"}]})
    update = run(ClassificationAgent(rules, llm), tmp_path, [det])
    # "low" demandé, mais borné à ±1 niveau autour de "high"
    assert update["anomalies"][0].severity == "medium"


def test_llm_cannot_change_clear_case(rules: SeverityRules, tmp_path: Path) -> None:
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 1000), 0.95, 1000)
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "low", "reason": "x"}]})
    update = run(ClassificationAgent(rules, llm), tmp_path, [det])
    assert update["anomalies"][0].severity == "critical"


def test_low_confidence_is_borderline(rules: SeverityRules) -> None:
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 600), 0.3, 600)
    assert rules.evaluate(det, IMAGE_SIZE).borderline


def test_llm_failure_falls_back_to_rules(rules: SeverityRules, tmp_path: Path) -> None:
    class Broken(MockVLMClient):
        def generate_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise LLMError("timeout")

    det = make_detection("A1", "pothole", (100, 100, 350, 350))
    update = run(ClassificationAgent(rules, Broken()), tmp_path, [det])
    assert update["anomalies"][0].severity == "critical"
    assert "surface relative" in update["anomalies"][0].severity_reason
    assert any("classification" in e for e in update["errors"])


def test_feedback_forces_rule_severity(rules: SeverityRules, tmp_path: Path) -> None:
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 430), 0.9, 430)
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "medium", "reason": "r"}]})
    state = make_state(tmp_path)
    state.update(
        detections=[det],
        image_size=IMAGE_SIZE,
        evaluation={
            "valid": False,
            "target": "classification",
            "issues": [
                {
                    "check": "x",
                    "message": "gravité incohérente",
                    "target": "classification",
                    "anomaly_id": "A1",
                    "blocking": True,
                }
            ],
        },
    )
    update = ClassificationAgent(rules, llm)(state)
    assert update["anomalies"][0].severity == "high"
    assert "gravité incohérente" in llm.prompts[0]


def test_no_detection_no_llm_call(rules: SeverityRules, tmp_path: Path) -> None:
    llm = MockVLMClient()
    update = run(ClassificationAgent(rules, llm), tmp_path, [])
    assert update["anomalies"] == []
    assert llm.calls == []


def test_invalid_rules_rejected() -> None:
    with pytest.raises(ValueError, match="croissants"):
        SeverityRules.from_dict(
            {
                "labels": {
                    "x": {
                        "metric": "area_ratio",
                        "thresholds": {"medium": 0.5, "high": 0.1, "critical": 0.9},
                    }
                }
            }
        )
    with pytest.raises(ValueError, match="Métrique"):
        SeverityRules.from_dict({"labels": {"x": {"metric": "bogus"}}})
    with pytest.raises(ValueError, match="manquant"):
        SeverityRules.from_dict({"labels": {"x": {"thresholds": {"medium": 0.1}}}})


def test_unknown_label_uses_default(rules: SeverityRules) -> None:
    det = make_detection("A1", "manhole_damage", (0, 0, 400, 400))
    assert rules.evaluate(det, IMAGE_SIZE).severity == "critical"
    assert SeverityRules.clamp("bogus", "medium", 1) == "medium"
