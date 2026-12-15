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


@pytest.mark.parametrize(
    ("asked", "expected"),
    [
        ("medium", "medium"),  # un cran vers le seuil tout proche : accepté
        ("low", "high"),  # deux crans : refusé, niveau des règles conservé
        ("critical", "high"),  # sens opposé au seuil proche : refusé
    ],
)
def test_llm_can_only_move_towards_the_nearby_threshold(
    rules: SeverityRules, tmp_path: Path, asked: str, expected: str
) -> None:
    # 430 / 1414 = 30,4 % : juste au-dessus du seuil "high" (30 %) -> cas limite
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 430), 0.9, 430)
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": asked, "comment": "fine"}]})
    update = run(ClassificationAgent(rules, llm), tmp_path, [det])
    anomaly = update["anomalies"][0]
    assert anomaly.severity == expected
    assert ("niveau ajusté" in anomaly.severity_reason) == (expected != "high")


def test_just_below_threshold_allows_one_level_up(rules: SeverityRules) -> None:
    # 400 / 1414 = 28,3 % : juste sous le seuil "high" (30 %)
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 400), 0.9, 400)
    assert rules.evaluate(det, IMAGE_SIZE).allowed == ("medium", "high")


def test_low_confidence_cannot_contradict_a_clear_measurement(
    rules: SeverityRules, tmp_path: Path
) -> None:
    # Cas réel Qwen : 15,3 % (seuil moyen 10 %), confiance 46 % -> le LLM proposait "low"
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 216), 0.46, 216)
    assert rules.evaluate(det, IMAGE_SIZE).allowed == ("medium",)
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "low", "comment": "x"}]})
    assert run(ClassificationAgent(rules, llm), tmp_path, [det])["anomalies"][0].severity == (
        "medium"
    )


def test_floor_severity_is_never_crossed(rules: SeverityRules) -> None:
    # faïençage 145x145 = 2,1 % : juste au-dessus du seuil moyen, mais plancher "medium"
    det = make_detection("A1", "alligator_crack", (0, 0, 145, 145), 0.9)
    assert rules.evaluate(det, IMAGE_SIZE).allowed == ("medium",)


def test_reason_numbers_come_from_rules_not_from_llm(rules: SeverityRules, tmp_path: Path) -> None:
    det = make_detection("A1", "longitudinal_crack", (0, 0, 5, 280), 0.9, 280)
    wrong = "La longueur de 15,3 % est inférieure au seuil de 10 %."
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "medium", "comment": wrong}]})
    reason = run(ClassificationAgent(rules, llm), tmp_path, [det])["anomalies"][0].severity_reason
    assert "19.8%" in reason and "moyen 10.0%" in reason
    assert wrong not in reason  # commentaire chiffré écarté

    good = "Fissure ouverte, risque d'infiltration d'eau."
    llm = ScriptedLLM({"anomalies": [{"id": "A1", "severity": "medium", "comment": good}]})
    reason = run(ClassificationAgent(rules, llm), tmp_path, [det])["anomalies"][0].severity_reason
    assert reason.endswith(good)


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
