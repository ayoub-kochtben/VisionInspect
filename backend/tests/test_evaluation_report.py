from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfReader

from app.agents.classification_agent import ClassificationAgent
from app.agents.evaluation_agent import (
    EvaluationAgent,
    damage_mentions,
    normalize_text,
    route_after_evaluation,
)
from app.agents.rag_agent import RagAgent
from app.agents.report_agent import ReportAgent, zone_of
from app.agents.severity_rules import SeverityRules
from app.agents.vision_agent import VisionAgent
from app.config import BACKEND_DIR
from app.graph.state import Anomaly, InspectionState, Reference
from app.graph.workflow import Agents, build_workflow
from app.rag.embeddings import HashingEmbedder
from app.rag.ingest import ingest_directory
from app.rag.retriever import Retriever
from app.rag.store import MemoryStore
from app.vision.detector import HeuristicDetector
from app.vision.vlm_client import MockVLMClient
from tests.conftest import DOCS, make_detection, make_state

RULES = SeverityRules.from_yaml(BACKEND_DIR / "config" / "severity_rules.yaml")
SIZE = (1000, 1000)
EXCERPT = "- **Gravité élevée** : réparer vite. Délai : 1 semaine."


def anomaly(severity: str | None, label: str = "pothole", reason: str = "ok") -> Anomaly:
    det = make_detection("A1", label, (100, 100, 220, 220), 0.9, 120 if "crack" in label else None)
    return Anomaly(**det.model_dump(), severity=severity, severity_reason=reason)


def base_state(tmp_path: Path, anomalies: list[Anomaly]) -> InspectionState:
    state = make_state(tmp_path)
    ref = Reference(source="fiche.md", page=None, excerpt=EXCERPT, score=0.5)
    state.update(
        image_size=SIZE,
        anomalies=anomalies,
        references={a.id: [ref] for a in anomalies},
        recommendations=[
            {
                "anomaly_id": a.id,
                "action": "Réparer",
                "priority": 2,
                "sources": ["fiche.md"],
                "quote": "Gravité élevée : réparer vite.",
                "grounded": True,
            }
            for a in anomalies
        ],
        image_description="Chaussée avec un nid-de-poule visible.",
    )
    return state


# --- évaluation ----------------------------------------------------------------------


def test_valid_state(tmp_path: Path) -> None:
    # 120x120 = 1,44 % -> high selon les règles
    update = EvaluationAgent(RULES)(base_state(tmp_path, [anomaly("high")]))
    assert update["evaluation"]["valid"] is True
    assert update["evaluation"]["action"] == "report"
    assert update["retry_count"] == 0


def test_inconsistent_severity_targets_classification(tmp_path: Path) -> None:
    update = EvaluationAgent(RULES)(base_state(tmp_path, [anomaly("low")]))
    evaluation = update["evaluation"]
    assert evaluation["valid"] is False
    assert evaluation["target"] == "classification"
    assert evaluation["action"] == "retry"
    assert update["retry_count"] == 1


def test_missing_severity(tmp_path: Path) -> None:
    update = EvaluationAgent(RULES)(base_state(tmp_path, [anomaly(None)]))
    checks = {i["check"] for i in update["evaluation"]["issues"]}
    assert "severity_missing" in checks


def test_micro_crack_marked_critical_is_suspect(tmp_path: Path) -> None:
    state = base_state(
        tmp_path, [anomaly("critical", "longitudinal_crack", "Micro-fissure superficielle")]
    )
    # rends les mesures cohérentes avec "critical" pour isoler le contrôle textuel
    state["anomalies"] = [state["anomalies"][0].model_copy(update={"length_px": 1000})]
    update = EvaluationAgent(RULES)(state)
    assert update["evaluation"]["target"] == "classification"


def test_citation_checks(tmp_path: Path) -> None:
    state = base_state(tmp_path, [anomaly("high")])
    state["recommendations"][0]["sources"] = ["inconnu.md"]
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert any("absentes" in i["message"] for i in issues)

    state = base_state(tmp_path, [anomaly("high")])
    state["recommendations"][0]["sources"] = []
    assert EvaluationAgent(RULES)(state)["evaluation"]["target"] == "rag"

    state = base_state(tmp_path, [anomaly("high")])
    state["recommendations"][0]["quote"] = "Remplacer tout le pont en 2 ans."
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert any(i["check"] == "hallucination" for i in issues)

    state = base_state(tmp_path, [anomaly("high")])
    state["recommendations"] = []
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert any(i["check"] == "recommendation_missing" for i in issues)


def test_ungrounded_recommendation_rules(tmp_path: Path) -> None:
    state = base_state(tmp_path, [anomaly("high")])
    state["recommendations"][0].update(grounded=False, sources=[], quote=None)
    state["references"] = {"A1": []}
    assert EvaluationAgent(RULES)(state)["evaluation"]["valid"] is True
    state["references"] = base_state(tmp_path, [anomaly("high")])["references"]
    evaluation = EvaluationAgent(RULES)(state)["evaluation"]
    assert evaluation["valid"] is True and evaluation["issues"]  # avertissement seulement


def test_vlm_consistency_warnings(tmp_path: Path) -> None:
    state = base_state(tmp_path, [])
    state["image_description"] = "Le revêtement présente des fissures."
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert issues and not issues[0]["blocking"] and "faux négatif" in issues[0]["message"]

    state = base_state(tmp_path, [anomaly("high")])
    state["image_description"] = "Aucune dégradation visible, bon état."
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert any("faux positif" in i["message"] for i in issues)

    state["image_description"] = None
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert any("indisponible" in i["message"] for i in issues)


@pytest.mark.parametrize(
    ("text", "affirmed", "negated"),
    [
        ("Le revêtement présente des fissures.", 1, 0),
        # descriptions réelles de Qwen2.5-VL sur des photos RDD2022
        ("L'état général semble correct, sans apparentes dégradations majeures.", 0, 1),
        ("Sans apparentes fissures ou dégradations notables.", 0, 2),
        ("Des fissures sont visibles, mais pas de nid-de-poule.", 1, 1),
        ("Aucune dégradation. Plus loin, une fissure.", 1, 1),  # la négation s'arrête au point
        # description réelle de Qwen2.5-VL : « trou » doit compter, « trouve » non
        ("Il y a un grand trou dans le revêtement. On le trouve au centre.", 1, 0),
        ("Des crevasses et des dégâts sont visibles.", 2, 0),
    ],
)
def test_damage_mentions_handles_negations(text: str, affirmed: int, negated: int) -> None:
    assert damage_mentions(normalize_text(text)) == (affirmed, negated)


def test_negated_damage_is_not_a_false_negative_warning(tmp_path: Path) -> None:
    state = base_state(tmp_path, [])
    state["image_description"] = (
        "La photo montre une route avec des marquages clairs. L'état général de la chaussée "
        "semble bon, sans apparentes fissures ou dégradations notables."
    )
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert not [i for i in issues if i["check"] == "vlm_consistency"]

    # dégradation affirmée + autre niée, avec anomalie détectée : pas de « faux positif »
    state = base_state(tmp_path, [anomaly("high")])
    state["image_description"] = "Des fissures sont visibles, mais pas de nid-de-poule."
    issues = EvaluationAgent(RULES)(state)["evaluation"]["issues"]
    assert not [i for i in issues if "faux positif" in i["message"]]


def test_retry_limit_sets_low_confidence(tmp_path: Path) -> None:
    state = base_state(tmp_path, [anomaly("low")])
    state["retry_count"] = 2
    update = EvaluationAgent(RULES, max_retries=2)(state)
    assert update["evaluation"]["action"] == "report"
    assert update["low_confidence"] is True
    assert route_after_evaluation({**state, **update}) == "report"


def test_route_after_evaluation() -> None:
    assert route_after_evaluation({"evaluation": {"action": "retry", "target": "rag"}}) == "rag"
    assert route_after_evaluation({"evaluation": None}) == "report"


def test_normalize_text() -> None:
    assert normalize_text("**Gravité   Élevée**") == "gravite elevee"


# --- rapport -------------------------------------------------------------------------


def test_zone_of() -> None:
    assert zone_of((0, 0, 10, 10), (300, 300)) == "haut gauche"
    assert zone_of((140, 140, 160, 160), (300, 300)) == "centre"
    assert zone_of((280, 280, 300, 300), (300, 300)) == "bas droite"


def test_report_agent_writes_readable_pdf(tmp_path: Path, samples_dir: Path) -> None:
    state = base_state(tmp_path, [anomaly("high")])
    state["image_path"] = str(samples_dir / "road_pothole_transverse.jpg")
    state["inspection_id"] = "rapport-test"
    state["low_confidence"] = True
    meta = {"detector": "test", "llm": "mock", "mock": True, "max_retries": 2}
    update = ReportAgent(meta)(state)
    html = Path(update["report_html_path"]).read_text(encoding="utf-8")
    assert "rapport-test" in html and "faible confiance" in html
    assert "data:image/jpeg;base64" in html
    pdf_path = Path(update["report_pdf_path"])
    text = "".join(page.extract_text() for page in PdfReader(str(pdf_path)).pages)
    assert "Rapport d" in text and "nid-de-poule" in text
    assert Path(update["annotated_image_path"]).is_file()


def test_report_escapes_untrusted_content(tmp_path: Path) -> None:
    state = base_state(tmp_path, [])
    state["image_description"] = "<script>alert('x')</script>"
    meta = {"detector": "t", "llm": "m", "mock": True, "max_retries": 2}
    update = ReportAgent(meta)(state)
    html = Path(update["report_html_path"]).read_text(encoding="utf-8")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Aucune anomalie détectée" in html


# --- boucle de correction dans le graphe ------------------------------------------------


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    embedder, store = HashingEmbedder(), MemoryStore()
    ingest_directory(DOCS, store, embedder)
    return Retriever(store, embedder)


class CountingNode:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls = 0

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        self.calls += 1
        return self.inner(state, self.calls)


def build_agents(tmp_path: Path, retriever: Retriever, classification: Any, rag: Any = None):  # type: ignore[no-untyped-def]
    vlm = MockVLMClient()
    meta = {"detector": "heuristic", "llm": "mock", "mock": True, "max_retries": 2}
    return Agents(
        vision=VisionAgent(HeuristicDetector(0.35), vlm),
        classification=classification,
        rag=rag or RagAgent(retriever, vlm),
        evaluation=EvaluationAgent(RULES, max_retries=2),
        report=ReportAgent(meta),
    )


def test_graph_loops_back_twice_then_reports_low_confidence(
    tmp_path: Path, samples_dir: Path, retriever: Retriever
) -> None:
    real = ClassificationAgent(RULES, MockVLMClient())

    def always_wrong(state: InspectionState, call: int) -> dict[str, Any]:
        update = real(state)
        # incohérence volontaire : tout est classé « low »
        update["anomalies"] = [
            a.model_copy(update={"severity": "low"}) for a in update["anomalies"]
        ]
        return update

    node = CountingNode(always_wrong)
    graph = build_workflow(build_agents(tmp_path, retriever, node))
    state = make_state(tmp_path, samples_dir / "road_pothole_transverse.jpg")
    final = graph.invoke(state)
    assert node.calls == 3  # 1 passage + 2 retours arrière
    assert final["retry_count"] == 2
    assert final["low_confidence"] is True
    assert final["evaluation"]["valid"] is False
    assert Path(final["report_pdf_path"]).stat().st_size > 1000
    assert "faible confiance" in Path(final["report_html_path"]).read_text(encoding="utf-8")


def test_graph_recovers_after_one_correction(
    tmp_path: Path, samples_dir: Path, retriever: Retriever
) -> None:
    real = ClassificationAgent(RULES, MockVLMClient())

    def wrong_once(state: InspectionState, call: int) -> dict[str, Any]:
        update = real(state)
        if call == 1:
            update["anomalies"] = [
                a.model_copy(update={"severity": "low"}) for a in update["anomalies"]
            ]
        return update

    node = CountingNode(wrong_once)
    graph = build_workflow(build_agents(tmp_path, retriever, node))
    final = graph.invoke(make_state(tmp_path, samples_dir / "road_pothole_transverse.jpg"))
    assert node.calls == 2
    assert final["retry_count"] == 1
    assert final["evaluation"]["valid"] is True
    assert final["low_confidence"] is False


def test_graph_routes_hallucination_back_to_rag(
    tmp_path: Path, samples_dir: Path, retriever: Retriever
) -> None:
    real_rag = RagAgent(retriever, MockVLMClient())

    def hallucinating_once(state: InspectionState, call: int) -> dict[str, Any]:
        update = real_rag(state)
        if call == 1:
            for reco in update["recommendations"]:
                reco["quote"] = "Citation inventée de toutes pièces."
        return update

    rag_node = CountingNode(hallucinating_once)
    classification = CountingNode(lambda s, c: ClassificationAgent(RULES, MockVLMClient())(s))
    graph = build_workflow(build_agents(tmp_path, retriever, classification, rag_node))
    final = graph.invoke(make_state(tmp_path, samples_dir / "road_longitudinal_crack.jpg"))
    assert rag_node.calls == 2
    assert classification.calls == 1  # retour direct vers le RAG uniquement
    assert final["evaluation"]["valid"] is True


def test_report_lists_excerpts_sent_to_llm_without_quote(tmp_path: Path) -> None:
    state = base_state(tmp_path, [anomaly("high")])
    other = Reference(source="autre.md", page=3, excerpt="Texte **non cité**.", score=0.3)
    state["references"]["A1"].append(other)
    meta = {"detector": "t", "llm": "m", "mock": True, "max_retries": 2}
    html = Path(ReportAgent(meta)(state)["report_html_path"]).read_text(encoding="utf-8")
    assert "Documents techniques utilisés" in html
    assert "A1 · nid-de-poule — 2 extrait(s)" in html
    assert "[1] fiche.md" in html and "[2] autre.md</b>, page 3" in html
    assert html.count("source de l&#39;action") + html.count("source de l'action") == 1
    assert "Texte non cité." in html  # texte complet, sans gras Markdown
    assert "« Gravité élevée : réparer vite. »" not in html  # plus de citation sous l'action
