"""Construction du graphe LangGraph à 5 agents.

START → vision → classification → rag → evaluation ─┬─(valide)──────────► report → END
                                                    └─(invalide, ≤ N fois)─► classification | rag
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.classification_agent import ClassificationAgent
from app.agents.evaluation_agent import EvaluationAgent, route_after_evaluation
from app.agents.rag_agent import RagAgent
from app.agents.report_agent import ReportAgent
from app.agents.severity_rules import SeverityRules
from app.agents.vision_agent import VisionAgent
from app.config import Settings
from app.graph.state import InspectionState
from app.rag.embeddings import build_embedder
from app.rag.ingest import ingest_directory
from app.rag.retriever import Retriever
from app.rag.store import VectorStore, build_store
from app.vision.detector import Detector, build_detector
from app.vision.vlm_client import VLMClient, build_vlm_client

Node = Callable[[InspectionState], dict[str, Any]]
STEPS: tuple[str, ...] = ("vision", "classification", "rag", "evaluation", "report")


@dataclass
class Agents:
    vision: Node
    classification: Node
    rag: Node
    evaluation: Node
    report: Node


def build_workflow(agents: Agents):  # type: ignore[no-untyped-def]
    graph = StateGraph(InspectionState)
    graph.add_node("vision", agents.vision)
    graph.add_node("classification", agents.classification)
    graph.add_node("rag", agents.rag)
    graph.add_node("evaluation", agents.evaluation)
    graph.add_node("report", agents.report)

    graph.add_edge(START, "vision")
    graph.add_edge("vision", "classification")
    graph.add_edge("classification", "rag")
    graph.add_edge("rag", "evaluation")
    graph.add_conditional_edges(
        "evaluation",
        route_after_evaluation,
        {"report": "report", "classification": "classification", "rag": "rag"},
    )
    graph.add_edge("report", END)
    return graph.compile()


@dataclass
class Components:
    """Dépendances partagées (chargées une seule fois par processus)."""

    detector: Detector
    vlm: VLMClient
    retriever: Retriever
    rules: SeverityRules


def build_components(
    settings: Settings,
    *,
    detector: Detector | None = None,
    vlm: VLMClient | None = None,
    store: VectorStore | None = None,
) -> Components:
    embedder = build_embedder(settings)
    store = store or build_store(settings, embedder.id)
    if settings.auto_ingest_docs and store.count() == 0:
        docs = settings.resolve(settings.docs_path)
        if docs.is_dir():
            ingest_directory(docs, store, embedder)
    return Components(
        detector=detector or build_detector(settings),
        vlm=vlm or build_vlm_client(settings),
        retriever=Retriever(store, embedder, settings.rag_top_k, settings.rag_score_threshold),
        rules=SeverityRules.from_yaml(settings.resolve(settings.severity_rules_path)),
    )


def build_agents(settings: Settings, components: Components) -> Agents:
    meta = {
        "detector": components.detector.name,
        "llm": components.vlm.name,
        "mock": settings.use_mock_llm,
        "max_retries": settings.max_eval_retries,
    }
    return Agents(
        vision=VisionAgent(
            components.detector,
            components.vlm,
            settings.max_image_side,
            vlm_fallback=settings.vlm_fallback_detection,
        ),
        classification=ClassificationAgent(components.rules, components.vlm),
        rag=RagAgent(components.retriever, components.vlm),
        evaluation=EvaluationAgent(components.rules, settings.max_eval_retries),
        report=ReportAgent(meta, settings.max_image_side),
    )
