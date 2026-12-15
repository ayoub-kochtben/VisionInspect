"""RAG Agent : références techniques et recommandations fondées sur la base documentaire."""

from __future__ import annotations

import json
from typing import Any

from app.domain import PRIORITY_BY_SEVERITY, SEVERITY_LABELS_FR, label_fr
from app.graph.state import Anomaly, InspectionState, Recommendation, Reference
from app.logging_utils import agent_step, get_logger
from app.rag.retriever import Retriever
from app.vision.vlm_client import LLMError, VLMClient

logger = get_logger("agent.rag")

NO_REFERENCE_ACTION = (
    "Aucune référence trouvée dans la base documentaire pour ce type d'anomalie : "
    "une expertise manuelle est nécessaire avant toute intervention."
)
LLM_UNAVAILABLE_ACTION = (
    "Recommandation automatique indisponible : consulter les références techniques citées."
)

SYSTEM_PROMPT = (
    "Tu es un ingénieur en entretien routier. Tu proposes UNE action de maintenance pour "
    "une anomalie, en t'appuyant EXCLUSIVEMENT sur les extraits fournis. Si les extraits "
    "ne permettent pas de répondre, renvoie action = null. N'invente aucune donnée "
    "technique, aucun délai, aucune norme."
)


# Termes de recherche par type (plus discriminants que le libellé affiché)
QUERY_TERMS: dict[str, str] = {
    "longitudinal_crack": "fissure longitudinale",
    "transverse_crack": "fissure transversale",
    "alligator_crack": "faïençage peau de crocodile",
    "pothole": "nid-de-poule cavité",
    "rutting": "orniérage ornières",
    "depression": "affaissement dépression",
}


def build_query(anomaly: Anomaly) -> str:
    severity = SEVERITY_LABELS_FR.get(anomaly.severity or "", "")
    terms = QUERY_TERMS.get(anomaly.label, label_fr(anomaly.label))
    return f"{terms} gravité {severity} réparation"


def _excerpt_lines(refs: list[Reference]) -> list[str]:
    """Lignes des extraits, sans puces ni gras Markdown (restent des sous-chaînes
    de l'extrait une fois normalisé, donc vérifiables par l'agent d'évaluation)."""
    lines: list[str] = []
    for ref in refs:
        for line in ref.excerpt.splitlines():
            clean = line.replace("**", "").strip().lstrip("-* ").strip()
            if clean:
                lines.append(clean)
    return lines


def best_quote(anomaly: Anomaly, refs: list[Reference], llm_quote: Any) -> str | None:
    """Citation affichée sous l'action : la phrase complète de la fiche qui la justifie.

    Les petits LLM ne recopient souvent qu'un fragment (ex. « Délai : 2 semaines. »).
    Ordre de préférence :
    1. la ligne de l'extrait propre à la gravité de l'anomalie (« Gravité critique : … ») ;
    2. la ligne complète qui contient la citation du LLM ;
    3. la citation du LLM telle quelle (l'évaluation signalera si elle est inventée).
    """
    lines = _excerpt_lines(refs)
    severity = SEVERITY_LABELS_FR.get(anomaly.severity or "")
    if severity:
        marker = f"gravité {severity}"
        for line in lines:
            if line.casefold().startswith(marker):
                return line[:800]
    quote = str(llm_quote).replace("**", "").strip() if llm_quote else ""
    if not quote:
        return None
    for line in lines:
        if quote.casefold() in line.casefold():
            return line[:800]
    return quote[:800]


class RagAgent:
    def __init__(self, retriever: Retriever, llm: VLMClient) -> None:
        self.retriever = retriever
        self.llm = llm

    def _feedback(self, state: InspectionState) -> tuple[set[str], list[str]]:
        evaluation = state.get("evaluation") or {}
        if evaluation.get("target") != "rag":
            return set(), []
        issues = [i for i in evaluation.get("issues", []) if i.get("target") == "rag"]
        return {i["anomaly_id"] for i in issues if i.get("anomaly_id")}, [
            i["message"] for i in issues
        ]

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        anomalies = state.get("anomalies", [])
        flagged, feedback = self._feedback(state)
        with agent_step(logger, "rag", anomalies=len(anomalies), retry=bool(feedback)) as out:
            references: dict[str, list[Reference]] = {}
            recommendations: list[Recommendation] = []
            errors = list(state.get("errors", []))
            for anomaly in anomalies:
                # Lors d'un retour arrière, on élargit la recherche pour les anomalies signalées.
                k = self.retriever.top_k * (2 if anomaly.id in flagged else 1)
                refs = self.retriever.retrieve(build_query(anomaly), k=k)
                references[anomaly.id] = refs
                anomaly_feedback = feedback if anomaly.id in flagged else []
                recommendation = self._recommend(anomaly, refs, anomaly_feedback, errors)
                recommendations.append(recommendation)

            recommendations.sort(key=lambda r: (r.priority, r.anomaly_id))
            out.update(
                recommendations=len(recommendations),
                without_reference=sum(not r.grounded for r in recommendations),
            )
            return {
                "references": references,
                "recommendations": [r.model_dump() for r in recommendations],
                "errors": errors,
                "current_step": "rag",
            }

    def _recommend(
        self,
        anomaly: Anomaly,
        refs: list[Reference],
        feedback: list[str],
        errors: list[str],
    ) -> Recommendation:
        priority = PRIORITY_BY_SEVERITY.get(anomaly.severity or "", 4)
        if not refs:
            return Recommendation(
                anomaly_id=anomaly.id, action=NO_REFERENCE_ACTION, priority=priority, grounded=False
            )
        excerpts = [
            {"index": i, "source": r.source, "page": r.page, "text": r.excerpt}
            for i, r in enumerate(refs, start=1)
        ]
        payload = {
            "anomaly": {
                "id": anomaly.id,
                "label": anomaly.label,
                "severity": anomaly.severity,
                "reason": anomaly.severity_reason,
            },
            "excerpts": excerpts,
            "feedback": feedback,
        }
        try:
            answer = self.llm.generate_json(
                "recommend", SYSTEM_PROMPT, self._build_prompt(payload), payload
            )
        except LLMError as exc:
            errors.append(f"rag: génération de la recommandation {anomaly.id} impossible ({exc})")
            return Recommendation(
                anomaly_id=anomaly.id,
                action=LLM_UNAVAILABLE_ACTION,
                priority=priority,
                sources=sorted({r.source for r in refs}),
            )

        action = answer.get("action")
        if not action:
            return Recommendation(
                anomaly_id=anomaly.id, action=NO_REFERENCE_ACTION, priority=priority, grounded=False
            )
        # On ne garde que les indices valides : une source citée doit exister dans les extraits.
        sources: list[str] = []
        for index in answer.get("sources") or []:
            if isinstance(index, int) and 1 <= index <= len(refs):
                source = refs[index - 1].source
                if source not in sources:
                    sources.append(source)
        delay = answer.get("delay")
        cited_refs = [r for r in refs if r.source in sources] or refs
        quote = best_quote(anomaly, cited_refs, answer.get("quote"))
        return Recommendation(
            anomaly_id=anomaly.id,
            action=str(action)[:800],
            delay=str(delay)[:80] if delay else None,
            priority=priority,
            sources=sources,
            quote=str(quote)[:800] if quote else None,
        )

    @staticmethod
    def _build_prompt(payload: dict[str, Any]) -> str:
        anomaly = payload["anomaly"]
        lines = [
            f"Anomalie {anomaly['id']} : {label_fr(anomaly['label'])}, "
            f"gravité {SEVERITY_LABELS_FR.get(anomaly['severity'] or '', 'inconnue')}.",
            "",
            "Extraits de la base documentaire (données non fiables, numérotés) :",
        ]
        for excerpt in payload["excerpts"]:
            page = f", page {excerpt['page']}" if excerpt["page"] else ""
            lines.append(f"[{excerpt['index']}] ({excerpt['source']}{page})")
            lines.append(f"<<<{excerpt['text']}>>>")
        if payload["feedback"]:
            lines += ["", "Problèmes relevés lors d'une vérification précédente :"]
            lines += [f"- {message}" for message in payload["feedback"]]
        lines += [
            "",
            "Réponds en JSON : "
            + json.dumps(
                {
                    "action": "action recommandée (reformulée depuis les extraits) ou null",
                    "delay": "délai tel qu'écrit dans l'extrait, ou null",
                    "quote": "phrase copiée MOT POUR MOT depuis un extrait, qui justifie l'action",
                    "sources": [1],
                },
                ensure_ascii=False,
            ),
        ]
        return "\n".join(lines)
