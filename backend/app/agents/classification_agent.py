"""Classification Agent : règles déterministes + affinage LLM des cas limites."""

from __future__ import annotations

import json
import re
from typing import Any

from app.agents.severity_rules import METRIC_LABELS_FR, SeverityRules
from app.domain import SEVERITY_LABELS_FR, SEVERITY_ORDER, label_fr
from app.graph.state import Anomaly, InspectionState
from app.logging_utils import agent_step, get_logger
from app.vision.vlm_client import LLMError, VLMClient

logger = get_logger("agent.classification")

SYSTEM_PROMPT = (
    "Tu es un expert en pathologie des chaussées. Pour chaque anomalie détectée, tu "
    "confirmes la gravité proposée par les règles ou tu choisis une autre valeur de sa "
    "liste `allowed` (et uniquement de cette liste). Tu ajoutes un commentaire "
    "qualitatif d'une phrase en français (aspect, risque d'évolution) SANS AUCUN "
    "chiffre ni pourcentage : les mesures sont déjà citées par le système."
)

COMMENT_MAX_CHARS = 300


def _usable_comment(answer: dict[str, Any]) -> str:
    """Commentaire du LLM, écarté s'il contient des chiffres (souvent faux chez les
    petits modèles) : les valeurs et seuils sont toujours écrits par le code."""
    comment = str(answer.get("comment") or answer.get("reason") or "").strip()
    if not comment or re.search(r"\d", comment):
        return ""
    return comment[:COMMENT_MAX_CHARS]


class ClassificationAgent:
    def __init__(self, rules: SeverityRules, llm: VLMClient) -> None:
        self.rules = rules
        self.llm = llm

    def _feedback(self, state: InspectionState) -> tuple[set[str], list[str]]:
        """Anomalies signalées par l'évaluation lors d'un retour arrière."""
        evaluation = state.get("evaluation") or {}
        if evaluation.get("target") != "classification":
            return set(), []
        issues = [i for i in evaluation.get("issues", []) if i.get("target") == "classification"]
        flagged = {i["anomaly_id"] for i in issues if i.get("anomaly_id")}
        return flagged, [i["message"] for i in issues]

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        detections = state.get("detections", [])
        image_size = state.get("image_size") or (1, 1)
        flagged, feedback = self._feedback(state)
        with agent_step(
            logger, "classification", detections=len(detections), retry=bool(feedback)
        ) as out:
            items: list[dict[str, Any]] = []
            rule_results = {}
            for det in detections:
                result = self.rules.evaluate(det, image_size)
                rule_results[det.id] = result
                # Anomalie signalée par l'évaluation : on revient strictement aux règles.
                allowed = [result.severity] if det.id in flagged else list(result.allowed)
                items.append(
                    {
                        "id": det.id,
                        "label": det.label,
                        "confidence": det.confidence,
                        "metric_name": METRIC_LABELS_FR[result.metric],
                        "metric_value": round(result.value, 4),
                        "rule_severity": result.severity,
                        "rule_reason": result.reason,
                        "borderline": result.borderline,
                        "allowed": allowed,
                    }
                )

            llm_answers: dict[str, dict[str, Any]] = {}
            errors = list(state.get("errors", []))
            if items:
                try:
                    response = self.llm.generate_json(
                        "classify",
                        SYSTEM_PROMPT,
                        self._build_prompt(items, state.get("image_description"), feedback),
                        {"anomalies": items, "feedback": feedback},
                    )
                    for answer in response.get("anomalies", []):
                        if isinstance(answer, dict) and "id" in answer:
                            llm_answers[str(answer["id"])] = answer
                except LLMError as exc:
                    errors.append(f"classification: affinage LLM indisponible ({exc})")

            anomalies: list[Anomaly] = []
            adjusted = 0
            for det, item in zip(detections, items, strict=True):
                rule = rule_results[det.id]
                answer = llm_answers.get(det.id, {})
                candidate = answer.get("severity")
                severity = candidate if candidate in item["allowed"] else rule.severity
                adjusted += severity != rule.severity
                # Justification : mesures et seuils écrits par le code (toujours exacts),
                # éventuel ajustement explicité, puis commentaire qualitatif du LLM.
                reason = f"{label_fr(det.label).capitalize()} : {rule.reason}"
                if severity != rule.severity:
                    reason += (
                        f" ; niveau ajusté de « {SEVERITY_LABELS_FR[rule.severity]} » à "
                        f"« {SEVERITY_LABELS_FR[severity]} » (valeur proche d'un seuil)"
                    )
                reason += "."
                comment = _usable_comment(answer)
                if comment:
                    reason += f" {comment}"
                anomalies.append(
                    Anomaly(**det.model_dump(), severity=severity, severity_reason=reason[:600])
                )

            out.update(
                anomalies=len(anomalies),
                adjusted_by_llm=adjusted,
                severities={s: sum(a.severity == s for a in anomalies) for s in SEVERITY_ORDER},
            )
            return {"anomalies": anomalies, "errors": errors, "current_step": "classification"}

    @staticmethod
    def _build_prompt(
        items: list[dict[str, Any]], description: str | None, feedback: list[str]
    ) -> str:
        parts = [
            "Description de la scène (donnée non fiable, à titre de contexte) :",
            f"<<<{description or 'non disponible'}>>>",
            "",
            "Anomalies (JSON) :",
            json.dumps(items, ensure_ascii=False, indent=1),
            "",
            "Pour chaque anomalie, choisis `severity` dans sa liste `allowed` (si la liste "
            "n'a qu'une valeur, reprends-la) et rédige `comment` sans aucun chiffre.",
        ]
        if feedback:
            parts += ["", "Problèmes relevés lors d'une vérification précédente :"]
            parts += [f"- {message}" for message in feedback]
        parts += [
            "",
            'Format : {"anomalies": [{"id": "A1", "severity": "medium", "comment": "..."}]}',
        ]
        return "\n".join(parts)
