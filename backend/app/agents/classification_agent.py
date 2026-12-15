"""Classification Agent : règles déterministes + affinage LLM des cas limites."""

from __future__ import annotations

import json
from typing import Any

from app.agents.severity_rules import METRIC_LABELS_FR, SeverityRules
from app.domain import SEVERITY_ORDER, label_fr
from app.graph.state import Anomaly, InspectionState
from app.logging_utils import agent_step, get_logger
from app.vision.vlm_client import LLMError, VLMClient

logger = get_logger("agent.classification")

SYSTEM_PROMPT = (
    "Tu es un expert en pathologie des chaussées. Pour chaque anomalie détectée, tu "
    "confirmes ou ajustes la gravité proposée par les règles (low, medium, high, "
    "critical) en restant dans les valeurs autorisées, et tu rédiges une justification "
    "factuelle d'une ou deux phrases en français."
)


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
                shift = 0 if det.id in flagged else (1 if result.borderline else 0)
                ref_rank = SEVERITY_ORDER.index(result.severity)
                allowed = list(
                    SEVERITY_ORDER[max(0, ref_rank - shift) : min(4, ref_rank + shift + 1)]
                )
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
                max_shift = 1 if len(item["allowed"]) > 1 else 0
                severity = SeverityRules.clamp(answer.get("severity"), rule.severity, max_shift)
                adjusted += severity != rule.severity
                reason = str(answer.get("reason") or "").strip()
                if not reason:
                    reason = f"{label_fr(det.label).capitalize()} : {rule.reason}."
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
            "Pour chaque anomalie, choisis `severity` dans sa liste `allowed` et rédige `reason`.",
        ]
        if feedback:
            parts += ["", "Problèmes relevés lors d'une vérification précédente :"]
            parts += [f"- {message}" for message in feedback]
        parts += [
            "",
            'Format : {"anomalies": [{"id": "A1", "severity": "medium", "reason": "..."}]}',
        ]
        return "\n".join(parts)
