"""Evaluation Agent : contrôles de cohérence et décision de retour arrière.

Contrôles (déterministes, donc reproductibles et testables) :
1. cohérence gravité / mesures et justification ;
2. chaque recommandation fondée cite au moins une référence existante ;
3. les citations correspondent réellement aux extraits (pas d'hallucination) ;
4. aucune anomalie sans gravité ;
5. cohérence détections / description VLM (avertissement, non bloquant).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.agents.severity_rules import SeverityRules
from app.domain import CRACK_LABELS, severity_rank
from app.graph.state import Anomaly, EvaluationIssue, InspectionState, Reference
from app.logging_utils import agent_step, get_logger

logger = get_logger("agent.evaluation")

DAMAGE_WORDS = (
    "fissur",
    "nid-de-poule",
    "nids-de-poule",
    "faiencage",
    "cavite",
    "degrad",
    "crack",
    "pothole",
    "orniere",
    "affaissement",
    # termes courants employés par les VLM (« grand trou », « crevasses », « dégâts »)
    "crevass",
    "degat",
    "fente",
    "cassure",
    "craquel",
)
# Mots courts comparés en entier (« trou » ne doit pas reconnaître « trouve »)
DAMAGE_EXACT_WORDS = frozenset({"trou", "trous", "hole", "holes"})
GOOD_CONDITION_WORDS = (
    "aucune degradation",
    "bon etat",
    "etat correct",
    "semble correct",
    "no damage",
    "good condition",
)
# Mots qui annulent une mention de dégradation qui les suit de près
# (« sans dégradations majeures », « pas de fissure », « aucun nid-de-poule »)
NEGATION_WORDS = frozenset({"sans", "aucun", "aucune", "pas", "ni", "no", "without", "absence"})
NEGATION_WINDOW = 5  # nombre de mots examinés avant la mention


def damage_mentions(text: str) -> tuple[int, int]:
    """Compte les mentions de dégradation (affirmées, niées) dans un texte normalisé."""
    affirmed = negated = 0
    for clause in re.split(r"[.;:!?,]", text):
        words = clause.split()
        for position, word in enumerate(words):
            is_damage = word in DAMAGE_EXACT_WORDS or any(
                word.startswith(damage) for damage in DAMAGE_WORDS
            )
            if not is_damage:
                continue
            before = words[max(0, position - NEGATION_WINDOW) : position]
            if any(w in NEGATION_WORDS for w in before):
                negated += 1
            else:
                affirmed += 1
    return affirmed, negated


MINOR_WORDS = ("micro-fissure", "microfissure", "fissure fine", "fissure tres fine", "superficiel")


def normalize_text(text: str) -> str:
    """Minuscules, sans accents ni mise en forme Markdown, espaces compactés."""
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    ascii_text = ascii_text.replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", ascii_text).strip()


class EvaluationAgent:
    def __init__(self, rules: SeverityRules, max_retries: int = 2) -> None:
        self.rules = rules
        self.max_retries = max_retries

    # -- contrôles ---------------------------------------------------------------

    def _check_severities(
        self, anomalies: list[Anomaly], image_size: tuple[int, int]
    ) -> list[EvaluationIssue]:
        issues: list[EvaluationIssue] = []
        for anomaly in anomalies:
            if anomaly.severity is None:
                issues.append(
                    EvaluationIssue(
                        check="severity_missing",
                        message=f"L'anomalie {anomaly.id} n'a pas de gravité.",
                        target="classification",
                        anomaly_id=anomaly.id,
                    )
                )
                continue
            expected = self.rules.evaluate(anomaly, image_size)
            gap = abs(severity_rank(anomaly.severity) - severity_rank(expected.severity))
            if gap >= 2:
                issues.append(
                    EvaluationIssue(
                        check="severity_consistency",
                        message=(
                            f"Gravité « {anomaly.severity} » de {anomaly.id} incohérente avec "
                            f"les mesures ({expected.reason}) : niveau attendu proche de "
                            f"« {expected.severity} »."
                        ),
                        target="classification",
                        anomaly_id=anomaly.id,
                    )
                )
                continue
            reason = normalize_text(anomaly.severity_reason or "")
            if (
                anomaly.label in CRACK_LABELS
                and anomaly.severity == "critical"
                and any(word in reason for word in MINOR_WORDS)
            ):
                issues.append(
                    EvaluationIssue(
                        check="severity_consistency",
                        message=(
                            f"{anomaly.id} est classée « critical » alors que sa justification "
                            "décrit une fissure fine ou superficielle."
                        ),
                        target="classification",
                        anomaly_id=anomaly.id,
                    )
                )
        return issues

    @staticmethod
    def _check_recommendations(
        anomalies: list[Anomaly],
        references: dict[str, list[Reference]],
        recommendations: list[dict[str, Any]],
    ) -> list[EvaluationIssue]:
        issues: list[EvaluationIssue] = []
        by_anomaly = {r.get("anomaly_id"): r for r in recommendations}
        for anomaly in anomalies:
            reco = by_anomaly.get(anomaly.id)
            refs = references.get(anomaly.id, [])
            if reco is None:
                issues.append(
                    EvaluationIssue(
                        check="recommendation_missing",
                        message=f"Aucune recommandation pour {anomaly.id}.",
                        target="rag",
                        anomaly_id=anomaly.id,
                    )
                )
                continue
            if not reco.get("grounded", True):
                if refs:
                    issues.append(
                        EvaluationIssue(
                            check="citations",
                            message=(
                                f"{anomaly.id} : des extraits existent mais aucune action n'en "
                                "a été tirée (vérification manuelle conseillée)."
                            ),
                            blocking=False,
                            anomaly_id=anomaly.id,
                        )
                    )
                continue
            known_sources = {ref.source for ref in refs}
            cited = list(reco.get("sources") or [])
            if not cited:
                issues.append(
                    EvaluationIssue(
                        check="citations",
                        message=f"La recommandation de {anomaly.id} ne cite aucune référence.",
                        target="rag",
                        anomaly_id=anomaly.id,
                    )
                )
            unknown = [s for s in cited if s not in known_sources]
            if unknown:
                issues.append(
                    EvaluationIssue(
                        check="citations",
                        message=(
                            f"La recommandation de {anomaly.id} cite des sources absentes des "
                            f"références récupérées : {', '.join(unknown)}."
                        ),
                        target="rag",
                        anomaly_id=anomaly.id,
                    )
                )
            quote = reco.get("quote")
            if quote:
                cited_refs = [r for r in refs if r.source in cited] or refs
                normalized_quote = normalize_text(quote)
                if not any(normalized_quote in normalize_text(r.excerpt) for r in cited_refs):
                    issues.append(
                        EvaluationIssue(
                            check="hallucination",
                            message=(
                                f"La citation de {anomaly.id} ne correspond à aucun extrait "
                                "récupéré (possible hallucination)."
                            ),
                            target="rag",
                            anomaly_id=anomaly.id,
                        )
                    )
        return issues

    @staticmethod
    def _check_vlm_consistency(
        anomalies: list[Anomaly], description: str | None
    ) -> list[EvaluationIssue]:
        if not description:
            return [
                EvaluationIssue(
                    check="vlm_consistency",
                    message="Description VLM indisponible : contrôle croisé impossible.",
                    blocking=False,
                )
            ]
        text = normalize_text(description)
        affirmed, negated = damage_mentions(text)
        good_words = any(word in text for word in GOOD_CONDITION_WORDS)
        mentions_damage = affirmed > 0
        # Bon état : formule explicite, ou dégradations seulement niées
        # (« sans dégradations majeures »), sans aucune dégradation affirmée.
        says_good = affirmed == 0 and (good_words or negated > 0)
        if not anomalies and mentions_damage and not good_words:
            return [
                EvaluationIssue(
                    check="vlm_consistency",
                    message=(
                        "Le VLM décrit des dégradations alors qu'aucune anomalie n'a été "
                        "détectée : possible faux négatif du détecteur."
                    ),
                    blocking=False,
                )
            ]
        if anomalies and says_good:
            serious = [a for a in anomalies if severity_rank(a.severity) >= 2]
            return [
                EvaluationIssue(
                    check="vlm_consistency",
                    message=(
                        "Le VLM décrit une chaussée en bon état alors que "
                        f"{len(anomalies)} anomalie(s) ont été détectées"
                        + (
                            f", dont {len(serious)} de gravité élevée ou critique"
                            if serious
                            else ""
                        )
                        + " : possible faux positif."
                    ),
                    blocking=False,
                )
            ]
        return []

    # -- exécution ---------------------------------------------------------------

    def __call__(self, state: InspectionState) -> dict[str, Any]:
        anomalies = state.get("anomalies", [])
        retry_count = int(state.get("retry_count", 0))
        with agent_step(logger, "evaluation", anomalies=len(anomalies), retry=retry_count) as out:
            issues = (
                self._check_severities(anomalies, state.get("image_size") or (1, 1))
                + self._check_recommendations(
                    anomalies, state.get("references", {}), state.get("recommendations", [])
                )
                + self._check_vlm_consistency(anomalies, state.get("image_description"))
            )
            blocking = [i for i in issues if i.blocking]
            valid = not blocking
            target = None
            if any(i.target == "classification" for i in blocking):
                target = "classification"  # le RAG sera de toute façon rejoué ensuite
            elif blocking:
                target = "rag"

            low_confidence = bool(state.get("low_confidence", False))
            action = "report"
            if not valid:
                if retry_count < self.max_retries:
                    retry_count += 1
                    action = "retry"
                else:
                    low_confidence = True

            evaluation = {
                "valid": valid,
                "issues": [i.model_dump() for i in issues],
                "target": target,
                "action": action,
                "attempt": retry_count,
            }
            out.update(
                valid=valid,
                blocking=len(blocking),
                warnings=len(issues) - len(blocking),
                action=action,
                target=target,
            )
            return {
                "evaluation": evaluation,
                "retry_count": retry_count,
                "low_confidence": low_confidence,
                "current_step": "evaluation",
            }


def route_after_evaluation(state: InspectionState) -> str:
    """Routage conditionnel : rapport, ou retour vers l'agent fautif."""
    evaluation = state.get("evaluation") or {}
    if evaluation.get("action") == "retry" and evaluation.get("target") in {
        "classification",
        "rag",
    }:
        return str(evaluation["target"])
    return "report"
