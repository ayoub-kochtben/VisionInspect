"""Moteur de règles de gravité chargé depuis `config/severity_rules.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from app.domain import SEVERITY_ORDER, Severity, severity_from_rank, severity_rank
from app.graph.state import Detection

Metric = Literal["length_ratio", "area_ratio"]
METRIC_LABELS_FR = {"length_ratio": "longueur relative", "area_ratio": "surface relative"}


@dataclass(frozen=True)
class LabelRule:
    metric: Metric
    thresholds: dict[str, float]
    min_severity: Severity | None = None


@dataclass(frozen=True)
class RuleResult:
    severity: Severity
    metric: Metric
    value: float
    borderline: bool
    reason: str
    # Niveaux que l'affinage LLM peut retenir : la gravité des règles, plus au plus
    # le niveau voisin situé du côté d'un seuil tout proche (jamais à l'opposé).
    allowed: tuple[Severity, ...] = ()


class SeverityRules:
    def __init__(
        self,
        labels: dict[str, LabelRule],
        default: LabelRule,
        borderline_margin: float = 0.15,
        low_confidence: float = 0.5,
    ) -> None:
        self.labels = labels
        self.default = default
        self.borderline_margin = borderline_margin
        self.low_confidence = low_confidence

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeverityRules:
        def parse(raw: dict[str, Any]) -> LabelRule:
            metric = raw.get("metric", "area_ratio")
            if metric not in METRIC_LABELS_FR:
                raise ValueError(f"Métrique inconnue dans les règles : {metric}")
            thresholds = {k: float(v) for k, v in raw.get("thresholds", {}).items()}
            for level in ("medium", "high", "critical"):
                if level not in thresholds:
                    raise ValueError(f"Seuil '{level}' manquant pour la métrique {metric}")
            if not thresholds["medium"] <= thresholds["high"] <= thresholds["critical"]:
                raise ValueError("Les seuils doivent être croissants (medium <= high <= critical)")
            minimum = raw.get("min_severity")
            if minimum is not None and minimum not in SEVERITY_ORDER:
                raise ValueError(f"min_severity invalide : {minimum}")
            return LabelRule(metric=metric, thresholds=thresholds, min_severity=minimum)

        return cls(
            labels={name: parse(raw) for name, raw in (data.get("labels") or {}).items()},
            default=parse(
                data.get("default")
                or {"thresholds": {"medium": 0.01, "high": 0.04, "critical": 0.1}}
            ),
            borderline_margin=float(data.get("borderline_margin", 0.15)),
            low_confidence=float(data.get("low_confidence", 0.5)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SeverityRules:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    def rule_for(self, label: str) -> LabelRule:
        return self.labels.get(label, self.default)

    @staticmethod
    def metric_value(detection: Detection, metric: Metric, image_size: tuple[int, int]) -> float:
        width, height = image_size
        if metric == "length_ratio":
            x1, y1, x2, y2 = detection.bbox
            length = detection.length_px or int(np.hypot(x2 - x1, y2 - y1))
            return length / float(np.hypot(width, height))
        return detection.area_px / float(max(1, width * height))

    def evaluate(self, detection: Detection, image_size: tuple[int, int]) -> RuleResult:
        rule = self.rule_for(detection.label)
        value = self.metric_value(detection, rule.metric, image_size)
        severity: Severity = "low"
        for level in ("medium", "high", "critical"):
            if value >= rule.thresholds[level]:
                severity = level  # type: ignore[assignment]
        floor_applied = False
        if rule.min_severity and severity_rank(severity) < severity_rank(rule.min_severity):
            severity = rule.min_severity
            floor_applied = True
        allowed = self._allowed_levels(value, severity, rule)
        near_threshold = any(
            abs(value - threshold) <= self.borderline_margin * threshold
            for threshold in rule.thresholds.values()
            if threshold > 0
        )
        borderline = near_threshold or detection.confidence < self.low_confidence
        reason = (
            f"{METRIC_LABELS_FR[rule.metric]} {value:.1%} "
            f"(seuils : moyen {rule.thresholds['medium']:.1%}, "
            f"élevé {rule.thresholds['high']:.1%}, critique {rule.thresholds['critical']:.1%})"
        )
        if floor_applied:
            reason += f" ; niveau plancher « {rule.min_severity} » pour ce type"
        return RuleResult(severity, rule.metric, value, borderline, reason, allowed)

    def _allowed_levels(
        self, value: float, severity: Severity, rule: LabelRule
    ) -> tuple[Severity, ...]:
        """Gravités défendables au vu de la mesure.

        - juste au-dessus du seuil qui fixe le niveau actuel : on peut descendre d'un cran ;
        - juste en dessous du seuil suivant : on peut monter d'un cran.
        Une mesure nettement au-delà d'un seuil ne peut pas être contredite, même si la
        confiance de détection est faible, et le niveau plancher est toujours respecté.
        """
        rank = severity_rank(severity)
        levels = {rank}
        for level in ("medium", "high", "critical"):
            threshold = rule.thresholds[level]
            if threshold <= 0 or abs(value - threshold) > self.borderline_margin * threshold:
                continue
            level_rank = severity_rank(level)
            if value >= threshold and level_rank == rank:
                levels.add(rank - 1)
            elif value < threshold and level_rank == rank + 1:
                levels.add(rank + 1)
        floor = severity_rank(rule.min_severity) if rule.min_severity else 0
        return tuple(severity_from_rank(r) for r in sorted(levels) if r >= max(0, floor))

    @staticmethod
    def clamp(candidate: str | None, reference: Severity, max_shift: int) -> Severity:
        """Limite l'écart entre une gravité proposée et la référence des règles."""
        if candidate not in SEVERITY_ORDER:
            return reference
        ref = severity_rank(reference)
        rank = severity_rank(candidate)
        return severity_from_rank(min(max(rank, ref - max_shift), ref + max_shift))
