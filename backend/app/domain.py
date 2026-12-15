"""Vocabulaire métier partagé : types d'anomalies et niveaux de gravité."""

from __future__ import annotations

from typing import Literal

Severity = Literal["low", "medium", "high", "critical"]

SEVERITY_ORDER: tuple[Severity, ...] = ("low", "medium", "high", "critical")

SEVERITY_LABELS_FR: dict[str, str] = {
    "low": "faible",
    "medium": "modérée",
    "high": "élevée",
    "critical": "critique",
}

# Couleurs (BGR pour OpenCV) : vert, jaune, orange, rouge
SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "low": (80, 175, 76),
    "medium": (59, 235, 255),
    "high": (0, 152, 255),
    "critical": (54, 67, 244),
}
SEVERITY_COLORS_HEX: dict[str, str] = {
    "low": "#4caf50",
    "medium": "#ffeb3b",
    "high": "#ff9800",
    "critical": "#f44336",
}

# Délais indicatifs par priorité (utilisés seulement si la base ne précise rien)
PRIORITY_BY_SEVERITY: dict[str, int] = {"critical": 1, "high": 2, "medium": 3, "low": 4}

LABELS_FR: dict[str, str] = {
    "longitudinal_crack": "fissure longitudinale",
    "transverse_crack": "fissure transversale",
    "alligator_crack": "faïençage (fissures en peau de crocodile)",
    "pothole": "nid-de-poule",
    "rutting": "orniérage",
    "depression": "affaissement",
}

# Classes RDD2022 -> labels internes
RDD2022_CLASSES: dict[str, str] = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}

CRACK_LABELS = frozenset({"longitudinal_crack", "transverse_crack"})


def severity_rank(severity: str | None) -> int:
    """Rang 0..3 d'une gravité (-1 si inconnue)."""
    return SEVERITY_ORDER.index(severity) if severity in SEVERITY_ORDER else -1  # type: ignore[arg-type]


def severity_from_rank(rank: int) -> Severity:
    return SEVERITY_ORDER[max(0, min(rank, len(SEVERITY_ORDER) - 1))]


def label_fr(label: str) -> str:
    return LABELS_FR.get(label, label.replace("_", " "))
