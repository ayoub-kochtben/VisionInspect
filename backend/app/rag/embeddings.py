"""Embeddings : sentence-transformers (sémantique) ou hachage (léger, sans dépendance)."""

from __future__ import annotations

import re
import unicodedata
import zlib
from typing import Protocol

import numpy as np

from app.config import Settings
from app.logging_utils import get_logger

logger = get_logger("embeddings")

FRENCH_STOPWORDS = frozenset(
    [
        "au",
        "aux",
        "avec",
        "ce",
        "ces",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "en",
        "et",
        "eux",
        "il",
        "je",
        "la",
        "le",
        "les",
        "leur",
        "lui",
        "ma",
        "mais",
        "me",
        "meme",
        "mes",
        "moi",
        "mon",
        "ne",
        "nos",
        "notre",
        "nous",
        "on",
        "ou",
        "par",
        "pas",
        "pour",
        "qu",
        "que",
        "qui",
        "sa",
        "se",
        "ses",
        "son",
        "sur",
        "ta",
        "te",
        "tes",
        "toi",
        "ton",
        "tu",
        "un",
        "une",
        "vos",
        "votre",
        "vous",
        "est",
        "sont",
        "ete",
        "etre",
        "avoir",
        "fait",
        "plus",
        "tout",
        "tous",
        "toute",
        "toutes",
        "lors",
        "afin",
        "cette",
        "cet",
        "entre",
        "sans",
        "sous",
        "apres",
        "avant",
        "ainsi",
        "selon",
        "tres",
        "peu",
    ]
)


class Embedder(Protocol):
    id: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalize_tokens(text: str) -> list[str]:
    """Minuscules, sans accents, mots vides retirés, racinisation légère."""
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    tokens = []
    for word in re.findall(r"[a-z0-9]+", ascii_text):
        if len(word) < 3 or word in FRENCH_STOPWORDS:
            continue
        if len(word) > 3 and word[-1] in "sx":
            word = word[:-1]
        tokens.append(word[:6])
    return tokens


class HashingEmbedder:
    """Sac de mots haché (unigrammes + bigrammes), normalisé L2.

    Déterministe et instantané : utilisé pour les tests et quand
    sentence-transformers n'est pas installé. Moins pertinent qu'un modèle
    sémantique (pas de synonymes), mais suffisant sur un corpus métier ciblé.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.id = f"hash{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = normalize_tokens(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for feature in features:
            digest = zlib.crc32(feature.encode())
            weight = 1.0 if "_" not in feature else 0.5
            vector[digest % self.dim] += weight if digest & 1 else -weight
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension() or 384)
        self.id = "st_" + re.sub(r"[^a-zA-Z0-9]+", "_", model_name)[-40:]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "hash":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(settings.embedding_model)
    except Exception as exc:  # ImportError, téléchargement impossible, etc.
        if settings.embedding_backend == "sentence-transformers":
            raise
        logger.warning(
            "sentence-transformers indisponible : embeddings par hachage",
            extra={"data": {"reason": type(exc).__name__}},
        )
        return HashingEmbedder()
