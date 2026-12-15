"""Recherche d'extraits pertinents dans la base documentaire."""

from __future__ import annotations

from app.graph.state import Reference
from app.rag.embeddings import Embedder
from app.rag.store import VectorStore


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        top_k: int = 4,
        score_threshold: float = 0.25,
        relative_cutoff: float = 0.7,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold
        # Ne garde que les extraits proches du meilleur (évite le bruit des termes génériques)
        self.relative_cutoff = relative_cutoff

    def retrieve(self, query: str, k: int | None = None) -> list[Reference]:
        """Extraits dont le score dépasse le seuil, triés par pertinence décroissante."""
        if not query.strip():
            return []
        vector = self.embedder.embed([query])[0]
        hits = sorted(self.store.query(vector, k or self.top_k), key=lambda hit: -hit[1])
        best = hits[0][1] if hits else 0.0
        minimum = max(self.score_threshold, best * self.relative_cutoff)
        references: list[Reference] = []
        seen: set[str] = set()
        for chunk, score in hits:
            if score < minimum or chunk.id in seen:
                continue
            seen.add(chunk.id)
            references.append(
                Reference(
                    source=chunk.source, page=chunk.page, excerpt=chunk.text, score=round(score, 4)
                )
            )
        return references
