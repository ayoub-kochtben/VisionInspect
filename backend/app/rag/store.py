"""Interface `VectorStore` commune (Chroma, FAISS, mémoire).

Les agents ne dépendent que de cette interface : changer de base vectorielle
se fait par configuration (`VECTORSTORE=chroma|faiss|memory`).
"""

from __future__ import annotations

import contextlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.config import Settings


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int | None = None


class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...

    @abstractmethod
    def query(self, embedding: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Retourne les k plus proches voisins avec un score de similarité cosinus."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def reset(self) -> None: ...


class MemoryStore(VectorStore):
    """Stockage en mémoire (numpy) : tests et petits corpus."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])
        self.chunks.extend(chunks)

    def query(self, embedding: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self.matrix @ np.asarray(embedding, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def count(self) -> int:
        return len(self.chunks)

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


class ChromaStore(VectorStore):
    def __init__(self, path: Path, collection: str) -> None:
        import chromadb

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._name = collection
        self._collection = self._open()

    def _open(self):  # type: ignore[no-untyped-def]
        return self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        self._collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
            metadatas=[
                {"source": c.source, "page": c.page if c.page is not None else -1} for c in chunks
            ],
        )

    def query(self, embedding: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[tuple[Chunk, float]] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            page = int(meta.get("page", -1))
            chunk = Chunk(chunk_id, text or "", str(meta["source"]), page if page >= 0 else None)
            hits.append((chunk, 1.0 - float(distance)))
        return hits

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        with contextlib.suppress(Exception):  # collection absente
            self._client.delete_collection(self._name)
        self._collection = self._open()


class FaissStore(VectorStore):
    """Index FAISS (produit scalaire sur vecteurs normalisés) + métadonnées JSON."""

    def __init__(self, path: Path, collection: str) -> None:
        import faiss

        self._faiss = faiss
        self._dir = path / collection
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.faiss"
        self._meta_path = self._dir / "chunks.json"
        self.chunks: list[Chunk] = []
        self.index = None
        if self._index_path.exists() and self._meta_path.exists():
            self.index = faiss.read_index(str(self._index_path))
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**item) for item in raw]

    def _save(self) -> None:
        if self.index is not None:
            self._faiss.write_index(self.index, str(self._index_path))
        self._meta_path.write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False), encoding="utf-8"
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if self.index is None:
            self.index = self._faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._save()

    def query(self, embedding: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        vector = np.ascontiguousarray([embedding], dtype=np.float32)
        scores, indices = self.index.search(vector, min(k, len(self.chunks)))
        return [
            (self.chunks[i], float(s)) for s, i in zip(scores[0], indices[0], strict=True) if i >= 0
        ]

    def count(self) -> int:
        return len(self.chunks)

    def reset(self) -> None:
        self.index = None
        self.chunks = []
        for file in (self._index_path, self._meta_path):
            file.unlink(missing_ok=True)


def build_store(settings: Settings, embedder_id: str) -> VectorStore:
    collection = f"visioninspect_{embedder_id}"
    path = settings.resolve(settings.vectorstore_path)
    if settings.vectorstore == "chroma":
        return ChromaStore(path, collection)
    if settings.vectorstore == "faiss":
        return FaissStore(path, collection)
    return MemoryStore()
