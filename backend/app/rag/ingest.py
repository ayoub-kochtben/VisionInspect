"""Chargement, découpage et indexation des documents techniques."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.logging_utils import get_logger
from app.rag.embeddings import Embedder
from app.rag.store import Chunk, VectorStore

logger = get_logger("rag.ingest")

SUPPORTED_DOCS = {".md", ".txt", ".pdf"}
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Page:
    source: str
    page: int | None
    text: str


def count_tokens(text: str) -> int:
    """Approximation du nombre de tokens (mots + ponctuation)."""
    return len(TOKEN_RE.findall(text))


def load_documents(docs_dir: Path) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(docs_dir.iterdir()):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in SUPPORTED_DOCS:
            continue
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for number, pdf_page in enumerate(reader.pages, start=1):
                text = (pdf_page.extract_text() or "").strip()
                if text:
                    pages.append(Page(path.name, number, text))
        else:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                pages.append(Page(path.name, None, text))
    return pages


def _split_long(paragraph: str, max_tokens: int) -> list[str]:
    words = paragraph.split()
    pieces, current = [], []
    for word in words:
        current.append(word)
        if count_tokens(" ".join(current)) >= max_tokens:
            pieces.append(" ".join(current))
            current = []
    if current:
        pieces.append(" ".join(current))
    return pieces


def _tail(text: str, tokens: int) -> str:
    """Derniers mots d'un texte représentant environ `tokens` tokens."""
    words = text.split()
    tail: list[str] = []
    while words and count_tokens(" ".join(tail)) < tokens:
        tail.insert(0, words.pop())
    return " ".join(tail)


def chunk_text(
    text: str, chunk_size: int = 600, overlap: int = 80, max_size: int = 800
) -> list[str]:
    """Découpe en chunks de ~`chunk_size` tokens (≤ `max_size`) avec chevauchement.

    Les paragraphes sont regroupés tant que la taille cible n'est pas atteinte, afin de
    ne pas couper une section au milieu ; un paragraphe trop long est découpé par mots.
    """
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        paragraphs.extend(
            _split_long(block, max_size - overlap) if count_tokens(block) > max_size else [block]
        )

    def join(parts: list[str]) -> str:
        return "\n\n".join(parts)

    chunks: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        if current and count_tokens(join(current + [paragraph])) > max_size:
            chunks.append(join(current))
            current = [_tail(chunks[-1], overlap)]
        current.append(paragraph)
        if count_tokens(join(current)) >= chunk_size:
            chunks.append(join(current))
            current = [_tail(chunks[-1], overlap)]
    # Reste : seulement s'il contient autre chose que le chevauchement du chunk précédent
    if current and (len(current) > 1 or not chunks):
        chunks.append(join(current))
    return chunks


def build_chunks(pages: list[Page], chunk_size: int = 600, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for index, text in enumerate(chunk_text(page.text, chunk_size, overlap)):
            digest = hashlib.sha1(f"{page.source}:{page.page}:{index}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=text, source=page.source, page=page.page))
    return chunks


def ingest_directory(
    docs_dir: Path,
    store: VectorStore,
    embedder: Embedder,
    reset: bool = True,
    chunk_size: int = 600,
    overlap: int = 80,
) -> int:
    """Indexe tous les documents du dossier. Retourne le nombre de chunks indexés."""
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Dossier de documents introuvable : {docs_dir}")
    if reset:
        store.reset()
    pages = load_documents(docs_dir)
    chunks = build_chunks(pages, chunk_size, overlap)
    if chunks:
        store.add(chunks, embedder.embed([c.text for c in chunks]))
    logger.info(
        "ingestion_done",
        extra={"data": {"documents": len({p.source for p in pages}), "chunks": len(chunks)}},
    )
    return len(chunks)
