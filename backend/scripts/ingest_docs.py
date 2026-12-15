"""Indexe les documents de `data/docs/` dans la base vectorielle configurée.

Usage : python scripts/ingest_docs.py [--docs data/docs] [--chunk-size 600] [--overlap 80]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.rag.embeddings import build_embedder  # noqa: E402
from app.rag.ingest import ingest_directory  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from app.rag.store import build_store  # noqa: E402


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=settings.resolve(settings.docs_path))
    parser.add_argument("--chunk-size", type=int, default=600, help="tokens (500 à 800)")
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--query", default="fissure longitudinale gravité élevée")
    args = parser.parse_args()
    if not 500 <= args.chunk_size <= 800:
        parser.error("--chunk-size doit être compris entre 500 et 800 tokens")

    embedder = build_embedder(settings)
    store = build_store(settings, embedder.id)
    count = ingest_directory(args.docs, store, embedder, True, args.chunk_size, args.overlap)
    print(f"{count} chunks indexés ({settings.vectorstore}, embeddings {embedder.id})")

    retriever = Retriever(store, embedder, settings.rag_top_k, settings.rag_score_threshold)
    print(f"\nRequête de contrôle : « {args.query} »")
    for ref in retriever.retrieve(args.query):
        print(f"  {ref.score:.3f}  {ref.source}  p.{ref.page or '-'}")


if __name__ == "__main__":
    main()
