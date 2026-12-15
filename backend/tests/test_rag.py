from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.agents.evaluation_agent import normalize_text
from app.agents.rag_agent import NO_REFERENCE_ACTION, RagAgent, best_quote, build_query
from app.graph.state import Anomaly, Reference
from app.rag.embeddings import HashingEmbedder, build_embedder, normalize_tokens
from app.rag.ingest import build_chunks, chunk_text, count_tokens, ingest_directory, load_documents
from app.rag.retriever import Retriever
from app.rag.store import ChromaStore, Chunk, MemoryStore, build_store
from app.vision.vlm_client import LLMError, MockVLMClient
from tests.conftest import DOCS, make_detection, make_state


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    embedder = HashingEmbedder()
    store = MemoryStore()
    ingest_directory(DOCS, store, embedder)
    return Retriever(store, embedder, top_k=4, score_threshold=0.25)


def anomaly(det_id: str, label: str, severity: str) -> Anomaly:
    det = make_detection(det_id, label, (0, 0, 100, 100))
    return Anomaly(**det.model_dump(), severity=severity, severity_reason="test")


# --- ingestion -------------------------------------------------------------------


def test_at_least_five_documents() -> None:
    sources = {page.source for page in load_documents(DOCS)}
    assert len(sources) >= 5


def test_chunking_sizes_and_overlap() -> None:
    paragraphs = [" ".join(f"mot{p}_{i}" for i in range(120)) for p in range(15)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_size=600, overlap=80, max_size=800)
    assert len(chunks) > 1
    assert all(count_tokens(c) <= 800 for c in chunks)
    assert all(count_tokens(c) >= 500 for c in chunks[:-1])
    # chevauchement : le début d'un chunk reprend la fin du précédent
    assert chunks[1].split()[0] in chunks[0]


def test_chunking_long_paragraph_and_short_text() -> None:
    long_paragraph = " ".join(f"m{i}" for i in range(2000))
    chunks = chunk_text(long_paragraph)
    assert all(count_tokens(c) <= 800 for c in chunks)
    assert chunk_text("court texte") == ["court texte"]


def test_build_chunks_metadata() -> None:
    chunks = build_chunks(load_documents(DOCS))
    assert all(c.source.endswith(".md") and c.page is None for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_ingest_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_directory(tmp_path / "absent", MemoryStore(), HashingEmbedder())


def test_ingest_pdf_and_txt(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("Fissure : pontage recommandé.", encoding="utf-8")
    (tmp_path / "ignore.docx").write_bytes(b"x")
    pages = load_documents(tmp_path)
    assert [p.source for p in pages] == ["notes.txt"]


# --- embeddings & stores -----------------------------------------------------------


def test_normalize_tokens() -> None:
    assert normalize_tokens("Les nids-de-poule élevés") == ["nid", "poule", "eleve"]


def test_hashing_embedder_is_normalized_and_deterministic() -> None:
    embedder = HashingEmbedder(256)
    vectors = embedder.embed(["fissure longitudinale", "fissure longitudinale", ""])
    assert np.allclose(vectors[0], vectors[1])
    assert abs(np.linalg.norm(vectors[0]) - 1.0) < 1e-5
    assert np.linalg.norm(vectors[2]) == 0.0
    assert embedder.embed([]).shape == (0, 256)


def test_build_embedder_hash(test_settings) -> None:  # type: ignore[no-untyped-def]
    assert build_embedder(test_settings).id.startswith("hash")


def test_chroma_store_roundtrip(tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    store = ChromaStore(tmp_path / "chroma", "test_collection")
    assert store.query(embedder.embed(["x"])[0], 3) == []
    chunks = [
        Chunk("c1", "nid-de-poule réparation", "a.md", None),
        Chunk("c2", "orniérage rabotage", "b.pdf", 3),
    ]
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    assert store.count() == 2
    hits = store.query(embedder.embed(["orniérage"])[0], 2)
    assert hits[0][0].source == "b.pdf" and hits[0][0].page == 3
    assert hits[0][1] > hits[1][1]
    store.reset()
    assert store.count() == 0


def test_build_store_memory(test_settings) -> None:  # type: ignore[no-untyped-def]
    assert isinstance(build_store(test_settings, "hash"), MemoryStore)


# --- retriever ---------------------------------------------------------------------


def test_query_longitudinal_crack_high(retriever: Retriever) -> None:
    refs = retriever.retrieve("fissure longitudinale gravité élevée")
    assert refs, "des extraits pertinents doivent être trouvés"
    assert refs[0].source == "fiche_fissures_longitudinales_transversales.md"
    assert "Gravité élevée" in refs[0].excerpt
    assert refs == sorted(refs, key=lambda r: -r.score)


def test_query_without_result(retriever: Retriever) -> None:
    assert retriever.retrieve("pont suspendu câble acier corrosion") == []
    assert retriever.retrieve("   ") == []


@pytest.mark.parametrize(
    ("label", "expected_source"),
    [
        ("pothole", "fiche_nids_de_poule.md"),
        ("alligator_crack", "fiche_faiencage.md"),
        ("transverse_crack", "fiche_fissures_longitudinales_transversales.md"),
        ("rutting", "fiche_ornierage.md"),
        ("depression", "fiche_affaissement.md"),
    ],
)
def test_each_pathology_finds_its_sheet(
    retriever: Retriever, label: str, expected_source: str
) -> None:
    refs = retriever.retrieve(build_query(anomaly("A1", label, "high")))
    assert refs[0].source == expected_source


# --- agent -------------------------------------------------------------------------


def test_rag_agent_grounded_recommendations(retriever: Retriever, tmp_path: Path) -> None:
    state = make_state(tmp_path)
    state["anomalies"] = [
        anomaly("A1", "longitudinal_crack", "low"),
        anomaly("A2", "pothole", "critical"),
    ]
    update = RagAgent(retriever, MockVLMClient())(state)
    recos = update["recommendations"]
    assert [r["anomaly_id"] for r in recos] == ["A2", "A1"]  # tri par priorité
    pothole = recos[0]
    assert pothole["priority"] == 1
    assert pothole["delay"] == "48 heures"
    assert pothole["sources"] == ["fiche_nids_de_poule.md"]
    assert normalize_text(pothole["quote"]) in normalize_text(update["references"]["A2"][0].excerpt)
    assert recos[1]["delay"] == "12 mois"


def test_rag_agent_no_reference(tmp_path: Path) -> None:
    empty = Retriever(MemoryStore(), HashingEmbedder())
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "pothole", "high")]
    llm = MockVLMClient()
    update = RagAgent(empty, llm)(state)
    reco = update["recommendations"][0]
    assert reco["action"] == NO_REFERENCE_ACTION
    assert reco["grounded"] is False and reco["sources"] == []
    assert update["references"]["A1"] == []
    assert llm.calls == []  # le LLM n'est pas sollicité sans extrait


class ScriptedLLM(MockVLMClient):
    def __init__(self, answer: dict[str, Any] | Exception) -> None:
        super().__init__()
        self.answer = answer

    def generate_json(self, task: str, system: str, prompt: str, payload: dict[str, Any]):  # type: ignore[override]
        self.prompts = getattr(self, "prompts", []) + [prompt]
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_rag_agent_filters_invalid_source_indices(retriever: Retriever, tmp_path: Path) -> None:
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "pothole", "high")]
    llm = ScriptedLLM({"action": "Réparer", "sources": [99, "x"], "quote": "inventé"})
    reco = RagAgent(retriever, llm)(state)["recommendations"][0]
    assert reco["sources"] == []


def test_rag_agent_quote_is_the_full_sentence_for_the_severity(
    retriever: Retriever, tmp_path: Path
) -> None:
    # Cas réel Qwen : seule la fin de la phrase (« Délai : 2 semaines. ») était citée
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "alligator_crack", "critical")]
    llm = ScriptedLLM({"action": "Purger", "sources": [1], "quote": "Délai : 2 semaines."})
    update = RagAgent(retriever, llm)(state)
    quote = update["recommendations"][0]["quote"]
    assert quote.startswith("Gravité critique : purger la structure")
    assert quote.endswith("Délai : 2 semaines.")
    excerpts = [normalize_text(r.excerpt) for r in update["references"]["A1"]]
    assert any(normalize_text(quote) in e for e in excerpts)  # vérifiable par l'évaluation


def test_best_quote_expands_fragment_or_keeps_unknown_quote() -> None:
    ref = Reference(
        source="fiche.md",
        page=None,
        excerpt="Intro.\n- **Entretien** : colmater les fissures. Délai : 6 mois.",
        score=0.9,
    )
    target = anomaly("A1", "longitudinal_crack", "low")  # aucune ligne « Gravité faible »
    assert best_quote(target, [ref], "Délai : 6 mois.") == (
        "Entretien : colmater les fissures. Délai : 6 mois."
    )
    assert best_quote(target, [ref], "inventé") == "inventé"  # l'évaluation le signalera
    assert best_quote(target, [ref], None) is None


def test_rag_agent_llm_null_action_means_no_reference(retriever: Retriever, tmp_path: Path) -> None:
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "pothole", "high")]
    reco = RagAgent(retriever, ScriptedLLM({"action": None}))(state)["recommendations"][0]
    assert reco["grounded"] is False


def test_rag_agent_llm_error(retriever: Retriever, tmp_path: Path) -> None:
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "pothole", "high")]
    update = RagAgent(retriever, ScriptedLLM(LLMError("boom")))(state)
    assert update["recommendations"][0]["sources"] == ["fiche_nids_de_poule.md"]
    assert update["errors"]


def test_rag_agent_feedback_in_prompt(retriever: Retriever, tmp_path: Path) -> None:
    state = make_state(tmp_path)
    state["anomalies"] = [anomaly("A1", "pothole", "high")]
    state["evaluation"] = {
        "valid": False,
        "target": "rag",
        "issues": [
            {
                "check": "citations",
                "message": "source absente",
                "target": "rag",
                "anomaly_id": "A1",
                "blocking": True,
            }
        ],
    }
    llm = ScriptedLLM({"action": "Réparer", "sources": [1]})
    RagAgent(retriever, llm)(state)
    assert "source absente" in llm.prompts[0]
