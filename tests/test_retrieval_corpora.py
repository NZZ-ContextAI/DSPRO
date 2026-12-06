import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval import retrieve, retrieve_corpora  # noqa: E402


class FakeModel:
    def encode(self, text, normalize_embeddings=True):
        return np.zeros(4)


class FakeCollection:
    """Gibt ``n`` Treffer mit fallender Ähnlichkeit zurück; Metadaten wie in ChromaDB."""

    def __init__(self, prefix, n, corpus_meta=None, base=0.9):
        self.rows = [(f"{prefix} text {i}", {"article_id": f"{prefix}{i}", "chunk_index": 0, "title": f"{prefix} {i}",
                      **({"corpus": corpus_meta} if corpus_meta else {})}, 1 - (base - i * 0.01)) for i in range(n)]

    def query(self, query_embeddings, n_results, include):
        rows = self.rows[:n_results]
        return {"documents": [[r[0] for r in rows]], "metadatas": [[r[1] for r in rows]],
                "distances": [[r[2] for r in rows]]}


def test_single_corpus_keeps_old_behaviour_and_labels_corpus():
    # alte modern-Chunks haben kein "corpus"-Feld: es kommt aus der Collection
    chunks = retrieve("frage", FakeModel(), FakeCollection("m", 10), top_k_retrieval=10, top_k_rerank=3)
    assert [c["article_id"] for c in chunks] == ["m0", "m1", "m2"]
    assert {c["corpus"] for c in chunks} == {"modern"}


def test_both_corpora_are_interleaved_even_if_one_scores_higher():
    corpora = {"modern": (FakeCollection("m", 10, base=0.9), None),
               "historical": (FakeCollection("h", 10, "historical", base=0.5), None)}
    chunks = retrieve_corpora("frage", FakeModel(), corpora, top_k_retrieval=10, top_k_rerank=4)
    assert [c["article_id"] for c in chunks] == ["m0", "h0", "m1", "h1"]
    assert [c["corpus"] for c in chunks] == ["modern", "historical", "modern", "historical"]
    assert chunks[0]["similarity_score"] > 0.8  # Relevanzprüfung bleibt möglich


def test_only_historical():
    corpora = {"historical": (FakeCollection("h", 5, "historical"), None)}
    chunks = retrieve_corpora("frage", FakeModel(), corpora, top_k_retrieval=5, top_k_rerank=5)
    assert {c["corpus"] for c in chunks} == {"historical"}
