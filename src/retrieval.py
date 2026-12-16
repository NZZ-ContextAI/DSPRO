import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import EMBEDDING_MODEL, RERANKER_MODEL, CHROMA_PATH, CHROMA_COLLECTION
from embed import BM25_CACHE_DIR, get_chroma_collection
from normalize import load_map, tokenize


@dataclass
class BM25Index:
    bm25:   BM25Okapi
    docs:   list[str]
    metas:  list[dict]
    corpus: str = "modern"
    spelling: dict = None   # alte -> heutige Schreibweise, gilt für Dokumente und Anfrage


def _read_collection(collection: chromadb.Collection, batch_size: int) -> tuple:
    """Batching nötig wegen SQLite-Limit bei grossen Collections."""
    docs, metas = [], []
    for offset in range(0, collection.count(), batch_size):
        result = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        docs.extend(result["documents"])
        metas.extend(result["metadatas"])
    return docs, metas


def load_documents(collection: chromadb.Collection, batch_size: int = 5000, cache_dir: str = BM25_CACHE_DIR) -> tuple:
    """Alle Texte und Metadaten einer Collection, ab dem zweiten Mal aus einer Datei.

    Das Auslesen aus ChromaDB dauert bei 118'000 Chunks viele Minuten. Der Zwischenspeicher gilt für genau
    diese Collection und Chunk-Zahl; jeder Import löscht ihn (embed.clear_bm25_cache).
    """
    path = Path(cache_dir) / f"{collection.id}-{collection.count()}.pkl"
    if path.exists():
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError):
            print(f"Zwischenspeicher {path} defekt, wird neu gebaut")
    result = _read_collection(collection, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return result


def build_bm25_index(collection: chromadb.Collection, batch_size: int = 5000, corpus: str = "modern") -> BM25Index:
    print(f"BM25-Index wird aufgebaut ({collection.count():,} Chunks)...", flush=True)
    docs, metas = load_documents(collection, batch_size)

    # Historischer Bestand: alte Schreibweisen angleichen (seyn → sein), nur im Index, nie im Text
    spelling = load_map() if corpus == "historical" else None
    tokenized = [tokenize(doc, spelling) for doc in docs]
    print(f"BM25-Index fertig — {len(docs):,} Chunks indiziert.")
    return BM25Index(bm25=BM25Okapi(tokenized), docs=docs, metas=metas, corpus=corpus, spelling=spelling)


def search_bm25(query: str, index: BM25Index, top_k: int) -> list[dict]:
    scores      = index.bm25.get_scores(tokenize(query, index.spelling))
    top_indices = scores.argsort()[::-1][:top_k]
    return [
        {
            "chunk_text":     index.docs[i],
            "article_id":     index.metas[i]["article_id"],
            "chunk_index":    index.metas[i].get("chunk_index", 0),
            "title":          index.metas[i].get("title", ""),
            "category":       index.metas[i].get("category", ""),
            "author":         index.metas[i].get("author", ""),
            "published_date": index.metas[i].get("published_date", ""),
            "corpus":         index.metas[i].get("corpus", index.corpus),
            "bm25_score":     float(scores[i]),
        }
        for i in top_indices
    ]


def reciprocal_rank_fusion(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    scores:    dict[str, float] = {}
    chunk_map: dict[str, dict]  = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            cid = f"{chunk['article_id']}_{chunk['chunk_index']}"
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            # Erste Liste gewinnt (Dense), damit similarity_score erhalten bleibt
            if cid not in chunk_map:
                chunk_map[cid] = chunk

    return [
        {**chunk_map[cid], "rrf_score": scores[cid]}
        for cid in sorted(scores, key=lambda x: scores[x], reverse=True)
    ]


def load_models(use_reranking: bool = False) -> tuple:
    model    = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
    reranker = CrossEncoder(RERANKER_MODEL) if use_reranking else None
    return model, reranker


_QUERY_INSTRUCTION = (
    "Instruct: Gegeben eine Suchanfrage auf Deutsch, finde relevante Nachrichtenartikel "
    "aus dem NZZ-Archiv, die die Frage beantworten.\nQuery: "
)


def embed_query(model: SentenceTransformer, query: str) -> list[float]:
    return model.encode(
        _QUERY_INSTRUCTION + query,
        normalize_embeddings=True,
    ).tolist()


def search(
    collection: chromadb.Collection,
    query_embedding: list[float],
    top_k: int = 20,
    corpus: str = "modern",
) -> list[dict]:
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "chunk_text":       doc,
            "article_id":       meta["article_id"],
            "chunk_index":      meta["chunk_index"],
            "title":            meta["title"],
            "category":         meta.get("category", ""),
            "author":           meta.get("author", ""),
            "published_date":   meta.get("published_date", ""),
            "corpus":           meta.get("corpus", corpus),
            "similarity_score": 1 - dist,
        }
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def rerank(
    query: str,
    chunks: list[dict],
    reranker: CrossEncoder,
    top_k: int = 5,
) -> list[dict]:
    pairs  = [(query, chunk["chunk_text"]) for chunk in chunks]
    scores = reranker.predict(pairs)
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)
    return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def add_missing_similarity(chunks: list[dict], query_embedding: list[float], collection) -> None:
    """Treffer, die nur BM25 gefunden hat, bekommen ihre Ähnlichkeit zur Frage nachgerechnet.

    Ohne sie hielt die App solche Quellen für irrelevant und blendete sie aus.
    """
    missing = {(f"hist-{c['article_id']}-{c['chunk_index']}" if c.get("corpus") == "historical"
                else f"{c['article_id']}-{c['chunk_index']}"): c
               for c in chunks if "similarity_score" not in c}
    if not missing:
        return
    found = collection.get(ids=list(missing), include=["embeddings"])
    for chunk_id, embedding in zip(found["ids"], found["embeddings"]):
        # Vektoren sind normalisiert: Skalarprodukt = Kosinus-Ähnlichkeit
        missing[chunk_id]["similarity_score"] = float(sum(a * b for a, b in zip(embedding, query_embedding)))


def _rank_corpus(query, query_embedding, collection, bm25_index, top_k, rrf_k, corpus) -> list[dict]:
    dense_chunks = search(collection, query_embedding, top_k=top_k, corpus=corpus)
    if bm25_index is None:
        return dense_chunks
    bm25_chunks = search_bm25(query, bm25_index, top_k=top_k)
    return reciprocal_rank_fusion([dense_chunks, bm25_chunks], k=rrf_k)


def retrieve(
    query:           str,
    model:           SentenceTransformer,
    collection:      chromadb.Collection,
    reranker:        CrossEncoder = None,
    top_k_retrieval: int = 20,
    top_k_rerank:    int = 5,
    bm25_index:      BM25Index = None,
    rrf_k:           int = 60,
    corpus:          str = "modern",
) -> list[dict]:
    return retrieve_corpora(query, model, {corpus: (collection, bm25_index)}, reranker,
                            top_k_retrieval, top_k_rerank, rrf_k)


def retrieve_corpora(
    query:           str,
    model:           SentenceTransformer,
    corpora:         dict,
    reranker:        CrossEncoder = None,
    top_k_retrieval: int = 20,
    top_k_rerank:    int = 5,
    rrf_k:           int = 60,
) -> list[dict]:
    """Suche über ein oder mehrere Korpora: ``{corpus: (collection, bm25_index | None)}``.

    Jedes Korpus wird für sich durchsucht (Dense, mit BM25 per RRF fusioniert). Bei mehreren
    Korpora werden die Ranglisten nochmals per RRF zusammengeführt: das verschränkt die Ränge,
    sodass jede Periode vertreten ist, statt dass der grössere moderne Bestand alles verdrängt.
    """
    query_embedding = embed_query(model, query)
    ranked = [
        _rank_corpus(query, query_embedding, collection, bm25_index, top_k_retrieval, rrf_k, corpus)
        for corpus, (collection, bm25_index) in corpora.items()
    ]
    chunks = ranked[0] if len(ranked) == 1 else reciprocal_rank_fusion(ranked, k=rrf_k)

    if reranker is not None:
        chunks = rerank(query, chunks, reranker, top_k=top_k_rerank)
    chunks = chunks[:top_k_rerank]
    for corpus, (collection, _) in corpora.items():
        add_missing_similarity([c for c in chunks if c.get("corpus", corpus) == corpus], query_embedding, collection)
    return chunks


if __name__ == "__main__":
    from config import USE_RERANKING

    collection      = get_chroma_collection(CHROMA_PATH, CHROMA_COLLECTION)
    model, reranker = load_models(use_reranking=USE_RERANKING)

    query   = "Welche Forderungen stellt die Gewerkschaft zu All-in-Verträgen?"
    results = retrieve(query, model, collection, reranker)

    for r in results:
        meta = f"[{r['category']}]"
        if r.get("author"):
            meta += f" {r['author']}"
        if r.get("published_date"):
            meta += f" ({r['published_date']})"
        print(f"{meta}  {r['title'][:60]}  score: {r['similarity_score']:.3f}")
