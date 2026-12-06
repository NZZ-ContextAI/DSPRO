from dataclasses import dataclass

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import EMBEDDING_MODEL, RERANKER_MODEL, CHROMA_PATH, CHROMA_COLLECTION
from embed import get_chroma_collection


@dataclass
class BM25Index:
    bm25:   BM25Okapi
    docs:   list[str]
    metas:  list[dict]
    corpus: str = "modern"


def build_bm25_index(collection: chromadb.Collection, batch_size: int = 5000, corpus: str = "modern") -> BM25Index:
    """Batching nötig wegen SQLite-Limit bei grossen Collections."""
    total = collection.count()
    print(f"BM25-Index wird aufgebaut ({total:,} Chunks)...", flush=True)

    docs, metas = [], []
    for offset in range(0, total, batch_size):
        result = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        docs.extend(result["documents"])
        metas.extend(result["metadatas"])

    tokenized = [doc.lower().split() for doc in docs]
    print(f"BM25-Index fertig — {len(docs):,} Chunks indiziert.")
    return BM25Index(bm25=BM25Okapi(tokenized), docs=docs, metas=metas, corpus=corpus)


def search_bm25(query: str, index: BM25Index, top_k: int) -> list[dict]:
    scores      = index.bm25.get_scores(query.lower().split())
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
        return rerank(query, chunks, reranker, top_k=top_k_rerank)

    return chunks[:top_k_rerank]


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
