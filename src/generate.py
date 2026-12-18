import os
import ollama

from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_NUM_CTX, LLM_KEEP_ALIVE, MIN_RELEVANCE_SCORE, HISTORICAL_NEIGHBOURS

_PROMPTS_DIR        = os.path.join(os.path.dirname(__file__), "prompts")
_MIN_SIMILARITY_SCORE = 0.35  # Fallback wenn kein Reranker aktiv


# Wortlaut der Absage in system_prompt_historical.md
NO_ANSWER = "Die gefundenen Seiten enthalten dazu keine Angaben."


def _load_prompt(filename: str) -> str:
    with open(os.path.join(_PROMPTS_DIR, filename), encoding="utf-8") as f:
        return f.read().strip()


def _merge_chunks_by_article(chunks: list[dict]) -> list[dict]:
    seen_articles: dict[str, dict] = {}
    ordered_ids:   list[str]       = []

    for chunk in chunks:
        aid = chunk["article_id"]
        if aid not in seen_articles:
            seen_articles[aid] = {**chunk, "_parts": [(chunk["chunk_index"], chunk["chunk_text"])]}
            ordered_ids.append(aid)
        else:
            seen_articles[aid]["_parts"].append((chunk["chunk_index"], chunk["chunk_text"]))

    merged = []
    for aid in ordered_ids:
        entry = seen_articles[aid]
        parts = sorted(entry["_parts"], key=lambda x: x[0])
        entry["chunk_text"] = "\n\n[...]\n\n".join(text for _, text in parts)
        del entry["_parts"]
        merged.append(entry)
    return merged


def _build_context(chunks: list[dict]) -> str:
    merged = _merge_chunks_by_article(chunks)
    parts  = []
    for i, chunk in enumerate(merged, start=1):
        meta = f"[{i}] Artikel-ID: {chunk['article_id']}"
        if chunk.get("title"):
            meta += f" | Titel: {chunk['title']}"
        if chunk.get("published_date"):
            meta += f" | Datum: {chunk['published_date']}"
        if chunk.get("category"):
            meta += f" | Ressort: {chunk['category']}"
        if chunk.get("corpus") == "historical":
            meta += " | Bestand: historisch (Zürcher Zeitung 1780–1815, maschinell erkannter Frakturtext)"
        parts.append(f"{meta}\n{chunk['chunk_text']}")
    return "\n\n---\n\n".join(parts)


def fetch_full_article_chunks(article_ids: list[str], collection, corpus: str = "modern") -> list[dict]:
    if not article_ids:
        return []

    result  = collection.get(
        where={"article_id": {"$in": article_ids}},
        include=["documents", "metadatas"],
    )
    grouped: dict[str, list[dict]] = {aid: [] for aid in article_ids}

    for doc, meta in zip(result["documents"], result["metadatas"]):
        aid = meta["article_id"]
        if aid in grouped:
            grouped[aid].append({
                "chunk_text":     doc,
                "article_id":     aid,
                "chunk_index":    meta.get("chunk_index", 0),
                "title":          meta.get("title", ""),
                "category":       meta.get("category", ""),
                "published_date": meta.get("published_date", ""),
                "corpus":         meta.get("corpus", corpus),
            })

    chunks = []
    for aid in article_ids:
        chunks.extend(sorted(grouped[aid], key=lambda x: x["chunk_index"]))
    return chunks


def join_overlapping(left: str, right: str, max_words: int = 300) -> str:
    """Zwei aufeinanderfolgende Wortfenster zusammenfügen, ohne die Überlappung zu wiederholen."""
    a, b = left.split(), right.split()
    for n in range(min(len(a), len(b), max_words), 0, -1):
        if a[-n:] == b[:n]:
            return " ".join(a + b[n:])
    return " ".join(a + b)


def expand_neighbours(chunks: list[dict], collection, neighbours: int = HISTORICAL_NEIGHBOURS) -> list[dict]:
    """Historische Treffer um die Nachbar-Chunks derselben Seite erweitern; ein Eintrag pro Seite.

    Gesucht wird auf kleinen Chunks, gelesen im Zusammenhang. Reihenfolge und Scores bleiben die des
    besten Treffers der Seite. Moderne Chunks gehen unverändert durch.
    """
    wanted: dict[str, set] = {}
    for c in chunks:
        if c.get("corpus") == "historical":
            n = c["chunk_index"]
            wanted.setdefault(c["article_id"], set()).update(range(max(0, n - neighbours), n + neighbours + 1))
    if not wanted:
        return chunks
    ids   = [f"hist-{page}-{n}" for page, numbers in wanted.items() for n in sorted(numbers)]
    found = collection.get(ids=ids, include=["documents"])
    texts = dict(zip(found["ids"], found["documents"]))

    result, seen = [], set()
    for c in chunks:
        page = c["article_id"]
        if c.get("corpus") != "historical":
            result.append(c)
            continue
        if page in seen:
            continue
        seen.add(page)
        prefix, text, last = f"{c['title']}. ", "", None
        for n in sorted(wanted[page]):
            part = texts.get(f"hist-{page}-{n}")
            if part is None:
                continue
            part = part.removeprefix(prefix)
            if last is None:
                text = part
            else:
                text = join_overlapping(text, part) if n == last + 1 else f"{text} [...] {part}"
            last = n
        result.append({**c, "chunk_text": text or c["chunk_text"]})
    return result


def _is_relevant(chunks: list[dict]) -> bool:
    if not chunks:
        return False
    top = chunks[0]
    if "rerank_score" in top:
        return top["rerank_score"] >= MIN_RELEVANCE_SCORE
    if "rrf_score" in top:
        # similarity_score bleibt durch First-Seen-Wins in RRF erhalten (Dense zuerst)
        return top.get("similarity_score", 0.0) >= _MIN_SIMILARITY_SCORE
    return top.get("similarity_score", 0.0) >= _MIN_SIMILARITY_SCORE


def build_messages(query: str, chunks: list[dict], prompt: str = None) -> list[dict]:
    """Nachrichten fürs LLM. Sind historische Seiten dabei, gilt der knappe Frage-Antwort-Prompt.

    Der Überblick-Prompt verlangt immer alle Abschnitte; bei Zeitungsseiten, die die Frage nicht
    beantworten, füllt das LLM sie mit Erfundenem (Messung: scripts/eval_answers.py).
    """
    historical = any(c.get("corpus") == "historical" for c in chunks)
    prompt     = prompt or ("system_prompt_historical.md" if historical else "system_prompt.md")
    system     = _load_prompt(prompt)
    # Früher/Heute-Regel nur bei gemischten Quellen, sonst schreibt das Modell die Etiketten überall hin
    if prompt == "system_prompt_historical.md" and any(c.get("corpus") != "historical" for c in chunks):
        system += "\n\n" + _load_prompt("system_prompt_mixed.md")
    context    = _build_context(chunks)
    # Nach mehreren Seiten Kontext steht die Frage am Schluss nochmals, sonst verliert sie das Modell
    reminder   = f"\n\n---\n\nFrage: {query}" if prompt == "system_prompt_historical.md" else ""
    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": f"Frage: {query}\n\nQuellen:\n{context}{reminder}"},
    ]


def generate(query: str, context_chunks: list[dict], prompt: str = None) -> str:
    if not _is_relevant(context_chunks):
        return "Zu dieser Anfrage wurden keine ausreichend relevanten Artikel im NZZ-Archiv gefunden."

    response = ollama.chat(
        model=LLM_MODEL,
        options={"temperature": LLM_TEMPERATURE, "num_predict": LLM_MAX_TOKENS, "num_ctx": LLM_NUM_CTX},
        keep_alive=LLM_KEEP_ALIVE,
        messages=build_messages(query, context_chunks, prompt),
    )
    return response.message.content.strip()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    from config import (
        CHROMA_PATH, CHROMA_COLLECTION,
        EMBEDDING_MODEL, RERANKER_MODEL, USE_RERANKING,
        EVAL_TOP_K_RETRIEVAL, EVAL_TOP_K_FINAL,
    )
    from embed import get_chroma_collection
    from retrieval import load_models, retrieve

    query = input("Frage: ").strip() if len(sys.argv) < 2 else sys.argv[1]

    collection      = get_chroma_collection(CHROMA_PATH, CHROMA_COLLECTION)
    model, reranker = load_models(use_reranking=USE_RERANKING)
    chunks = retrieve(
        query, model, collection, reranker,
        top_k_retrieval=EVAL_TOP_K_RETRIEVAL,
        top_k_rerank=EVAL_TOP_K_FINAL,
    )

    print(f"\nTop-{len(chunks)} Quellen:")
    for i, c in enumerate(chunks, 1):
        score = c.get("rerank_score", c.get("similarity_score", 0))
        print(f"  [{i}] {c['title'][:60]}  (score: {score:.3f})")

    print("\nAntwort:")
    print(generate(query, chunks))
