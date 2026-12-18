import json
import math
import os
import sys
import threading
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import chromadb

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from config import (
    CHROMA_PATH, CHROMA_PATH_HISTORICAL, CHROMA_COLLECTION, CHROMA_COLLECTION_HISTORICAL,
    USE_RERANKING, EVAL_TOP_K_RETRIEVAL, EVAL_TOP_K_FINAL,
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_NUM_CTX, LLM_KEEP_ALIVE,
    USE_FULL_ARTICLE, USE_RRF, RRF_K, SCANS_DIR,
)
from embed import get_chroma_collection
from retrieval import load_models, retrieve_corpora, build_bm25_index
from generate import build_messages, _is_relevant, expand_neighbours, fetch_full_article_chunks
from scan_highlight import highlight

import ollama as _ollama

_state:  dict      = {}
_topics: list[str] = []

_config_lock = threading.Lock()
_runtime_config: dict = {
    "use_full_article":  USE_FULL_ARTICLE,
    "use_reranking":     USE_RERANKING,
    "use_rrf":           USE_RRF,
    "top_k_retrieval":   EVAL_TOP_K_RETRIEVAL,
    "top_k_final":       EVAL_TOP_K_FINAL,
    "llm_temperature":   LLM_TEMPERATURE,
    "show_follow_ups":   False,
}


def _generate_topics() -> None:
    """Samplet die ChromaDB und lässt das LLM interessante Beispielfragen generieren."""
    global _topics
    try:
        col = _state.get("collection")
        if col is None:
            return

        sample   = col.get(limit=500, include=["metadatas"])
        metas    = sample["metadatas"]
        cats     = Counter(m.get("category", "") for m in metas if m.get("category"))
        top_cats = [c for c, _ in cats.most_common(8) if c]

        cat_titles: dict[str, str] = {}
        for m in metas:
            cat   = m.get("category", "")
            title = m.get("title", "")
            if cat in top_cats and cat not in cat_titles and len(title) > 15:
                cat_titles[cat] = title
            if len(cat_titles) >= 6:
                break

        if not cat_titles:
            return

        titles_str = "\n".join(f"- {t}" for t in cat_titles.values())
        resp = _ollama.chat(
            model=LLM_MODEL,
            keep_alive=LLM_KEEP_ALIVE,
            options={"temperature": 0.8, "num_predict": 220, "num_ctx": LLM_NUM_CTX},
            messages=[{"role": "user", "content": (
                f"Hier sind Titel von NZZ-Artikeln aus verschiedenen Ressorts:\n{titles_str}\n\n"
                "Formuliere 4 interessante, unterschiedliche Fragen die ein NZZ-Leser stellen könnte. "
                "Jede Frage soll einen anderen inhaltlichen Schwerpunkt haben. "
                "Schreibe nur die 4 Fragen, jede auf einer eigenen Zeile, ohne Nummerierung."
            )}],
        )
        lines     = [l.strip().lstrip("0123456789.-) •–") for l in resp.message.content.strip().splitlines() if l.strip()]
        questions = [l for l in lines if len(l) > 10][:4]
        if questions:
            _topics = questions
            print(f"[topics] {len(_topics)} Fragen generiert")

    except Exception as exc:
        print(f"[topics] Fehler: {exc}")


def _load_historical():
    """Historische Collection nur laden, wenn sie existiert und Chunks hat (nicht leer anlegen)."""
    client = chromadb.PersistentClient(path=CHROMA_PATH_HISTORICAL)
    if CHROMA_COLLECTION_HISTORICAL not in [c.name for c in client.list_collections()]:
        print(f"[corpus] {CHROMA_COLLECTION_HISTORICAL} fehlt — nur moderner Bestand verfügbar")
        return None
    col = client.get_collection(CHROMA_COLLECTION_HISTORICAL)
    if col.count() == 0:
        return None
    return col, build_bm25_index(col, corpus="historical")


def _corpora_available() -> list[str]:
    return list(_state.get("corpora", {}))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["collection"]          = get_chroma_collection(CHROMA_PATH, CHROMA_COLLECTION)
    _state["model"], _state["reranker"] = load_models(use_reranking=True)
    _state["bm25_index"] = build_bm25_index(_state["collection"])
    _state["corpora"] = {"modern": (_state["collection"], _state["bm25_index"])}
    historical = _load_historical()
    if historical:
        _state["corpora"]["historical"] = historical
    _ollama.chat(
        model=LLM_MODEL,
        keep_alive=LLM_KEEP_ALIVE,
        messages=[{"role": "user", "content": "ping"}],
        options={"num_predict": 1, "num_ctx": LLM_NUM_CTX},
    )
    threading.Thread(target=_generate_topics, daemon=True).start()
    yield
    _state.clear()


app = FastAPI(title="NZZ ContextAI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173"],
    allow_methods=["POST", "GET", "PATCH"],
    allow_headers=["Content-Type", "Accept"],
)


class QueryRequest(BaseModel):
    question: str
    corpus:   Literal["modern", "historical", "both"] = "modern"


class ConfigPatch(BaseModel):
    use_full_article:  Optional[bool]  = None
    use_reranking:     Optional[bool]  = None
    use_rrf:           Optional[bool]  = None
    top_k_retrieval:   Optional[int]   = None
    top_k_final:       Optional[int]   = None
    llm_temperature:   Optional[float] = None
    show_follow_ups:   Optional[bool]  = None


def _to_pct(chunk: dict) -> int:
    if "rerank_score" in chunk:
        # Sigmoid-Score: bei sehr hohen Logits auf 99 deckeln damit 100% nicht vorkommt
        return min(99, round(1 / (1 + math.exp(-chunk["rerank_score"])) * 100))
    return max(0, min(99, round(chunk.get("similarity_score", 0) * 100)))


def _format_date(iso: str) -> str:
    months = ["Januar", "Februar", "März", "April", "Mai", "Juni",
              "Juli", "August", "September", "Oktober", "November", "Dezember"]
    try:
        y, m, d = iso.split("-")
        return f"{int(d)}. {months[int(m) - 1]} {y}"
    except Exception:
        return iso


def _scan_url(chunk: dict) -> Optional[str]:
    """Link zum Scan; mit ``chunk`` rahmt der Server den Abschnitt der Quellenkarte ein."""
    if chunk.get("corpus") != "historical":
        return None
    url = f"/scans/{chunk['article_id']}"
    return url if chunk.get("chunk_index") is None else f"{url}?chunk={int(chunk['chunk_index'])}"


def _build_sources(chunks: list[dict], order: list[str] = None) -> list[dict]:
    """Eine Karte pro Artikel bzw. Seite, nummeriert wie im LLM-Kontext: [2] im Text muss Karte 2 sein.

    Deshalb wird nichts herausgefiltert; ``order`` ist die Reihenfolge der Artikel im Kontext.
    """
    seen: dict[str, dict] = {}
    for chunk in chunks:
        aid = chunk["article_id"]
        if aid not in seen or _to_pct(chunk) > _to_pct(seen[aid]):
            seen[aid] = chunk
    ordered = [seen[aid] for aid in dict.fromkeys(order or seen)]

    return [
        {
            "id":         i,
            "title":      chunk["title"],
            "date":       _format_date(chunk.get("published_date", "")),
            "snippet":    chunk["chunk_text"][:300].rstrip() + "…",
            "score":      _to_pct(chunk),
            "article_id": chunk["article_id"],
            "category":   chunk.get("category", ""),
            "author":     chunk.get("author", ""),
            "corpus":     chunk.get("corpus", "modern"),
            "scan_url":   _scan_url(chunk),
        }
        for i, chunk in enumerate(ordered, 1)
    ]


def _generate_follow_ups(question: str) -> list[str]:
    try:
        resp = _ollama.chat(
            model=LLM_MODEL,
            keep_alive=LLM_KEEP_ALIVE,
            options={"temperature": 0.7, "num_predict": 120, "num_ctx": LLM_NUM_CTX},
            messages=[{
                "role": "user",
                "content": (
                    f"Basierend auf der Frage «{question}» – nenne 3 kurze Folgefragen "
                    "(je max. 10 Wörter), die ein NZZ-Leser stellen könnte. "
                    "Antworte nur mit den 3 Fragen, jede auf einer neuen Zeile, ohne Nummerierung."
                ),
            }],
        )
        lines = [l.strip(" -–•") for l in resp.message.content.strip().splitlines() if l.strip()]
        return [l for l in lines if l][:3]
    except Exception:
        return []


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/health")
def health():
    return {"status": "ok", "model": LLM_MODEL}


@app.get("/scans/{file}")
def get_scan(file: str, chunk: Optional[int] = None):
    """Original-Scan (PDF) einer historischen Seite; der Pfad kommt aus den Chunk-Metadaten, nie aus der URL."""
    historical = _state.get("corpora", {}).get("historical")
    if not historical:
        raise HTTPException(status_code=404, detail="Historischer Bestand nicht geladen")
    metas = historical[0].get(ids=[f"hist-{file}-0"], include=["metadatas"])["metadatas"]
    if not metas:
        raise HTTPException(status_code=404, detail="Unbekannte Seite")
    root = Path(SCANS_DIR).resolve()
    path = (root / metas[0]["pdf"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(status_code=404, detail="Scan nicht vorhanden (SCANS_DIR prüfen)")
    marked = _highlighted(historical[0], file, chunk, path) if chunk is not None else None
    if marked:
        return Response(marked, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{file}.pdf"'})
    return FileResponse(path, media_type="application/pdf", filename=f"{file}.pdf",
                        content_disposition_type="inline")


def _highlighted(collection, file: str, chunk: int, path: Path) -> Optional[bytes]:
    """Scan mit Rahmen um den Abschnitt; None (dann der unveränderte Scan), wenn das nicht geht."""
    try:
        docs = collection.get(ids=[f"hist-{file}-{chunk}"], include=["documents"]).get("documents") or []
        return highlight(path, docs[0]) if docs and docs[0] else None
    except Exception as e:  # ein Rahmen ist nett, der Scan muss trotzdem kommen
        print(f"Rahmen für {file}/{chunk} fehlgeschlagen: {e}")
        return None


@app.get("/topics")
def get_topics():
    return {"de": _topics, "en": []}


@app.get("/config")
def get_config():
    with _config_lock:
        return {**_runtime_config, "reranker_available": _state.get("reranker") is not None,
                "corpora_available": _corpora_available()}


@app.patch("/config")
def patch_config(body: ConfigPatch):
    with _config_lock:
        for key, val in body.model_dump(exclude_none=True).items():
            _runtime_config[key] = val
    return {**_runtime_config, "reranker_available": _state.get("reranker") is not None,
            "corpora_available": _corpora_available()}


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Empty question")
    wanted = ["modern", "historical"] if req.corpus == "both" else [req.corpus]
    missing = [c for c in wanted if c not in _state["corpora"]]
    if missing:
        raise HTTPException(status_code=400, detail=f"Bestand nicht geladen: {', '.join(missing)}")

    with _config_lock:
        cfg = dict(_runtime_config)

    def event_stream():
        reranker   = _state["reranker"] if cfg["use_reranking"] else None
        corpora    = {c: (col, bm25 if cfg["use_rrf"] else None)
                      for c, (col, bm25) in _state["corpora"].items() if c in wanted}
        chunks = retrieve_corpora(
            question,
            _state["model"],
            corpora,
            reranker,
            top_k_retrieval=cfg["top_k_retrieval"],
            top_k_rerank=cfg["top_k_final"],
            rrf_k=RRF_K,
        )

        if not _is_relevant(chunks):
            yield _sse({"type": "token", "content": "Zu dieser Anfrage wurden keine ausreichend relevanten Artikel im NZZ-Archiv gefunden."})
            yield _sse({"type": "done", "sources": _build_sources(chunks), "followUps": []})
            return

        if cfg["use_full_article"]:
            full = []
            for c, (col, _) in corpora.items():
                article_ids = list(dict.fromkeys(ch["article_id"] for ch in chunks if ch.get("corpus", "modern") == c))
                full += fetch_full_article_chunks(article_ids, col, corpus=c)
            context = full
        elif "historical" in corpora:
            context = expand_neighbours(chunks, corpora["historical"][0])
        else:
            context = chunks

        for chunk in _ollama.chat(
            model=LLM_MODEL,
            options={"temperature": cfg["llm_temperature"], "num_predict": LLM_MAX_TOKENS, "num_ctx": LLM_NUM_CTX},
            keep_alive=LLM_KEEP_ALIVE,
            messages=build_messages(question, context),
            stream=True,
        ):
            token = chunk.message.content
            if token:
                yield _sse({"type": "token", "content": token})

        sources    = _build_sources(chunks, [c["article_id"] for c in context])
        follow_ups = _generate_follow_ups(question) if cfg["show_follow_ups"] else []
        yield _sse({"type": "done", "sources": sources, "followUps": follow_ups})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
