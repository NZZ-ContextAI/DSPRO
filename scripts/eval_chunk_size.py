"""Chunk size for the historical pages: does dense retrieval improve with smaller chunks? (follow-up to #39)

In #39 dense retrieval found the right page in the top 5 for only 13 % of the known-item queries, with
(nearly) one chunk per newspaper page. Here the same pages (our OCR), embedding model and queries are
used with several chunk sizes; only the chunking changes.

* Embeddings are cached as .npy parts under ``--work`` (resumable). No ChromaDB is read or written;
  dense search is exact (cosine), so the approximate index of Chroma is not a factor.
* Results are ranked by page: the best chunk of a page counts. All variants fetch ``--top-k`` chunks.
* ``dense_plain`` = the query without the instruction prefix used in production.
* Query sets: known-item passages (as in #39) and, if the file exists, the questions of #37.

    python scripts/eval_chunk_size.py --sizes 1000/250 200/50 100/25 --mlflow
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from config import EMBEDDING_MODEL, HISTORICAL_OCR_DIR, MLFLOW_TRACKING_URI  # noqa: E402
from eval_ocr_quality import DEFAULT_SILVER, passages, scores, silver_pages  # noqa: E402
from ingest_historical import chunk_page, load_pages  # noqa: E402

PART = 4096


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def page_year(file: str) -> int:
    """Year of a scan: ``1784-05-05_02-00001`` or the older names ``nzz_18120121_0_0_4``."""
    return int(re.search(r"1[78]\d\d", file).group())


def parse_size(spec: str) -> tuple:
    size, overlap = (int(x) for x in spec.split("/"))
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be smaller than the size: {spec}")
    return size, overlap


def embed_cached(model, texts: list, folder: Path) -> np.ndarray:
    """Embeddings of ``texts`` in parts of PART; finished parts are reused after an interruption."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "meta.json"
    expected = {"n": len(texts), "model": EMBEDDING_MODEL}
    if meta.exists() and json.loads(meta.read_text()) != expected:
        raise SystemExit(f"{folder} belongs to another run, delete it first")
    meta.write_text(json.dumps(expected))
    parts = []
    for start in range(0, len(texts), PART):
        path = folder / f"{start:07d}.npy"
        if not path.exists():
            emb = model.encode(texts[start:start + PART], batch_size=32, normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float32)
            tmp = folder / "part.tmp.npy"
            np.save(tmp, emb)
            tmp.replace(path)
            log(f"{folder.name}: {min(start + PART, len(texts))}/{len(texts)} chunks embedded")
        parts.append(np.load(path))
    return np.concatenate(parts)


def dense_search(queries: np.ndarray, matrix: np.ndarray, top_k: int) -> np.ndarray:
    """Row indices of the ``top_k`` most similar chunks per query (exact, best first)."""
    out = []
    for start in range(0, len(queries), 128):
        sim = queries[start:start + 128] @ matrix.T
        k = min(top_k, sim.shape[1])
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        out.append(np.take_along_axis(idx, np.argsort(-np.take_along_axis(sim, idx, axis=1), axis=1), axis=1))
    return np.concatenate(out)


def page_scores(ranked: list, targets: list) -> dict:
    """Best score over the relevant pages of a query (the questions may list several)."""
    per = [scores(ranked, t) for t in targets]
    return {k: max(p[k] for p in per) for k in per[0]}


def load_queries(silver: Path, questions: Path) -> list:
    rows = [{"set": "known_item", "query": q, "targets": [p["file"]], "year": p["year"]}
            for p in silver_pages(silver) for q in passages(p["text"])]
    if questions.exists():
        for line in questions.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"set": "questions", "query": r["query"], "targets": r["relevant_article_ids"],
                             "year": page_year(r["relevant_article_ids"][0])})
    return rows


def main(argv=None) -> None:
    import pandas as pd
    from rank_bm25 import BM25Okapi

    from retrieval import _QUERY_INSTRUCTION, load_models, reciprocal_rank_fusion

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=["1000/250", "200/50", "100/25"], help="words/overlap")
    ap.add_argument("--ocr-dir", type=Path, default=Path(HISTORICAL_OCR_DIR))
    ap.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    ap.add_argument("--questions", type=Path, default=Path("data/eval/ground_truth_historical.jsonl"))
    ap.add_argument("--work", type=Path, default=Path("data/eval/chunk_size/embeddings"))
    ap.add_argument("--out", type=Path, default=Path("data/eval/chunk_size"))
    ap.add_argument("--top-k", type=int, default=50, help="chunks fetched per method")
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)
    sizes = {s: parse_size(s) for s in args.sizes}
    args.out.mkdir(parents=True, exist_ok=True)

    pages = load_pages(args.ocr_dir, limit=args.limit)
    queries = load_queries(args.silver, args.questions)
    if args.limit:
        files = {p["file"] for p in pages}
        queries = [q for q in queries if set(q["targets"]) & files]
    if not pages or not queries:
        raise SystemExit("no pages or no queries")
    counts = pd.Series([q["set"] for q in queries]).value_counts().to_dict()
    log(f"{len(pages)} pages, queries: {counts}")
    model, _ = load_models()
    texts = [q["query"] for q in queries]
    q_prod = model.encode([_QUERY_INSTRUCTION + t for t in texts], batch_size=64, normalize_embeddings=True)
    q_plain = model.encode(texts, batch_size=64, normalize_embeddings=True)

    rows = []
    for spec, (size, overlap) in sizes.items():
        chunks = [c for p in pages for c in chunk_page(p, "eval", size=size, overlap=overlap)]
        log(f"{spec}: {len(chunks)} chunks")
        name = spec.replace("/", "_") + (f"_limit{args.limit}" if args.limit else "")
        matrix = embed_cached(model, [c["chunk_text"] for c in chunks], args.work / name)
        ids = [{"article_id": c["article_id"], "chunk_index": c["chunk_index"]} for c in chunks]
        dense = dense_search(q_prod, matrix, args.top_k)
        plain = dense_search(q_plain, matrix, args.top_k)
        del matrix
        bm25 = BM25Okapi([c["chunk_text"].lower().split() for c in chunks])
        n_chunks = len(chunks)
        del chunks
        log(f"{spec}: dense done, BM25 over {n_chunks} chunks")
        for i, q in enumerate(queries):
            sparse = np.argsort(-bm25.get_scores(q["query"].lower().split()), kind="stable")[:args.top_k]
            d, s = [ids[j] for j in dense[i]], [ids[j] for j in sparse]
            ranked = {"dense": d, "dense_plain": [ids[j] for j in plain[i]], "bm25": s,
                      "hybrid": reciprocal_rank_fusion([d, s], k=60)}
            for method, r in ranked.items():
                rows.append({"chunking": spec, "chunks": n_chunks, "set": q["set"], "method": method,
                             "year": q["year"], "query": q["query"],
                             **page_scores([x["article_id"] for x in r], q["targets"])})
            if (i + 1) % 200 == 0:
                log(f"{spec}: {i + 1}/{len(queries)} queries")
        df = pd.DataFrame(rows)  # written after every size: an interruption keeps finished variants
        df.to_csv(args.out / "queries.csv", index=False)
        table = (df.groupby(["set", "method", "chunking", "chunks"], sort=False)[["hit_at_1", "hit_at_5", "mrr"]]
                 .mean().round(3).reset_index().sort_values(["set", "method", "chunks"]))
        (args.out / "summary.md").write_text(
            f"# Chunk size for the historical pages\n\n{len(pages)} pages, queries: {counts}, top {args.top_k} "
            f"chunks ranked by page, exact dense search, `{EMBEDDING_MODEL}`.\n\n"
            f"{table.to_markdown(index=False)}\n", encoding="utf-8")
        log(f"{spec}: scored\n{table[table.chunking == spec].to_string(index=False)}")

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("rag-evaluation")
        for spec in sizes:
            with mlflow.start_run(run_name=f"chunk-size-{spec.replace('/', '-')}"):
                mlflow.set_tags({"story": "#39", "corpus": "historical", "stage": "chunk_size"})
                mlflow.log_params({"chunk_size": sizes[spec][0], "chunk_overlap": sizes[spec][1],
                                   "top_k": args.top_k, "embedding_model": EMBEDDING_MODEL, "pages": len(pages)})
                for _, r in table[table.chunking == spec].iterrows():
                    mlflow.log_metrics({f"{r['set']}.{r.method}.{m}": r[m] for m in ("hit_at_1", "hit_at_5", "mrr")})
                mlflow.log_artifact(str(args.out / "summary.md"))
    log("DONE")


if __name__ == "__main__":
    main()
