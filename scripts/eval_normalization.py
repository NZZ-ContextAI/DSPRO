"""Retrieval on the historical pages with and without spelling normalization (#33, #38).

Same pages, questions and embedding model; only the text preparation for the search changes:

* BM25: ``split`` (whitespace only, as in production until now), ``words`` (punctuation removed, ß→ss),
  ``spelling`` (``words`` plus the old → modern table of ``src/normalize.py``), on documents and queries.
* dense: page text as is, or with modern spelling (``dense_norm``).

Settings as in production (top 10 per method, RRF, 5 sources); the questions are in modern German.
Embeddings are cached under ``--work`` in the same format as ``eval_chunk_size.py``; ChromaDB is not touched.

    python scripts/eval_normalization.py --questions data/eval/answers/questions_synthetic.jsonl --mlflow
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from config import EMBEDDING_MODEL, HISTORICAL_OCR_DIR, MLFLOW_TRACKING_URI, RRF_K, SPELLING_MAP  # noqa: E402
from eval_chunk_size import dense_search, embed_cached, log, page_scores, page_year, parse_size  # noqa: E402
from ingest_historical import chunk_page, load_pages  # noqa: E402
from normalize import load_map, normalize_text, tokenize  # noqa: E402


def bootstrap_diff(a, b, rounds: int = 5000, seed: int = 0) -> tuple:
    """Mean paired difference b - a with its 95 % bootstrap interval over the queries."""
    d = np.asarray(b, float) - np.asarray(a, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (rounds, len(d)))].mean(axis=1)
    return d.mean(), *np.percentile(means, [2.5, 97.5])


def main(argv=None) -> None:
    import pandas as pd
    from rank_bm25 import BM25Okapi

    from retrieval import _QUERY_INSTRUCTION, load_models, reciprocal_rank_fusion

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--sizes", nargs="+", default=["1000/250", "100/25"])
    ap.add_argument("--ocr-dir", type=Path, default=Path(HISTORICAL_OCR_DIR))
    ap.add_argument("--spelling", default=SPELLING_MAP)
    ap.add_argument("--work", type=Path, default=Path("data/eval/chunk_size/embeddings"))
    ap.add_argument("--out", type=Path, default=Path("data/eval/normalization"))
    ap.add_argument("--top-k", type=int, default=10, help="chunks per method")
    ap.add_argument("--final", type=int, default=5, help="chunks after fusion")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    spelling = load_map(str(args.spelling))
    if not spelling:
        raise SystemExit(f"{args.spelling} missing: run python src/normalize.py first")
    questions = [json.loads(x) for x in args.questions.read_text(encoding="utf-8").splitlines() if x.strip()]
    pages = load_pages(args.ocr_dir)
    log(f"{len(pages)} pages, {len(questions)} questions, {len(spelling)} spellings")
    model, _ = load_models()
    q_emb = model.encode([_QUERY_INSTRUCTION + q["query"] for q in questions], batch_size=64, normalize_embeddings=True)

    prepare = {"split": lambda t: t.lower().split(), "words": tokenize, "spelling": lambda t: tokenize(t, spelling)}
    rows = []
    for spec in args.sizes:
        size, overlap = parse_size(spec)
        chunks = [c for p in pages for c in chunk_page(p, "eval", size=size, overlap=overlap)]
        ids = [{"article_id": c["article_id"], "chunk_index": c["chunk_index"]} for c in chunks]
        name = spec.replace("/", "_")
        ranked = {}
        for method, folder, texts in (
                ("dense", name, [c["chunk_text"] for c in chunks]),
                ("dense_norm", name + "_norm", [normalize_text(c["chunk_text"], spelling) for c in chunks])):
            hits = dense_search(q_emb, embed_cached(model, texts, args.work / folder), args.top_k)
            ranked[method] = [[ids[j] for j in row] for row in hits]
        for method, prep in prepare.items():
            bm25 = BM25Okapi([prep(c["chunk_text"]) for c in chunks])
            ranked[f"bm25_{method}"] = [
                [ids[j] for j in np.argsort(-bm25.get_scores(prep(q["query"])), kind="stable")[:args.top_k]]
                for q in questions]
            log(f"{spec}: bm25_{method} done")
        for dense, sparse in (("dense", "split"), ("dense", "words"), ("dense", "spelling"), ("dense_norm", "spelling")):
            ranked[f"hybrid_{dense}+{sparse}"] = [
                reciprocal_rank_fusion([d, s], k=RRF_K) for d, s in zip(ranked[dense], ranked[f"bm25_{sparse}"])]
        for method, lists in ranked.items():
            for q, r in zip(questions, lists):
                rows.append({"chunking": spec, "method": method, "query": q["query"],
                             "year": page_year(q["relevant_article_ids"][0]),
                             **page_scores([x["article_id"] for x in r[:args.final]], q["relevant_article_ids"])})

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "queries.csv", index=False)
    metrics = ["hit_at_1", "hit_at_5", "mrr"]
    table = df.groupby(["chunking", "method"], sort=False)[metrics].mean().round(3).reset_index()
    base = df[(df.chunking == args.sizes[0]) & (df.method == "hybrid_dense+split")]
    diffs = []
    for (spec, method), g in df.groupby(["chunking", "method"], sort=False):
        mean, lo, hi = bootstrap_diff(base.hit_at_5.values, g.hit_at_5.values)
        diffs.append(f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    table["hit_at_5 vs. today (95 %)"] = diffs
    (args.out / "summary.md").write_text(
        f"# Spelling normalization and retrieval\n\n{len(questions)} questions from `{args.questions.name}`, "
        f"{len(pages)} pages, top {args.top_k} per method, {args.final} sources. "
        f"Today = {args.sizes[0]} hybrid_dense+split.\n\n{table.to_markdown(index=False)}\n", encoding="utf-8")
    log("\n" + table.to_string(index=False))

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("rag-evaluation")
        with mlflow.start_run(run_name=f"normalization-{args.questions.stem}"):
            mlflow.set_tags({"story": "#33", "corpus": "historical", "stage": "normalization"})
            mlflow.log_params({"questions": args.questions.name, "n_questions": len(questions), "top_k": args.top_k,
                               "final": args.final, "spellings": len(spelling), "embedding_model": EMBEDDING_MODEL})
            for _, r in table.iterrows():
                mlflow.log_metrics({f"{r.chunking.replace('/', '-')}.{r.method.replace('+', '.')}.{m}": r[m]
                                    for m in metrics})
            mlflow.log_artifact(str(args.out / "summary.md"))
    log("DONE")


if __name__ == "__main__":
    main()
