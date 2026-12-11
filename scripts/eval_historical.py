"""Retrieval-only evaluation of a ground-truth set (default: the historical query set), logged to MLflow.

Uses the same models, RRF settings, top-k values and ``evaluate_retrieval`` as ``src/experiment.py``,
but without answer generation. Besides the overall Hit@1, Hit@k and MRR it reports the same metrics per
decade (decade taken from the first relevant ID if it is a scan file stem such as
``1780-10-21_01-00004``) and logs a per-query CSV as artifact.

Usage:
    .venv/bin/python scripts/eval_historical.py [--corpus historical|modern|both]
        [--ground-truth data/eval/ground_truth_historical.jsonl] [--run-name NAME] [--limit N]
"""

import argparse
import csv
import logging
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    CHROMA_PATH,
    CORPORA,
    EMBEDDING_MODEL,
    EVAL_TOP_K_FINAL,
    EVAL_TOP_K_RETRIEVAL,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RERANKER_MODEL,
    RRF_K,
    USE_RERANKING,
    USE_RRF,
)
from evaluate import evaluate_retrieval, load_ground_truth  # noqa: E402

log = logging.getLogger("eval_historical")

DEFAULT_GROUND_TRUTH = ROOT / "data" / "eval" / "ground_truth_historical.jsonl"
SCAN_ID_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{5}$")
CORPUS_CHOICES = ("historical", "modern", "both")


# ─── Pure helpers (unit-tested, no Chroma/models) ─────────────────────────────

def decade_of(relevant_ids: list[str]) -> int | None:
    """Decade of the first relevant ID if it is a scan file stem, else ``None``."""
    if not relevant_ids or not SCAN_ID_PATTERN.match(str(relevant_ids[0])):
        return None
    return int(relevant_ids[0][:4]) // 10 * 10


def first_relevant_rank(results: list[dict], relevant_ids: list[str]) -> int | None:
    """1-based rank of the first relevant article among the deduplicated hits (as for MRR), or ``None``."""
    relevant = set(relevant_ids)
    for rank, article_id in enumerate(dict.fromkeys(r["article_id"] for r in results), start=1):
        if article_id in relevant:
            return rank
    return None


def _mean_metrics(rows: list[dict], metric_keys: list[str]) -> dict:
    n = len(rows)
    return {**{k: sum(r[k] for r in rows) / n for k in metric_keys}, "n_queries": n}


def aggregate_metrics(rows: list[dict], metric_keys: list[str]) -> dict:
    """Mean metrics overall and per decade.

    Args:
        rows: one dict per query holding every key in ``metric_keys`` and ``decade`` (int or None).
            Queries with ``decade=None`` count overall but in no decade group.
        metric_keys: metric names to average, e.g. ``["hit_at_1", "hit_at_5", "mrr"]``.

    Returns:
        ``{"overall": {...metrics, "n_queries"}, "by_decade": {decade: {...metrics, "n_queries"}}}``,
        decades in ascending order.
    """
    if not rows:
        raise ValueError("no queries to aggregate")
    groups: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("decade") is not None:
            groups[row["decade"]].append(row)
    return {
        "overall": _mean_metrics(rows, metric_keys),
        "by_decade": {d: _mean_metrics(groups[d], metric_keys) for d in sorted(groups)},
    }


def flatten_metrics(agg: dict) -> dict:
    """MLflow metric names: overall as is, per decade with a ``_<decade>`` suffix (e.g. ``hit_at_1_1780``)."""
    flat = dict(agg["overall"])
    for decade, metrics in agg["by_decade"].items():
        flat.update({f"{k}_{decade}": v for k, v in metrics.items()})
    return flat


# ─── Retrieval run ────────────────────────────────────────────────────────────

def _open_collections(corpus: str) -> dict:
    """Open existing Chroma collections without creating empty ones; exit with a message if absent."""
    import chromadb

    if not Path(CHROMA_PATH).is_dir():
        sys.exit(f"Chroma-Verzeichnis {CHROMA_PATH} fehlt. Erst ingest (make ingest / make ingest-historical) "
                 f"ausführen oder CHROMA_PATH in .env setzen.")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    names = list(CORPORA) if corpus == "both" else [corpus]
    collections = {}
    for name in names:
        try:
            collection = client.get_collection(CORPORA[name])
        except Exception:  # chromadb raises different types across versions
            collection = None
        if collection is None or collection.count() == 0:
            sys.exit(f"Collection '{CORPORA[name]}' ({name}) fehlt oder ist leer in {CHROMA_PATH}.")
        collections[name] = collection
    return collections


def run(ground_truth_path: Path, corpus: str, run_name: str | None, limit: int | None) -> dict:
    """Evaluate retrieval for every query, log to MLflow and return the aggregated metrics."""
    if not ground_truth_path.is_file():
        sys.exit(f"Ground-Truth-Datei {ground_truth_path} fehlt (historisches Set: vom Team-Drive nach data/eval/).")
    ground_truth = load_ground_truth(str(ground_truth_path))[:limit]
    if not ground_truth:
        sys.exit(f"Keine Queries in {ground_truth_path}.")

    collections = _open_collections(corpus)

    import mlflow
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from retrieval import build_bm25_index, retrieve_corpora

    model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
    reranker = CrossEncoder(RERANKER_MODEL) if USE_RERANKING else None
    corpora = {name: (coll, build_bm25_index(coll, corpus=name) if USE_RRF else None)
               for name, coll in collections.items()}

    hit_k = f"hit_at_{EVAL_TOP_K_FINAL}"
    metric_keys = ["hit_at_1", hit_k, "mrr"]
    rows = []
    for i, sample in enumerate(ground_truth, start=1):
        relevant_ids = sample["relevant_article_ids"]
        results = retrieve_corpora(sample["query"], model, corpora, reranker,
                                   top_k_retrieval=EVAL_TOP_K_RETRIEVAL, top_k_rerank=EVAL_TOP_K_FINAL,
                                   rrf_k=RRF_K)
        metrics = evaluate_retrieval(results, relevant_ids, k=EVAL_TOP_K_FINAL)
        rows.append({
            "query": sample["query"],
            "relevant_article_ids": ";".join(relevant_ids),
            "decade": decade_of(relevant_ids),
            "first_relevant_rank": first_relevant_rank(results, relevant_ids),
            "top1_article_id": results[0]["article_id"] if results else "",
            **metrics,
        })
        log.info("%3d/%d  hit@1=%.0f  %s=%.0f  mrr=%.3f", i, len(ground_truth),
                 metrics["hit_at_1"], hit_k, metrics[hit_k], metrics["mrr"])

    agg = aggregate_metrics(rows, metric_keys)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "eval_type": "retrieval_only",
            "corpus": corpus,
            "ground_truth_file": ground_truth_path.name,
            "num_eval_queries": len(rows),
            "limit": limit if limit is not None else "none",
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL if USE_RERANKING else "none",
            "use_reranking": USE_RERANKING,
            "use_rrf": USE_RRF,
            "rrf_k": RRF_K if USE_RRF else "n/a",
            "top_k_retrieval": EVAL_TOP_K_RETRIEVAL,
            "top_k_final": EVAL_TOP_K_FINAL,
            **{f"chunks_in_db_{name}": coll.count() for name, coll in collections.items()},
        })
        mlflow.log_metrics(flatten_metrics(agg))
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / f"per_query_{corpus}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            mlflow.log_artifact(str(csv_path), artifact_path="eval")

    for group, metrics in [("gesamt", agg["overall"]), *agg["by_decade"].items()]:
        log.info("%-7s n=%3d  Hit@1 %.0f%%  Hit@%d %.0f%%  MRR %.3f", group, metrics["n_queries"],
                 100 * metrics["hit_at_1"], EVAL_TOP_K_FINAL, 100 * metrics[hit_k], metrics["mrr"])
    return agg


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    ap.add_argument("--corpus", choices=CORPUS_CHOICES, default="historical")
    ap.add_argument("--run-name", help="MLflow run name (default: MLflow generates one)")
    ap.add_argument("--limit", type=int, help="only evaluate the first N queries")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be >= 1")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.ground_truth, args.corpus, args.run_name, args.limit)


if __name__ == "__main__":
    main()
