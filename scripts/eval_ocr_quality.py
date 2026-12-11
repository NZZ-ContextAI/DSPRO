"""#39: Effect of OCR quality on retrieval.

The same 16,720 pages are indexed twice, with identical chunking and embedding model:
``chunks_historical`` (our OCR, Tesseract german_print) and ``chunks_historical_nzzocr`` (the OCR
the NZZ ships next to every PDF). Any difference in retrieval therefore comes from the OCR.

1. OCR quality per page against the silver reference (360 pages, Qwen3-VL + post-correction,
   CER 0.012 on gold). The NZZ OCR has its own reading order, so the measure is order-free:
   word recall / precision / F1 over the bag of words (after the same cleaning as the index).
2. Known-item retrieval: from every silver page, 3 passages of 30 words (clean silver text) are
   the queries; the target is that page. Dense, BM25 and hybrid (RRF) on both indexes,
   Hit@1 / Hit@5 / MRR, per decade and per OCR-quality bin.

This measures how well clean text finds a noisy page; questions in modern wording (#37) follow
in #38. Output: ``--out`` (pages.csv, queries.csv, summary.md, figures) and MLflow.

    CHROMA_PATH=data/chroma python scripts/eval_ocr_quality.py --mlflow
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (CHROMA_COLLECTION_HISTORICAL, CHROMA_COLLECTION_HISTORICAL_NZZ, CHROMA_PATH,  # noqa: E402
                    EMBEDDING_MODEL, MLFLOW_TRACKING_URI, SCANS_DIR)
from ingest_historical import clean_ocr_text  # noqa: E402

SOURCES = {"tesseract": CHROMA_COLLECTION_HISTORICAL, "nzz": CHROMA_COLLECTION_HISTORICAL_NZZ}
LABELS = {"tesseract": "Tesseract (ours)", "nzz": "NZZ OCR"}
COLORS = {"tesseract": "#2a78d6", "nzz": "#eb6834"}  # validated pair from the OCR benchmark charts
METHODS = ["dense", "bm25", "hybrid"]
DEFAULT_SILVER = Path("data/gt_experiment/silver/transcripts/local_Qwen_Qwen3-VL-8B-Instruct_post")
_WORD = re.compile(r"\w+")


# ─── OCR quality ──────────────────────────────────────────────────────────────

def bag(text: str) -> collections.Counter:
    return collections.Counter(w.lower() for w in _WORD.findall(clean_ocr_text(text)))


def word_overlap(reference: str, hypothesis: str) -> dict:
    """Order-free word recall (reference words found), precision (OCR words that are right) and F1."""
    ref, hyp = bag(reference), bag(hypothesis)
    common = sum((ref & hyp).values())
    recall = common / max(sum(ref.values()), 1)
    precision = common / max(sum(hyp.values()), 1)
    f1 = 2 * recall * precision / max(recall + precision, 1e-9)
    return {"word_recall": recall, "word_precision": precision, "word_f1": f1}


def silver_pages(silver_dir: Path) -> list:
    """Silver pages without degenerate tiles (a repetition loop would distort the reference)."""
    out = []
    for path in sorted(Path(silver_dir).glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if any(lp.get("still_degenerate") for lp in rec.get("loops") or []):
            continue
        out.append({"file": rec["page_id"], "year": int(rec["year"]), "text": "\n".join(rec["tile_texts"])})
    return out


def ocr_texts(file: str, year: int, ocr_dir: Path, scans: Path, pdf_of: dict) -> dict:
    ours = json.loads((ocr_dir / str(year) / f"{file}.json").read_text(encoding="utf-8"))["text"]
    nzz = (scans / pdf_of[file]).with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
    return {"tesseract": ours, "nzz": nzz}


# ─── known-item queries ───────────────────────────────────────────────────────

def passages(text: str, n: int = 3, length: int = 30, skip: int = 40) -> list:
    """``n`` passages of ``length`` words, evenly spread after the masthead (first ``skip`` words)."""
    words = clean_ocr_text(text).split()[skip:]
    if len(words) < length * (n + 1):
        return []
    step = (len(words) - length) // (n + 1)
    return [" ".join(words[step * (i + 1):step * (i + 1) + length]) for i in range(n)]


def run_queries(queries: list, model, collection, bm25, top_k: int = 10, rrf_k: int = 60) -> dict:
    """``{method: [ranked article ids per query]}``."""
    from retrieval import _QUERY_INSTRUCTION, reciprocal_rank_fusion, search_bm25

    emb = model.encode([_QUERY_INSTRUCTION + q for q in queries], batch_size=64, normalize_embeddings=True,
                       show_progress_bar=False).tolist()
    dense = []
    for start in range(0, len(emb), 100):
        res = collection.query(query_embeddings=emb[start:start + 100], n_results=top_k, include=["metadatas"])
        dense += [[{"article_id": m["article_id"], "chunk_index": m["chunk_index"]} for m in metas]
                  for metas in res["metadatas"]]
    sparse = [search_bm25(q, bm25, top_k) for q in queries]
    hybrid = [reciprocal_rank_fusion([d, s], k=rrf_k) for d, s in zip(dense, sparse)]
    return {m: [[r["article_id"] for r in rs] for rs in ranked]
            for m, ranked in (("dense", dense), ("bm25", sparse), ("hybrid", hybrid))}


def scores(ranked: list, target: str) -> dict:
    from evaluate import hit_at_k, mrr

    ids = list(dict.fromkeys(ranked))
    return {"hit_at_1": hit_at_k(ids, {target}, 1), "hit_at_5": hit_at_k(ids, {target}, 5), "mrr": mrr(ids, {target})}


# ─── report ───────────────────────────────────────────────────────────────────

def decade(year: int) -> str:
    return f"{year // 10 * 10}s"


def plot(pages, queries, out: Path) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax, title, ylabel):
        ax.set_title(title, loc="left", fontsize=11, color="#1a1a1a")
        ax.set_ylabel(ylabel, fontsize=9, color="#555")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbb")
        ax.tick_params(colors="#555", labelsize=9)
        ax.set_ylim(0, 1)

    def lines(ax, frame, y):
        for src in SOURCES:
            d = frame[frame.source == src]
            ax.plot(d.x, d[y], color=COLORS[src], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=2, label=LABELS[src])
            ax.annotate(f"{d[y].iloc[-1]:.2f}", (d.x.iloc[-1], d[y].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color="#333")
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    files = []
    q = queries[queries.method == "hybrid"]
    figs = [
        ("ocr_quality_by_decade.png", "OCR quality per decade (word F1 vs silver)", "word F1",
         pages.groupby(["source", "decade"], as_index=False).word_f1.mean().rename(columns={"decade": "x"}), "word_f1"),
        ("hit5_by_decade.png", "Known-item retrieval per decade (hybrid, Hit@5)", "Hit@5",
         q.groupby(["source", "decade"], as_index=False).hit_at_5.mean().rename(columns={"decade": "x"}), "hit_at_5"),
        ("hit5_by_ocr_quality.png", "Hit@5 by OCR quality of the page (hybrid)", "Hit@5",
         q.groupby(["source", "f1_bin"], as_index=False, observed=True).hit_at_5.mean()
          .rename(columns={"f1_bin": "x"}).assign(x=lambda d: d.x.astype(str)), "hit_at_5"),
    ]
    for name, title, ylabel, frame, y in figs:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
        lines(ax, frame, y)
        style(ax, title, ylabel)
        if name.startswith("hit5_by_ocr"):
            ax.set_xlabel("word F1 of the page's OCR", fontsize=9, color="#555")
        fig.tight_layout()
        fig.savefig(out / name)
        plt.close(fig)
        files.append(out / name)
    return files


def main(argv=None) -> None:
    import csv

    import chromadb
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    ap.add_argument("--ocr-dir", type=Path,
                    default=Path("data/ocr_full/tesseract_psm_3_lang_german_print_cols_1_norm"))
    ap.add_argument("--scans", type=Path, default=Path(SCANS_DIR))
    ap.add_argument("--out", type=Path, default=Path("data/eval/ocr_quality"))
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    with (args.scans / "index.csv").open(encoding="utf-8", newline="") as f:
        pdf_of = {Path(r["pdf"]).stem: r["pdf"] for r in csv.DictReader(f)}

    # 1. OCR quality
    silver = silver_pages(args.silver)
    page_rows, query_rows = [], []
    for p in silver:
        for src, text in ocr_texts(p["file"], p["year"], args.ocr_dir, args.scans, pdf_of).items():
            page_rows.append({"file": p["file"], "year": p["year"], "decade": decade(p["year"]), "source": src,
                              **word_overlap(p["text"], text)})
    pages = pd.DataFrame(page_rows)
    print(f"{len(silver)} silver pages; mean word F1: "
          + ", ".join(f"{s} {pages[pages.source == s].word_f1.mean():.3f}" for s in SOURCES))

    # 2. known-item retrieval
    queries = [(p["file"], p["year"], q) for p in silver for q in passages(p["text"])]
    print(f"{len(queries)} queries from {len({f for f, _, _ in queries})} pages")
    from retrieval import build_bm25_index, load_models

    model, _ = load_models()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    for src, name in SOURCES.items():
        col = client.get_collection(name)
        bm25 = build_bm25_index(col, corpus="historical")
        ranked = run_queries([q for _, _, q in queries], model, col, bm25)
        for method, lists in ranked.items():
            for (file, year, q), ids in zip(queries, lists):
                query_rows.append({"file": file, "year": year, "decade": decade(year), "source": src,
                                   "method": method, "query": q, **scores(ids, file)})
    qdf = pd.DataFrame(query_rows)
    f1 = pages.set_index(["file", "source"]).word_f1
    qdf["word_f1"] = [f1[(f, s)] for f, s in zip(qdf.file, qdf.source)]
    qdf["f1_bin"] = pd.cut(qdf.word_f1, [0, 0.6, 0.7, 0.8, 0.9, 1.0])

    pages.to_csv(args.out / "pages.csv", index=False)
    qdf.drop(columns="f1_bin").to_csv(args.out / "queries.csv", index=False)

    # summary
    overall = qdf.groupby(["source", "method"])[["hit_at_1", "hit_at_5", "mrr"]].mean().round(3)
    by_dec = (qdf[qdf.method == "hybrid"].groupby(["decade", "source"]).hit_at_5.mean().unstack().round(3)
              .join(pages.groupby(["decade", "source"]).word_f1.mean().unstack().round(3), lsuffix="_hit5",
                    rsuffix="_wordF1"))
    by_bin = (qdf[qdf.method == "hybrid"].groupby(["f1_bin", "source"], observed=True)
              .agg(hit_at_5=("hit_at_5", "mean"), queries=("hit_at_5", "size")).round(3))
    quality = pages.groupby("source")[["word_recall", "word_precision", "word_f1"]].mean().round(3)
    figures = plot(pages, qdf, args.out)
    md = (f"# #39 Effect of OCR quality on retrieval\n\n{len(silver)} silver pages, {len(queries)} known-item "
          f"queries (3 × 30 words of clean silver text per page), 16,720 pages per index, embedding "
          f"`{EMBEDDING_MODEL}`.\n\n## OCR quality vs silver (order-free, per page mean)\n\n"
          f"{quality.to_markdown()}\n\n## Retrieval (all queries)\n\n{overall.to_markdown()}\n\n"
          f"## Per decade (hybrid Hit@5, word F1)\n\n{by_dec.to_markdown()}\n\n"
          f"## Hit@5 by OCR quality of the page (hybrid)\n\n{by_bin.to_markdown()}\n\n"
          + "\n".join(f"![{f.stem}]({f.name})" for f in figures) + "\n")
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("rag-evaluation")
        with mlflow.start_run(run_name="ocr-quality-vs-retrieval"):
            mlflow.set_tags({"story": "#39", "corpus": "historical"})
            mlflow.log_params({"silver_pages": len(silver), "queries": len(queries), "embedding_model": EMBEDDING_MODEL,
                               "indexes": ", ".join(SOURCES.values())})
            for (src, method), row in overall.iterrows():
                mlflow.log_metrics({f"{src}.{method}.{k}": v for k, v in row.items()})
            for src, row in quality.iterrows():
                mlflow.log_metrics({f"{src}.{k}": v for k, v in row.items()})
            for f in [*figures, args.out / "summary.md", args.out / "pages.csv", args.out / "queries.csv"]:
                mlflow.log_artifact(str(f))


if __name__ == "__main__":
    main()
