"""OCR benchmark: run classic engines on the ground-truth tiles and score every source against gold.

Works on a ground-truth experiment folder (``data/gt_experiment/<exp>/``, built by the VLM
pipeline): ``pages.json``, ``tiles/<tile>.jpg``, ``gold/<tile>.txt`` (hand-corrected; ``*.draft.txt``
are ignored) and ``transcripts/<source>/<page>.json``. Engine output is written in the same
transcript format, so engines and VLMs end up side by side.

    run       transcribe tiles with every --engines spec (resumable; see ocr/engines.py)
    score     score sources against gold -> scores.csv, summary.csv, summary.md (mean, 95 % bootstrap
              CI; --by-decade adds CER per decade); --mlflow logs one run per source (experiment ``ocr``)
              --reference <source> uses a transcript source (silver ground truth) instead of gold,
              --sources limits which sources are scored (glob patterns)
    postcorrect  lexicon correction of existing transcripts -> new source ``<source>_lex``
              (rare words -> frequent NZZ word one edit away, see ocr/postprocess.py)
    validate  compare two rankings (e.g. against silver and against gold) -> ranking.md + Kendall tau

Examples:
    python scripts/ocr_benchmark.py run --exp data/gt_experiment/default --engines tesseract tesseract:psm=6
    python scripts/ocr_benchmark.py run --engines kraken:models/fraktur.mlmodel --only-gold
    python scripts/ocr_benchmark.py score --exp data/gt_experiment/default --mlflow
    # silver: rank OCR engines against the post-corrected VLM transcription of 360 pages
    python scripts/ocr_benchmark.py score --exp data/ocr_benchmark/silver \
        --reference local_Qwen_Qwen3-VL-8B-Instruct_post --sources 'tesseract*' 'kraken*'
    python scripts/ocr_benchmark.py validate data/ocr_benchmark/silver/benchmark_vs_local_Qwen_Qwen3-VL-8B-Instruct_post \
        data/ocr_benchmark/default/benchmark
"""
import argparse
import fnmatch
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr.engines import make_engine  # noqa: E402
from ocr.text import score, to_gold_conventions  # noqa: E402

DEFAULT_EXP = Path("data/gt_experiment/default")
METRICS = ["cer", "wer", "cer_norm", "recall_cer", "precision_cer"]


# ─── experiment folder ────────────────────────────────────────────────────────

def load_pages(exp: Path) -> list:
    path = exp / "pages.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: build the tiles first (scripts/gt_experiment.py transcribe)")
    return json.loads(path.read_text(encoding="utf-8"))


def tile_ids(page: dict) -> list:
    return [f"{page['page_id']}_t{k}" for k in range(page["tiles"])]


def gold_tiles(exp: Path) -> dict:
    """``{tile_id: gold text}`` for every hand-corrected tile."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((exp / "gold").glob("*.txt"))
            if not p.name.endswith(".draft.txt")}


def silver_tiles(exp: Path, reference: str, min_chars: int = 20) -> dict:
    """``{tile_id: text}`` from a transcript source used as reference (silver ground truth).

    Tiles whose output stayed degenerate (repetition loop) or with almost no text are left out:
    an empty reference would count every character an engine reads there as an error.
    """
    d = exp / "transcripts" / reference
    if not d.is_dir():
        raise SystemExit(f"reference source {d} not found")
    out = {}
    for path in sorted(d.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        bad = {lp["tile"] for lp in rec.get("loops") or [] if lp.get("still_degenerate")}
        for k, text in enumerate(rec.get("tile_texts", [])):
            if k not in bad and len(text.strip()) >= min_chars:
                out[f"{rec['page_id']}_t{k}"] = to_gold_conventions(text)
    return out


def sources(exp: Path) -> list:
    d = exp / "transcripts"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


# ─── run ──────────────────────────────────────────────────────────────────────

def transcribe_page(exp: Path, engine, page: dict) -> dict:
    from PIL import Image

    t0 = time.time()
    texts = engine.transcribe_many([Image.open(exp / "tiles" / f"{t}.jpg") for t in tile_ids(page)])
    return {"page_id": page["page_id"], "year": page["year"], "model": engine.spec,
            "served_by": [engine.spec], "seconds": round(time.time() - t0, 1), "usage": {},
            "settings": engine.settings(), "tile_texts": texts, "text": "\n".join(texts)}


def per_year(pages: list, n: int) -> list:
    """The first ``n`` pages of every year (pages.json order): a sample spread evenly over the period."""
    seen = {}
    return [p for p in pages if seen.setdefault(p["year"], []).append(p) or len(seen[p["year"]]) <= n]


def cmd_run(args) -> None:
    pages = load_pages(args.exp)
    if args.only_gold:
        gold_pages = {t.rsplit("_t", 1)[0] for t in gold_tiles(args.exp)}
        pages = [p for p in pages if p["page_id"] in gold_pages]
    if args.per_year:
        pages = per_year(pages, args.per_year)
    if args.limit:
        pages = pages[:args.limit]
    for spec in args.engines:
        engine = make_engine(spec)
        out = args.exp / "transcripts" / engine.name
        out.mkdir(parents=True, exist_ok=True)
        todo = [p for p in pages if not (out / f"{p['page_id']}.json").exists()]
        print(f"{spec} -> {out}: {len(todo)}/{len(pages)} pages to transcribe")
        tracker = RunTracker(args.mlflow_uri if args.mlflow else None, engine, args.exp, len(pages), len(todo))
        failed = 0
        for i, page in enumerate(todo, 1):
            try:
                rec = transcribe_page(args.exp, engine, page)
            except Exception as e:  # noqa: BLE001 - log and keep going, the page is retried next run
                with (out / "errors.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"page_id": page["page_id"], "error": repr(e)}) + "\n")
                print(f"  [{i}/{len(todo)}] {page['page_id']}: FAILED {e!r}", flush=True)
                failed += 1
                tracker.page(i, None, failed)
                continue
            tracker.page(i, rec["seconds"], failed)
            (out / f"{page['page_id']}.txt").write_text(rec["text"] + "\n", encoding="utf-8")
            (out / f"{page['page_id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
            print(f"  [{i}/{len(todo)}] {page['page_id']}: {len(rec['text'])} chars, {rec['seconds']:.1f}s",
                  flush=True)
        tracker.end()


class RunTracker:
    """Live progress of one engine run in MLflow (no-op without a tracking URI).

    Logs ``seconds_per_page`` and ``pages_done`` per page, so a long run can be watched in the
    MLflow UI (experiment ``ocr``, tag ``stage=transcribe``).
    """

    def __init__(self, uri, engine, exp: Path, pages: int, todo: int):
        self.run = None
        if not uri:
            return
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("ocr")
        self.mlflow = mlflow
        self.run = mlflow.start_run(run_name=f"transcribe-{engine.name}-{exp.name}")
        mlflow.set_tags({"stage": "transcribe", "gt_experiment": exp.name, "family": family(engine.name)})
        mlflow.log_params({"engine": engine.spec, "pages": pages, "todo": todo,
                           **{f"setting.{k}": str(v) for k, v in engine.settings().items()}})

    def page(self, step: int, seconds, failed: int) -> None:
        if self.run:
            metrics = {"pages_done": step, "pages_failed": failed}
            if seconds is not None:
                metrics["seconds_per_page"] = seconds
            self.mlflow.log_metrics(metrics, step=step)

    def end(self) -> None:
        if self.run:
            self.mlflow.end_run()


# ─── score ────────────────────────────────────────────────────────────────────

def score_rows(exp: Path, exclude=(), reference: str = None, patterns=None) -> list:
    """One row per (source, reference tile) that the source has transcribed.

    The reference is the gold set, or with ``reference`` a transcript source (which is then not scored
    itself). ``patterns`` (glob) limits the scored sources.
    """
    pages = {p["page_id"]: p for p in load_pages(exp)}
    ref_tiles = silver_tiles(exp, reference) if reference else gold_tiles(exp)
    gold = {t: g for t, g in ref_tiles.items() if t not in set(exclude)}
    rows = []
    for src in sources(exp):
        if src == reference or (patterns and not any(fnmatch.fnmatch(src, p) for p in patterns)):
            continue
        for tile, ref in gold.items():
            page_id, k = tile.rsplit("_t", 1)
            rec_path = exp / "transcripts" / src / f"{page_id}.json"
            if page_id not in pages or not rec_path.exists():
                continue
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            texts = rec.get("tile_texts", [])
            if int(k) >= len(texts):
                continue
            year = pages[page_id]["year"]
            rows.append({"source": src, "tile": tile, "year": year, "decade": year // 10 * 10,
                         "seconds_per_page": rec.get("seconds"), "ref_chars": len(ref),
                         **score(ref, texts[int(k)])})
    return rows


def bootstrap_ci(values, n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple:
    """Percentile bootstrap CI of the mean. With ~30 tiles a 1-2 point CER gap can be noise."""
    values = list(values)
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return means[int(lo * (n - 1))], means[int(hi * (n - 1))]


def summarize(rows: list):
    """Per source: mean of every metric, CI of the CER, tile count, rank; plus CER per decade."""
    import pandas as pd

    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    # only tiles every source has: otherwise sources are compared on different text
    common = set.intersection(*(set(g["tile"]) for _, g in df.groupby("source")))
    df = df[df["tile"].isin(common)]
    summary = df.groupby("source")[METRICS].mean()
    ci = {s: bootstrap_ci(g["cer"]) for s, g in df.groupby("source")}
    summary["cer_ci_low"] = [ci[s][0] for s in summary.index]
    summary["cer_ci_high"] = [ci[s][1] for s in summary.index]
    # character-weighted: a short masthead strip counts as little as its text, not as much as a full tile
    for m in ("cer", "wer"):
        summary[f"{m}_weighted"] = (df[m] * df["ref_chars"]).groupby(df["source"]).sum() / df.groupby("source")["ref_chars"].sum()
    summary["cer_median"] = df.groupby("source")["cer"].median()
    summary["tiles"] = df.groupby("source")["tile"].nunique()
    summary["seconds_per_page"] = df.groupby("source")["seconds_per_page"].median()  # robust to a stalled page
    summary["rank"] = summary["cer"].rank(method="min").astype(int)
    by_decade = df.pivot_table(index="decade", columns="source", values="cer", aggfunc="mean")
    return summary.sort_values("cer"), by_decade


def _md(df, floatfmt: str = "{:.3f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in zip(df.index, df.astype(object).values):  # object keeps int columns as ints
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


# fixed colour per engine family (validated categorical palette, slots 1-4), never by rank
FAMILY_COLORS = {"tesseract": "#2a78d6", "kraken": "#eb6834", "pero": "#1baf7a", "calamari": "#eda100"}
OTHER_COLOR = "#8a8984"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def family(source: str) -> str:
    return next((f for f in FAMILY_COLORS if source.startswith(f)), "other")


def short_name(source: str) -> str:
    """Readable label: ``tesseract_psm_3_lang_frak2021_norm`` -> ``tesseract frak2021 +norm``."""
    import re

    name = re.sub(r"pero_eu_cz_print_newspapers_\d{4}-\d{2}-\d{2}", "", source)
    name = name.replace("_psm_3_lang_", " ").replace("_psm_3", " Fraktur+deu").replace("_psm_", " psm ")
    for step in ("norm", "sauvola", "contrast"):
        name = re.sub(rf"_{step}(?=_|$)", f" +{step}", name)
    return " ".join(name.replace("_", " ").split())


def pareto(df) -> list:
    """Sources no other source beats on both speed and CER."""
    return [s for s, r in df.iterrows()
            if not ((df["seconds_per_page"] <= r["seconds_per_page"]) & (df["cer"] < r["cer"])).any()]


def plot_summary(summary, out: Path, title: str) -> list:
    """``cer.png`` (CER with 95 % CI per source) and ``speed_vs_cer.png``; returns the paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK_MUTED,
                         "xtick.color": INK_MUTED, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False})
    df = summary.sort_values("cer", ascending=False)  # best ends up on top
    colors = [FAMILY_COLORS.get(family(s), OTHER_COLOR) for s in df.index]
    paths = []

    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(df) + 1.4))
    y = range(len(df))
    ax.hlines(y, df["cer_ci_low"], df["cer_ci_high"], color=colors, linewidth=2)
    ax.scatter(df["cer"], y, color=colors, s=48, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, (_, row) in zip(y, df.iterrows()):
        ax.text(row["cer_ci_high"], yi, f"  {row['cer']:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(list(y), [short_name(s) for s in df.index])
    ax.set_xlim(0, max(df["cer_ci_high"].max() * 1.15, 0.05))
    ax.set_xlabel("CER (mean, line = 95 % bootstrap CI)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fams = [f for f in FAMILY_COLORS if any(family(s) == f for s in df.index)]
    ax.legend(handles=[plt.Line2D([], [], marker="o", linestyle="", color=FAMILY_COLORS[f], label=f)
                       for f in fams], frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02),
              ncol=max(len(fams), 1), borderaxespad=0, handletextpad=0.2)
    ax.set_title(title, loc="left", color=INK, fontsize=10, pad=22)
    fig.tight_layout()
    paths.append(out / "cer.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(df["seconds_per_page"], df["cer"], color=colors, s=56, edgecolor="white", linewidth=1.5, zorder=3)
    # label the best trade-offs only (the rest is in cer.png); points that coincide share one label
    groups = {}
    for src in pareto(df):
        row = df.loc[src]
        key = (round(row["cer"], 2), round(np.log10(max(row["seconds_per_page"], 1e-3)), 1))
        groups.setdefault(key, []).append(src)
    for members in groups.values():
        row = df.loc[members[0]]
        ax.annotate(" / ".join(short_name(m) for m in members), (row["seconds_per_page"], row["cer"]),
                    textcoords="offset points", xytext=(7, -3), fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lo, hi = df["seconds_per_page"].min() / 1.5, df["seconds_per_page"].max() * 3
    ax.set_xlim(lo, hi)
    ax.set_xticks([t for t in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi])
    ax.set_xlabel("seconds per page (median, log scale)")
    ax.set_ylabel("CER")
    ax.set_ylim(0, None)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}: accuracy vs. speed (lower left is better)", loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    paths.append(out / "speed_vs_cer.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def kendall_tau(a: list, b: list) -> float:
    """Rank agreement of two orderings of the same items: 1 = identical, -1 = reversed."""
    pos = {x: i for i, x in enumerate(b)}
    pairs = [(x, y) for i, x in enumerate(a) for y in a[i + 1:]]
    if not pairs:
        return float("nan")
    return sum(1 if pos[x] < pos[y] else -1 for x, y in pairs) / len(pairs)


def compare_rankings(primary, check) -> tuple:
    """Side by side: rank and CER of every source both summaries score, plus Kendall tau.

    ``primary`` and ``check`` are summary frames (index source, column cer), e.g. silver and gold.
    """
    import pandas as pd

    common = [s for s in primary.sort_values("cer").index if s in check.index]
    a, b = primary.loc[common, "cer"], check.loc[common, "cer"]
    table = pd.DataFrame({"cer_primary": a, "rank_primary": a.rank(method="min").astype(int),
                          "cer_check": b, "rank_check": b.rank(method="min").astype(int)})
    table.index.name = "source"
    return table, kendall_tau(common, list(b.sort_values().index))


def log_mlflow(summary, exp: Path, out: Path, uri: str, reference: str = "gold",
               experiment: str = "ocr") -> None:
    """One parent run per scoring (summary + charts), one child run per source with its metrics."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"benchmark-{exp.name}-vs-{reference}"):
        mlflow.set_tags({"stage": "benchmark", "reference": reference, "gt_experiment": exp.name})
        mlflow.log_artifacts(str(out))
        for src, row in summary.iterrows():
            with mlflow.start_run(run_name=src, nested=True):
                mlflow.set_tags({"stage": "benchmark", "reference": reference, "family": family(src)})
                mlflow.log_params({"source": src, "gt_experiment": exp.name, "tiles": int(row["tiles"])})
                mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "tiles" and v == v})


def cmd_score(args) -> None:
    rows = score_rows(args.exp, exclude=args.exclude or (), reference=args.reference, patterns=args.sources)
    ref_name = f"reference `{args.reference}` (silver)" if args.reference else "gold"
    if not rows:
        raise SystemExit(f"no {ref_name} tiles with transcriptions in {args.exp}")
    summary, by_decade = summarize(rows)
    out = args.exp / ("benchmark" if not args.reference else f"benchmark_vs_{args.reference}")
    out.mkdir(exist_ok=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    summary.to_csv(out / "summary.csv")
    common = set.intersection(*({r["tile"] for r in rows if r["source"] == src} for src in summary.index))
    pages = len({t.rsplit("_t", 1)[0] for t in common})
    text = (f"# OCR benchmark `{args.exp.name}` against {ref_name}\n\n"
            f"{int(summary['tiles'].max())} tiles ({pages} pages) common to all {len(summary)} sources. "
            "`cer`/`wer` diplomatic and in order, `cer_norm` after normalisation (long s, hyphenation, "
            "whitespace), `recall_cer` = missing/misread text, `precision_cer` = invented text, "
            "`*_weighted` = weighted by reference length, `seconds_per_page` = median. "
            "Overlapping CIs mean the difference is not established.\n\n"
            f"{_md(summary)}\n")
    if args.by_decade:
        text += f"\n## CER per decade\n\n{_md(by_decade)}\n"
    plot_summary(summary, out, f"{args.exp.name} vs {args.reference or 'gold'}")
    text += "\n![CER](cer.png)\n\n![speed vs CER](speed_vs_cer.png)\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    if args.mlflow:
        log_mlflow(summary, args.exp, out, args.mlflow_uri, reference=args.reference or "gold")


def cmd_postcorrect(args) -> None:
    import collections

    from ocr.postprocess import _WORD, lexicon_correct

    lex = collections.Counter(json.loads(args.lexicon.read_text(encoding="utf-8")))
    pages = {p["page_id"]: p for p in load_pages(args.exp)}
    for src in args.sources:
        d = args.exp / "transcripts" / src
        out = args.exp / "transcripts" / f"{src}_lex"
        out.mkdir(exist_ok=True)
        n = 0
        for path in sorted(d.glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            page = pages.get(rec.get("page_id", path.stem), {})
            nzz = args.scans_root / Path(page["pdf"]).with_suffix(".txt") if page.get("pdf") else None
            own = (collections.Counter(_WORD.findall(nzz.read_text(encoding="utf-8", errors="replace")))
                   if nzz and nzz.exists() else None)  # the page's own NZZ OCR must not hint
            tiles, changes = [], []
            for text in rec["tile_texts"]:
                text, ch = lexicon_correct(to_gold_conventions(text), lex, exclude=own)
                tiles.append(text)
                changes += ch
            n += len(changes)
            new = rec | {"tile_texts": tiles, "text": "\n".join(tiles),
                         "settings": {**rec.get("settings", {}), "postcorrect": "lexicon"},
                         "postcorrect": {"from": src, "own_page_excluded": own is not None, "changes": changes}}
            (out / path.name).write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
            (out / f"{path.stem}.txt").write_text(new["text"] + "\n", encoding="utf-8")
        print(f"{src} -> {out.name}: {n} words changed")


def cmd_llmcorrect(args) -> None:
    from ocr.llm_correct import correct, word_changes

    pages = load_pages(args.exp)
    ref = silver_tiles(args.exp, args.reference) if args.reference else gold_tiles(args.exp)
    if args.only_gold:
        keep = {t.rsplit("_t", 1)[0] for t in gold_tiles(args.exp)}
        pages = [p for p in pages if p["page_id"] in keep]
    if args.per_year:
        pages = per_year(pages, args.per_year)
    tag = re.sub(r"[^A-Za-z0-9]+", "", args.model) + ("_think" if args.think else "")
    for src in args.sources:
        d = args.exp / "transcripts" / src
        out = args.exp / "transcripts" / f"{src}_llm_{tag}"
        out.mkdir(exist_ok=True)
        total = {"fixed": 0, "broken": 0, "other": 0, "sent": 0, "rejected": 0, "seconds": 0.0}
        todo = [p for p in pages if (d / f"{p['page_id']}.json").exists()]
        for i, page in enumerate(todo, 1):
            path = out / f"{page['page_id']}.json"
            if path.exists():
                rec = json.loads(path.read_text(encoding="utf-8"))
            else:
                rec = json.loads((d / path.name).read_text(encoding="utf-8"))
                tiles, stats = [], []
                for k, text in enumerate(rec["tile_texts"]):
                    text = to_gold_conventions(text)
                    new, st = correct(text, args.model, page["year"], think=args.think)
                    tid = f"{page['page_id']}_t{k}"
                    st["words"] = word_changes(text, new, ref[tid]) if tid in ref else None
                    tiles.append(new)
                    stats.append(st)
                rec = rec | {"tile_texts": tiles, "text": "\n".join(tiles),
                             "seconds": rec.get("seconds", 0) + sum(st["seconds"] for st in stats),
                             "settings": {**rec.get("settings", {}), "postcorrect": f"llm:{args.model}"},
                             "postcorrect": {"from": src, "model": args.model, "tiles": stats}}
                path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
                (out / f"{page['page_id']}.txt").write_text(rec["text"] + "\n", encoding="utf-8")
            for st in rec["postcorrect"]["tiles"]:
                for key in ("sent", "rejected", "seconds"):
                    total[key] += st[key]
                for key, v in (st["words"] or {}).items():
                    total[key] += v
            print(f"\r{out.name}: {i}/{len(todo)} pages", end="", flush=True)
        print(f"\n{src} -> {out.name}: {total['fixed']} words fixed, {total['broken']} broken, "
              f"{total['other']} other; {total['rejected']}/{total['sent']} chunks rejected, "
              f"{total['seconds'] / max(len(todo), 1):.1f} s/page")


def cmd_validate(args) -> None:
    import pandas as pd

    primary, check = (pd.read_csv(Path(d) / "summary.csv", index_col=0) for d in (args.primary, args.check))
    table, tau = compare_rankings(primary, check)
    text = (f"# Ranking check\n\nprimary: `{args.primary}`  \ncheck: `{args.check}`\n\n"
            f"{_md(table)}\n\nKendall tau = {tau:.2f} over {len(table)} sources "
            "(1 = same order, 0 = unrelated, -1 = reversed).\n")
    Path(args.primary, "ranking.md").write_text(text, encoding="utf-8")
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engines", nargs="+", required=True, help="engine specs, see ocr/engines.py")
    r.add_argument("--only-gold", action="store_true", help="only pages that have gold tiles")
    r.add_argument("--per-year", type=int, help="only the first N pages of every year (slow engines)")
    r.add_argument("--limit", type=int, help="first N pages (smoke test)")
    r.add_argument("--mlflow", action="store_true", help="log progress per page (experiment ocr)")
    r.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    s = sub.add_parser("score")
    s.add_argument("--exclude", nargs="*", help="tile ids to leave out (e.g. a few-shot example)")
    s.add_argument("--mlflow", action="store_true", help="log summary, charts and per-source metrics")
    s.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    s.add_argument("--reference", help="transcript source to score against instead of gold (silver)")
    s.add_argument("--sources", nargs="+", help="only these sources (glob patterns, e.g. 'tesseract*')")
    s.add_argument("--by-decade", action="store_true", help="also report CER per decade")
    for p in (r, s):
        p.add_argument("--exp", type=Path, default=DEFAULT_EXP)
    pc = sub.add_parser("postcorrect", help="lexicon correction of existing transcripts")
    pc.add_argument("--exp", type=Path, default=DEFAULT_EXP)
    pc.add_argument("--sources", nargs="+", required=True)
    pc.add_argument("--lexicon", type=Path, default=Path("data/gt_experiment/nzz_lexicon.json"),
                    help="word frequencies of the whole NZZ OCR (scripts/gt_experiment.py postprocess builds it)")
    pc.add_argument("--scans-root", type=Path, default=Path("."), help="folder the pdf paths in pages.json start from")
    lc = sub.add_parser("llmcorrect", help="correct existing transcripts with a local LLM (Ollama)")
    lc.add_argument("--exp", type=Path, default=DEFAULT_EXP)
    lc.add_argument("--sources", nargs="+", required=True)
    lc.add_argument("--model", required=True, help="Ollama model, e.g. gemma4")
    lc.add_argument("--reference", help="silver source for the fixed/broken word count (default: gold)")
    lc.add_argument("--think", action="store_true", help="let the model reason first (gemma4 always does)")
    lc.add_argument("--only-gold", action="store_true")
    lc.add_argument("--per-year", type=int)
    v = sub.add_parser("validate", help="compare the ranking of two score runs")
    v.add_argument("primary", type=Path, help="benchmark folder with summary.csv (e.g. silver)")
    v.add_argument("check", type=Path, help="benchmark folder to check it against (e.g. gold)")
    args = ap.parse_args(argv)
    {"run": cmd_run, "score": cmd_score, "postcorrect": cmd_postcorrect, "llmcorrect": cmd_llmcorrect, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    main()
