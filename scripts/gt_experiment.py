"""Ground-truth experiment: which transcription of the NZZ scans is the most accurate?

Several vision LLMs transcribe the same scan tiles; their output is compared with each other and
with the NZZ's own OCR. All steps are resumable and write to data/gt_experiment/<exp>/.

    transcribe  sample pages, cut them into horizontal tiles, let every --models backend transcribe
    gold        pick a few tiles and write editable drafts; you correct them by hand -> gold set
    postprocess correct a source with rules + NZZ OCR as second opinion -> new source <source>_post
    judge       an LLM judge sees each tile and ranks all candidate transcriptions (anonymised)
    report      error rates against gold, judge ranks, pairwise agreement -> report.md

Examples:
    python scripts/gt_experiment.py transcribe --models anthropic:claude-opus-5-5 openai:gpt-5.1 \\
        --per-year 1 --limit 5
    python scripts/gt_experiment.py gold --n 15
    python scripts/gt_experiment.py judge --judge anthropic:claude-opus-5-5
    python scripts/gt_experiment.py report

Backend specs are documented in ocr/llm_backends.py. API calls cost money: start with --limit.
"""
import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr.compare import agreement, rank_candidates, score_against_gold, score_page_against_lines  # noqa: E402
from ocr.judge import split_by_tile  # noqa: E402
from ocr.llm_backends import make_backend, slug, with_retry  # noqa: E402
from ocr.pages import SCANS_DIR, fit, load_page_image, sample_pages, split_rows, zenodo_pages  # noqa: E402
from ocr.postprocess import _WORD, build_lexicon, fix_punct_spacing, vote_with_ocr  # noqa: E402
from ocr.transcribe import PROMPTS, build_prompt, collapse_loops, find_loops, is_degenerate  # noqa: E402

ROOT = Path("data/gt_experiment")
ZENODO_GT = Path("data/zenodo/extracted/NZZ-black-letter-ground-truth-master/xml/NZZ_groundtruth")
NZZ = "nzz"
MAX_SPLIT_DEPTH = 2  # a degenerate tile is halved at most twice (quarter tiles)
MIN_TILE_CHARS = 150  # masthead strips etc.: too little text to compare meaningfully


# ─── experiment layout ────────────────────────────────────────────────────────

class Experiment:
    def __init__(self, root: Path):
        self.root = root
        self.tiles_dir = root / "tiles"
        self.trans_dir = root / "transcripts"
        self.gold_dir = root / "gold"
        self.judge_dir = root / "judge"

    @property
    def manifest_path(self) -> Path:
        return self.root / "pages.json"

    def pages(self) -> list:
        return json.loads(self.manifest_path.read_text(encoding="utf-8")) if self.manifest_path.exists() else []

    def save_pages(self, pages: list) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")

    def tile_ids(self, page: dict) -> list:
        return [f"{page['page_id']}_t{k}" for k in range(page["tiles"])]

    def tile_image(self, tile_id: str):
        from PIL import Image

        return Image.open(self.tiles_dir / f"{tile_id}.jpg")

    def models(self) -> list:
        return sorted(d.name for d in self.trans_dir.iterdir() if d.is_dir()) if self.trans_dir.exists() else []

    def transcript(self, model: str, page_id: str):
        p = self.trans_dir / model / f"{page_id}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def gold(self, tile_id: str):
        p = self.gold_dir / f"{tile_id}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def sources(self, page: dict, reference: str = None, use_gold: bool = True) -> dict:
        """All transcriptions of one page as ``{source: [text per tile]}``, NZZ OCR included.

        The NZZ OCR exists only per page and in its own reading order; its lines are assigned to
        tiles by fuzzy matching against an anchor text per tile: the gold text if there is one
        (and ``use_gold``), else the ``reference`` model's transcription.
        """
        out = {}
        for m in self.models():
            rec = self.transcript(m, page["page_id"])
            if rec and len(rec["tile_texts"]) == page["tiles"]:
                out[m] = rec["tile_texts"]
        nzz_txt = Path(page["pdf"]).with_suffix(".txt")
        ref = reference if reference in out else next(iter(out), None)
        if ref and nzz_txt.exists():
            anchors = [(use_gold and self.gold(t)) or out[ref][k] for k, t in enumerate(self.tile_ids(page))]
            out[NZZ] = split_by_tile(nzz_txt.read_text(encoding="utf-8", errors="replace"), anchors)
        return out


# ─── transcribe ───────────────────────────────────────────────────────────────

def prepare_pages(exp: Experiment, args) -> list:
    """Sample pages (or reuse the manifest) and store the tile crops once, shared by all models."""
    known = {p["page_id"]: p for p in exp.pages()}
    xml_of = {}
    if args.zenodo:  # the pages that have human ground truth from Zenodo (front pages, one per year)
        pairs = [(ref, xml) for ref, xml in zenodo_pages(args.zenodo, args.scans)
                 if not args.years or ref.year in args.years]
        sampled, xml_of = [ref for ref, _ in pairs], {ref.page_id: str(xml) for ref, xml in pairs}
    else:
        sampled = sample_pages(args.scans, args.per_year, args.seed, years=set(args.years or []))
    if args.limit:
        rng = random.Random(args.seed)
        sampled = sorted(rng.sample(sampled, min(args.limit, len(sampled))), key=lambda p: p.page_id)
    exp.tiles_dir.mkdir(parents=True, exist_ok=True)
    for ref in sampled:
        if ref.page_id in known:
            continue
        tiles = split_rows(load_page_image(ref.pdf), args.tiles)
        for k, tile in enumerate(tiles):
            tile.convert("L").save(exp.tiles_dir / f"{ref.page_id}_t{k}.jpg", quality=92)
        known[ref.page_id] = {"page_id": ref.page_id, "year": ref.year, "pdf": str(ref.pdf), "tiles": len(tiles)}
        if ref.page_id in xml_of:
            known[ref.page_id]["zenodo_xml"] = xml_of[ref.page_id]
    pages = sorted(known.values(), key=lambda p: p["page_id"])
    exp.save_pages(pages)
    return pages


def _transcribe_tile(backend, prompt: str, img, example_img, max_tokens: int, calls: list, depth: int = 0) -> str:
    """Transcribe one tile; if the output degenerates (repetition loop, foreign script), split the tile
    in two at a line gap and transcribe the halves, down to ``MAX_SPLIT_DEPTH`` levels.

    A stronger repetition penalty does not help here: the loop disappears, but the model then drifts
    into invented word lists. A smaller image with less text does help.
    """
    fitted = fit(img, backend.max_side)
    images = [example_img, fitted] if example_img is not None else [fitted]
    text = with_retry(lambda: backend.generate(prompt, images, max_new_tokens=max_tokens))
    calls.append((backend.last_served_by, backend.last_usage))
    if depth >= MAX_SPLIT_DEPTH or not is_degenerate(text):
        return text
    return "\n".join(_transcribe_tile(backend, prompt, half, example_img, max_tokens, calls, depth + 1)
                     for half in split_rows(img, 2))


def transcribe_one(exp: Experiment, backend, page: dict, max_tokens: int, prompt: str, example_img=None) -> dict:
    t0 = time.time()
    texts, served, usage, loops = [], set(), defaultdict(int), []
    for tile_id in exp.tile_ids(page):
        calls = []
        text = _transcribe_tile(backend, prompt, exp.tile_image(tile_id), example_img, max_tokens, calls)
        if len(calls) > 1:  # the tile was split because of a loop
            loops.append({"tile": len(texts), "calls": len(calls), "still_degenerate": is_degenerate(text)})
            text = collapse_loops(text)
        texts.append(text)
        for who, use in calls:
            served.add(who)
            for k, v in (use or {}).items():
                usage[k] += v
    return {"page_id": page["page_id"], "year": page["year"], "model": backend.spec,
            "served_by": sorted(s for s in served if s), "seconds": round(time.time() - t0, 1),
            "usage": dict(usage), "loops": loops, "tile_texts": texts, "text": "\n".join(texts)}


def _has_loop(rec) -> bool:
    return bool(rec) and any(is_degenerate(t) for t in rec["tile_texts"])


def cmd_transcribe(exp: Experiment, args) -> None:
    if args.only_gold:  # quick variant tests: only the pages that have gold tiles
        gold_pages = {p.name.rsplit("_t", 1)[0] for p in exp.gold_dir.glob("*.txt") if not p.name.endswith(".draft.txt")}
        pages = [p for p in exp.pages() if p["page_id"] in gold_pages]
    else:
        pages = prepare_pages(exp, args)
    print(f"{len(pages)} pages in experiment {exp.root}")
    example_text = example_img = None
    if args.fewshot:  # a finished gold tile as worked example; the report leaves it out of the gold scores
        example_text = exp.gold(args.fewshot)
        if not example_text:
            raise SystemExit(f"--fewshot {args.fewshot}: no gold text {exp.gold_dir / (args.fewshot + '.txt')}")
        example_img = exp.tile_image(args.fewshot)
    prompt = build_prompt(args.prompt, example_text)
    if args.name and len(args.models) > 1:
        raise SystemExit("--name only works with a single --models entry")
    for spec in args.models:
        name = args.name or slug(spec)
        out = exp.trans_dir / name
        out.mkdir(parents=True, exist_ok=True)
        todo = [p for p in pages if not (out / f"{p['page_id']}.json").exists()
                or (args.redo_loops and _has_loop(exp.transcript(name, p["page_id"])))]
        print(f"\n{spec} -> {name}: {len(todo)} pages to transcribe")
        if not todo:
            continue
        backend = make_backend(spec, effort=args.effort, base_url=args.base_url)
        if args.repetition_penalty is not None and hasattr(backend, "vlm"):
            backend.vlm.repetition_penalty = args.repetition_penalty
        ex = fit(example_img, backend.max_side) if example_img is not None else None
        settings = {"prompt": args.prompt, "fewshot_tile": args.fewshot,
                    "repetition_penalty": getattr(getattr(backend, "vlm", None), "repetition_penalty", None)}
        workers = 1 if spec.startswith("local:") else args.workers
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(transcribe_one, exp, backend, p, args.max_tokens, prompt, ex): p for p in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                page = futures[fut]
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001 - log and keep going, the page is retried next run
                    with (out / "errors.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"page_id": page["page_id"], "error": repr(e)}) + "\n")
                    print(f"  [{i}/{len(todo)}] {page['page_id']}: FAILED {e!r}", flush=True)
                    continue
                rec |= settings
                (out / f"{page['page_id']}.txt").write_text(rec["text"] + "\n", encoding="utf-8")
                (out / f"{page['page_id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
                print(f"  [{i}/{len(todo)}] {page['page_id']}: {len(rec['text'])} chars, "
                      f"{rec['seconds']:.0f}s, tokens {rec['usage']}", flush=True)


# ─── postprocess ──────────────────────────────────────────────────────────────

def load_lexicon(path: Path, scans: Path):
    """Word frequencies over the whole NZZ OCR (built once, ~5 min, then cached as JSON)."""
    import collections

    if path.exists():
        return collections.Counter(json.loads(path.read_text(encoding="utf-8")))
    print(f"building lexicon from {scans} ...", flush=True)
    lex = build_lexicon(scans.rglob("*.txt"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    return lex


def cmd_postprocess(exp: Experiment, args) -> None:
    import collections

    lex = load_lexicon(args.lexicon, args.scans)
    name = args.name or f"{args.source}_post"
    out = exp.trans_dir / name
    out.mkdir(parents=True, exist_ok=True)
    n_pages = n_changes = 0
    for page in exp.pages():
        rec = exp.transcript(args.source, page["page_id"])
        if not rec:
            continue
        # NZZ lines are placed on tiles with the source itself as anchor, never with gold (no leakage)
        nzz = exp.sources(page, args.source, use_gold=False).get(NZZ) if not args.no_ocr else None
        nzz_txt = Path(page["pdf"]).with_suffix(".txt")
        own = (collections.Counter(w for w in _WORD.findall(nzz_txt.read_text(encoding="utf-8", errors="replace"))
                                   if len(w) > 1) if nzz_txt.exists() else None)  # a word must not vote for itself
        tiles, changes = [], []
        for k, text in enumerate(rec["tile_texts"]):
            text = fix_punct_spacing(text)
            if nzz:
                text, ch = vote_with_ocr(text, nzz[k], lex, ratio=args.ratio, min_count=args.min_count, exclude=own)
                changes += ch
            tiles.append(text)
        new = rec | {"tile_texts": tiles, "text": "\n".join(tiles), "postprocess":
                     {"from": args.source, "ocr_vote": not args.no_ocr, "ratio": args.ratio,
                      "min_count": args.min_count, "changes": changes}}
        (out / f"{page['page_id']}.txt").write_text(new["text"] + "\n", encoding="utf-8")
        (out / f"{page['page_id']}.json").write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
        n_pages += 1
        n_changes += len(changes)
    print(f"{args.source} -> {name}: {n_pages} pages, {n_changes} words replaced by the NZZ OCR reading")


# ─── gold ─────────────────────────────────────────────────────────────────────

def cmd_gold(exp: Experiment, args) -> None:
    """Pick tiles spread over the decades and write drafts to correct by hand."""
    exp.gold_dir.mkdir(parents=True, exist_ok=True)
    draft_from = args.draft_from or (exp.models() or [NZZ])[0]
    by_decade = defaultdict(list)
    for page in exp.pages():
        if args.decades and page["year"] // 10 * 10 not in args.decades:
            continue
        src = exp.sources(page, reference=args.reference)
        for k, tile_id in enumerate(exp.tile_ids(page)):
            if (exp.gold_dir / f"{tile_id}.draft.txt").exists() or exp.gold(tile_id):
                continue  # already prepared: --n counts new tiles only
            draft = "" if draft_from == "empty" else (src.get(draft_from) or [""] * page["tiles"])[k]
            if draft_from != "empty" and len(draft) < MIN_TILE_CHARS:
                continue
            by_decade[page["year"] // 10 * 10].append((tile_id, draft))
    rng = random.Random(args.seed)
    for tiles in by_decade.values():
        rng.shuffle(tiles)
    picked, decades = [], sorted(by_decade)
    while len(picked) < args.n and any(by_decade.values()):  # round robin over decades
        for d in decades:
            if by_decade[d] and len(picked) < args.n:
                picked.append(by_decade[d].pop())
    new = 0
    for tile_id, draft in picked:
        draft_path = exp.gold_dir / f"{tile_id}.draft.txt"
        if draft_path.exists() or (exp.gold_dir / f"{tile_id}.txt").exists():
            continue
        exp.tile_image(tile_id).save(exp.gold_dir / f"{tile_id}.jpg", quality=95)
        draft_path.write_text(draft + "\n", encoding="utf-8")
        new += 1
    done = sum(1 for p in exp.gold_dir.glob("*.txt") if not p.name.endswith(".draft.txt"))
    print(f"{new} new drafts in {exp.gold_dir} (pre-filled from: {draft_from}); {done} gold tiles finished.\n"
          "For each <tile>.jpg: correct <tile>.draft.txt character by character against the image\n"
          "(keep historical spelling, long s may be written as s) and save it as <tile>.txt.")


# ─── judge ────────────────────────────────────────────────────────────────────

def cmd_judge(exp: Experiment, args) -> None:
    exp.judge_dir.mkdir(parents=True, exist_ok=True)
    path = exp.judge_dir / f"{slug(args.judge)}.jsonl"
    done = {json.loads(line)["tile_id"] for line in path.open(encoding="utf-8")} if path.exists() else set()
    jobs = []
    for page in exp.pages():
        src = exp.sources(page, reference=args.reference)
        if args.sources:
            src = {s: v for s, v in src.items() if s in args.sources}
        if len(src) < 2:
            continue
        for k, tile_id in enumerate(exp.tile_ids(page)):
            cands = {s: texts[k] for s, texts in src.items()}
            if tile_id in done or max(len(t) for t in cands.values()) < MIN_TILE_CHARS:
                continue
            jobs.append((page, tile_id, cands))
    print(f"{len(jobs)} tiles to judge with {args.judge} -> {path}")
    if not jobs:
        return
    judge = make_backend(args.judge, effort=args.effort, base_url=args.base_url)

    def run(job):
        page, tile_id, cands = job
        img = fit(exp.tile_image(tile_id), judge.max_side)
        res = with_retry(lambda: rank_candidates(judge, img, cands, orders=args.orders, seed=zlib.crc32(tile_id.encode())))
        return {"tile_id": tile_id, "page_id": page["page_id"], "year": page["year"], "judge": args.judge, **res}

    with ThreadPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [{i}/{len(jobs)}] FAILED {e!r}", flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            ranks = {s: round(r, 1) for s, r in sorted(rec["rank"].items(), key=lambda x: x[1])}
            print(f"  [{i}/{len(jobs)}] {rec['tile_id']}: mean rank {ranks}", flush=True)


# ─── report ───────────────────────────────────────────────────────────────────

def _table(df, floatfmt: str = "{:.3f}") -> str:
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def cmd_report(exp: Experiment, args) -> None:
    import pandas as pd

    pages = exp.pages()
    md = [f"# Ground-truth experiment `{exp.root.name}`", "",
          f"{len(pages)} pages, {sum(p['tiles'] for p in pages)} tiles, sources: {', '.join(exp.models() + [NZZ])}", ""]

    # coverage / cost
    rows = []
    for m in exp.models():
        recs = [r for r in (exp.transcript(m, p["page_id"]) for p in pages) if r]
        fallback = sum(1 for r in recs if any(s and s not in r["model"] for s in r.get("served_by", [])))
        rows.append({"source": m, "pages": len(recs),
                     "truncated_tiles": sum(t.count("[TRUNCATED") for r in recs for t in r["tile_texts"]),
                     "fallback_pages": fallback,
                     "loop_tiles": sum(len(r.get("loops", [])) for r in recs)
                     + sum(1 for r in recs if "loops" not in r for t in r["tile_texts"] if is_degenerate(t)),
                     "sec_per_page": sum(r["seconds"] for r in recs) / max(len(recs), 1),
                     "input_tokens": sum(r.get("usage", {}).get("input_tokens", 0) for r in recs),
                     "output_tokens": sum(r.get("usage", {}).get("output_tokens", 0) for r in recs)})
    if rows:
        md += ["## Coverage", "", _table(pd.DataFrame(rows).set_index("source"), "{:.1f}"), ""]

    # 0. against the Zenodo ground truth (whole pages, human-corrected lines)
    zen_rows = []
    for page in pages:
        if not page.get("zenodo_xml"):
            continue
        from ocr.pagexml import parse_page

        gt_lines = [ln.text for ln in parse_page(Path(page["zenodo_xml"]))[1]]
        texts = {m: r["text"] for m in exp.models() if (r := exp.transcript(m, page["page_id"]))}
        nzz_txt = Path(page["pdf"]).with_suffix(".txt")
        if texts and nzz_txt.exists():  # NZZ only on pages a model covers, so all sources share the pages
            texts[NZZ] = nzz_txt.read_text(encoding="utf-8", errors="replace")
        for s, t in texts.items():
            zen_rows.append({"page_id": page["page_id"], "decade": page["year"] // 10 * 10, "source": s,
                             **score_page_against_lines(gt_lines, t)})
    if zen_rows:
        z = pd.DataFrame(zen_rows)
        z.to_csv(exp.root / "zenodo_scores.csv", index=False)
        summary = z.groupby("source")[["recall_cer", "precision_cer"]].mean().sort_values("recall_cer")
        summary["pages"] = z.groupby("source")["page_id"].nunique()
        md += ["## 0. Error rates against the Zenodo ground truth (whole pages, lower is better)", "",
               "Human-corrected transcription (Ströbel & Clematide 2019). `recall_cer`: every GT line matched in "
               "the source (missing/misread text, the main number); `precision_cer`: every source line matched "
               "in the GT (invented text; also counts text the GT does not cover, e.g. pages cut at the right).",
               "", _table(summary), "", "recall_cer per decade:", "",
               _table(z.pivot_table(index="decade", columns="source", values="recall_cer", aggfunc="mean")), ""]

    # 1. against gold; a tile used as few-shot example would be scored against its own answer
    fewshot = {r.get("fewshot_tile") for m in exp.models() for p in pages
               if (r := exp.transcript(m, p["page_id"])) and r.get("fewshot_tile")}
    gold_rows, agree_rows = [], []
    for page in pages:
        src = exp.sources(page, reference=args.reference)
        for k, tile_id in enumerate(exp.tile_ids(page)):
            texts = {s: v[k] for s, v in src.items()}
            gold = exp.gold(tile_id) if tile_id not in fewshot else None
            if gold:
                for s, t in texts.items():
                    gold_rows.append({"tile_id": tile_id, "decade": page["year"] // 10 * 10, "source": s,
                                      **score_against_gold(gold, t)})
            if len(texts) > 1 and max(map(len, texts.values())) >= MIN_TILE_CHARS:
                for (a, b), c in agreement(texts).items():
                    agree_rows.append({"a": a, "b": b, "cer": c})
    md += ["## 1. Error rates against hand-corrected gold (lower is better)", ""]
    if gold_rows:
        g = pd.DataFrame(gold_rows)
        g.to_csv(exp.root / "gold_scores.csv", index=False)
        n_tiles = g["tile_id"].nunique()
        summary = g.groupby("source")[["cer", "wer", "recall_cer", "precision_cer"]].mean().sort_values("cer")
        summary["tiles"] = g.groupby("source")["tile_id"].nunique()
        excluded = f" (excluded as few-shot example: {', '.join(sorted(fewshot))})" if fewshot else ""
        md += [f"{n_tiles} gold tiles{excluded}. `cer`/`wer` compare in order; `recall_cer` = missed/misread gold text, "
               "`precision_cer` = invented or duplicated text (both ignore reading order).", "",
               _table(summary), "", "CER per decade:", "",
               _table(g.pivot_table(index="decade", columns="source", values="cer", aggfunc="mean")), ""]
    else:
        md += ["No gold tiles yet - run `gold`, correct the drafts and save them as `<tile>.txt`.", ""]

    # 2. judge
    md += ["## 2. LLM judge (image + anonymised candidates)", ""]
    judge_files = sorted(exp.judge_dir.glob("*.jsonl")) if exp.judge_dir.exists() else []
    for jf in judge_files:
        recs = [json.loads(line) for line in jf.open(encoding="utf-8")]
        rows = []
        for r in recs:
            if not r["rank"]:
                continue
            best = min(r["rank"].values())
            for s, rank in r["rank"].items():
                rows.append({"source": s, "rank": rank, "score": r["score"].get(s), "best": rank == best,
                             "decade": r["year"] // 10 * 10})
        if not rows:
            continue
        j = pd.DataFrame(rows)
        summary = j.groupby("source").agg(mean_rank=("rank", "mean"), mean_score=("score", "mean"),
                                          best_share=("best", "mean"), tiles=("rank", "size")).sort_values("mean_rank")
        unparsed = sum(1 for r in recs for rd in r["rounds"] if not rd["ranking"])
        md += [f"### Judge `{jf.stem}`", "",
               f"{len(recs)} tiles; rank 1 = best; score 0-10; `best_share` = share of tiles where the source "
               f"ranked first (ties count for all). Unparsable judge answers: {unparsed}.", "",
               _table(summary), "", "Mean rank per decade:", "",
               _table(j.pivot_table(index="decade", columns="source", values="rank", aggfunc="mean")), ""]
        if jf.stem in exp.models():
            md += ["Note: the judge is also one of the transcribers and may prefer its own output; "
                   "cross-check with a second judge or the gold numbers.", ""]
    if not judge_files:
        md += ["No judge run yet.", ""]

    # 3. agreement
    md += ["## 3. Pairwise disagreement (CER between sources; not a quality measure)", ""]
    if agree_rows:
        a = pd.DataFrame(agree_rows).groupby(["a", "b"])["cer"].mean().unstack()
        md += [_table(a), ""]

    report = "\n".join(md)
    (exp.root / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwrote {exp.root / 'report.md'}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="default", help="experiment name (folder under data/gt_experiment)")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--reference", help="model folder used to place the NZZ OCR lines on tiles (default: first)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def api_opts(p):
        p.add_argument("--effort", default="medium", help="Claude effort: low|medium|high|xhigh|max")
        p.add_argument("--base-url", help="custom OpenAI-compatible endpoint")
        p.add_argument("--workers", type=int, default=4, help="parallel API requests")

    t = sub.add_parser("transcribe")
    t.add_argument("--models", nargs="+", default=["anthropic:claude-opus-5-5"])
    t.add_argument("--scans", type=Path, default=SCANS_DIR)
    t.add_argument("--per-year", type=int, default=1)
    t.add_argument("--years", type=int, nargs="*")
    t.add_argument("--limit", type=int, help="random subset of the sampled pages (first runs: small!)")
    t.add_argument("--tiles", type=int, default=4, help="horizontal bands per page (new pages only)")
    t.add_argument("--max-tokens", type=int, default=16000)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--prompt", choices=sorted(PROMPTS), default="diplomatic")
    t.add_argument("--fewshot", metavar="TILE_ID", help="finished gold tile shown as worked example")
    t.add_argument("--repetition-penalty", type=float, help="local models only (default 1.05; 1.0 = off)")
    t.add_argument("--redo-loops", action="store_true",
                   help="also redo finished pages whose transcript contains a repetition loop or foreign script")
    t.add_argument("--name", help="source folder name, to keep prompt/setting variants apart")
    t.add_argument("--only-gold", action="store_true", help="only pages that have gold tiles (variant tests)")
    t.add_argument("--zenodo", type=Path, nargs="?", const=ZENODO_GT,
                   help="select the pages with Zenodo ground truth (default dir: %(const)s)")
    api_opts(t)

    g = sub.add_parser("gold")
    g.add_argument("--n", type=int, default=15, help="number of gold tiles to prepare")
    g.add_argument("--draft-from", help="source to pre-fill drafts from: a model folder, 'nzz' or 'empty'")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--decades", type=int, nargs="*", help="only these decades, e.g. 1800 1810")

    j = sub.add_parser("judge")
    j.add_argument("--judge", default="anthropic:claude-opus-5-5")
    j.add_argument("--orders", type=int, default=2, help="shuffled rounds per tile (cancels position bias)")
    j.add_argument("--sources", nargs="*", help="only these sources (default: all models + nzz)")
    api_opts(j)

    pp = sub.add_parser("postprocess")
    pp.add_argument("--source", required=True, help="transcript folder to correct")
    pp.add_argument("--name", help="output folder (default: <source>_post)")
    pp.add_argument("--scans", type=Path, default=SCANS_DIR)
    pp.add_argument("--lexicon", type=Path, default=ROOT / "nzz_lexicon.json", help="cached word frequencies")
    pp.add_argument("--ratio", type=float, default=2.0, help="OCR word must be this much more frequent")
    pp.add_argument("--min-count", type=int, default=3, help="and occur at least this often in the corpus")
    pp.add_argument("--no-ocr", action="store_true", help="only the spacing rules, no OCR vote")

    sub.add_parser("report")
    args = ap.parse_args(argv)
    exp = Experiment(args.root / args.exp)
    {"transcribe": cmd_transcribe, "gold": cmd_gold, "judge": cmd_judge, "postprocess": cmd_postprocess, "report": cmd_report}[args.cmd](exp, args)


if __name__ == "__main__":
    main()
