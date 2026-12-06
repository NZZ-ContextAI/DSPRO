"""OCR of all huGO scans (data/nzz_scans) with the engine chosen in the benchmark.

Every page goes through exactly the steps the benchmark measured: the scan embedded in the PDF,
cut into ``--tiles`` horizontal bands at the emptiest rows, saved as grey JPEG (q92) and read back,
then the engine per band. Output per page, under ``<out>/<engine name>/<year>/``:

    <page id>.json   metadata from index.csv, engine spec + settings, text per band, seconds
    <page id>.txt    the page text (bands joined by newlines)

The run is resumable (pages with a .json are skipped) and runs ``--workers`` processes in
parallel. Failed pages go to ``errors.jsonl`` and are retried on the next run. With ``--mlflow``,
progress (pages done/failed, seconds per page, pages per hour, ETA) is logged to the experiment
``ocr`` (tag ``stage=full_run``), view it with ``make mlflow``.

    export TESSDATA_PREFIX=models/tessdata
    python scripts/ocr_full_run.py --scans data/nzz_scans --limit 20            # smoke test
    python scripts/ocr_full_run.py --scans data/nzz_scans --mlflow             # everything, ~2.5 h on 24 cores
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr.pages import SCANS_DIR, load_index, load_page_image, split_rows  # noqa: E402

DEFAULT_ENGINE = "tesseract:lang=german_print,cols=1@norm"  # benchmark winner, see ocr/README.md

_engine = None


def _init(spec: str) -> None:
    global _engine
    from ocr.engines import make_engine

    _engine = make_engine(spec)


def as_benchmark_tile(tile):
    """Grey JPEG q92 round trip: the benchmark measured the engines on such tiles."""
    from PIL import Image

    buf = io.BytesIO()
    tile.convert("L").save(buf, format="JPEG", quality=92)
    buf.seek(0)
    return Image.open(buf).convert("L")


def page_id(row: dict) -> str:
    """Readable page id ``nzz_YYYYMMDD_PP`` from index.csv (as in ``historical/``).

    Not unique: on a few dates there are two issues (1784-05-05). The unique key is ``file``
    (the PDF name); some PDFs use another naming scheme (``nzz_17800503_0_0_1.pdf``), so the id
    is built from the index columns, not parsed from the name.
    """
    return f"nzz_{row['datum'].replace('-', '')}_{int(row['seite']):02d}"


def page_record(row: dict, pdf: Path, tiles: int) -> dict:
    t0 = time.time()
    bands = [as_benchmark_tile(t) for t in split_rows(load_page_image(pdf), tiles)]
    texts = _engine.transcribe_many(bands)
    return {"page_id": page_id(row), "file": pdf.stem, "date": row["datum"],
            "year": int(row["datum"][:4]), "issue_nr": row["ausgabe_nr"], "page_nr": row["seite"],
            "pdf": row["pdf"], "nzz_ocr_chars": int(row["ocr_zeichen"] or 0),
            "engine": _engine.spec, "settings": _engine.settings(), "tiles": len(bands),
            "seconds": round(time.time() - t0, 1), "tile_texts": texts, "text": "\n".join(texts)}


def _work(job: tuple) -> tuple:
    row, pdf, out, tiles = job
    try:
        rec = page_record(row, Path(pdf), tiles)
    except Exception as e:  # noqa: BLE001 - logged, retried on the next run
        return pdf, None, f"{type(e).__name__}: {e}"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    out.with_suffix(".txt").write_text(rec["text"] + "\n", encoding="utf-8")
    tmp.replace(out)  # the .json appears last: a page with a .json is complete
    return pdf, rec["seconds"], None


def jobs(scans: Path, out_dir: Path, tiles: int, years=None) -> tuple:
    """(all pages with a PDF, pages still to do) as job tuples, in index order."""
    todo, total = [], 0
    for row in load_index(scans):
        year = int(row["datum"][:4])
        pdf = scans / row["pdf"]
        if (years and year not in years) or not pdf.exists():
            continue
        total += 1
        out = out_dir / str(year) / f"{pdf.stem}.json"
        if not out.exists():
            todo.append((row, str(pdf), str(out), tiles))
    return total, todo


class Progress:
    """Console line + optional MLflow metrics every ``every`` pages."""

    def __init__(self, uri, spec: str, args, total: int, todo: int, every: int = 20):
        self.t0, self.done, self.failed, self.secs, self.todo, self.every = time.time(), 0, 0, [], todo, every
        self.mlflow = None
        if uri:
            import mlflow

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment("ocr")
            mlflow.start_run(run_name=f"full-run-{Path(args.out).name}")
            mlflow.set_tags({"stage": "full_run"})
            mlflow.log_params({"engine": spec, "workers": args.workers, "tiles": args.tiles,
                               "pages_total": total, "pages_todo": todo, "scans": str(args.scans)})
            self.mlflow = mlflow

    def page(self, seconds, error) -> None:
        if error:
            self.failed += 1
        else:
            self.done += 1
            self.secs.append(seconds)
        n = self.done + self.failed
        if n % self.every and n != self.todo:
            return
        hours = (time.time() - self.t0) / 3600
        rate = n / max(hours, 1e-9)
        eta = (self.todo - n) / max(rate, 1e-9)
        recent = sorted(self.secs[-200:])
        median = recent[len(recent) // 2] if recent else 0.0
        print(f"\r{n}/{self.todo} pages, {self.failed} failed, {rate:.0f} pages/h, ETA {eta:.1f} h   ",
              end="", flush=True)
        if self.mlflow:
            self.mlflow.log_metrics({"pages_done": self.done, "pages_failed": self.failed,
                                     "seconds_per_page": median, "pages_per_hour": rate, "eta_hours": eta}, step=n)

    def end(self) -> None:
        print()
        if self.mlflow:
            self.mlflow.end_run()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", type=Path, default=SCANS_DIR, help="folder with index.csv and the PDFs")
    ap.add_argument("--out", type=Path, default=Path("data/ocr_full"))
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--tiles", type=int, default=4, help="horizontal bands per page (benchmark: 4)")
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 4, 1),
                    help="parallel Tesseract processes (default: cores - 4; 20 on 24 cores ~ 6400 pages/h)")
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--limit", type=int, help="only the first N pages still to do (smoke test)")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    args = ap.parse_args(argv)

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one core per Tesseract process, parallel via workers
    from ocr.engines import make_engine

    name = make_engine(args.engine).name
    out_dir = args.out / name
    total, todo = jobs(args.scans, out_dir, args.tiles, set(args.years or []))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{args.engine} -> {out_dir}: {len(todo)} of {total} pages to do, {args.workers} workers")
    if not todo:
        return
    progress = Progress(args.mlflow_uri if args.mlflow else None, args.engine, args, total, len(todo))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with mp.Pool(args.workers, initializer=_init, initargs=(args.engine,)) as pool:
            for pdf, seconds, error in pool.imap_unordered(_work, todo, chunksize=1):
                if error:
                    with (out_dir / "errors.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"pdf": pdf, "error": error}, ensure_ascii=False) + "\n")
                progress.page(seconds, error)
    finally:
        progress.end()
    print(f"{progress.done} pages written, {progress.failed} failed (see {out_dir / 'errors.jsonl'})")


if __name__ == "__main__":
    main()
