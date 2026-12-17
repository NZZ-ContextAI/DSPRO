"""Historischen Bestand (Zürcher Zeitung 1780–1815) in ChromaDB laden.

Quelle ist die OCR aller huGO-Scans (``scripts/ocr_full_run.py``: eine .json pro Seite unter
``HISTORICAL_OCR_DIR/<Jahr>/``). Die OCR liefert Seiten, keine Artikel: Einheit ist deshalb die
Seite. Eindeutiger Schlüssel ist die Scan-Datei (``file``, z. B. ``1784-05-05_02-00001``), denn
die lesbare Seiten-ID (``nzz_17840505_01``) kommt an Tagen mit zwei Ausgaben doppelt vor.

Rückverfolgbarkeit:
* eigene Collection ``chunks_historical``: der moderne Bestand (``chunks``) wird nie berührt;
* IDs ``hist-<file>-<n>``: können nicht mit modernen IDs (``<media_id>-<n>``) kollidieren;
* jeder Chunk trägt ``corpus="historical"``, ``file``, ``page_id``, ``pdf``, ``ocr_engine`` und
  ``ingest_run`` (Lauf-ID, auch in MLflow). ``--delete-run <id>`` entfernt genau einen Lauf.

    python src/ingest_historical.py --limit 50 --dry-run   # nur zählen
    python src/ingest_historical.py --backup               # alles, vorher Kopie von data/chroma
    python src/ingest_historical.py --source nzz           # Vergleichsindex mit der alten NZZ-OCR (#39)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

from config import (CHROMA_COLLECTION, CHROMA_COLLECTION_HISTORICAL, CHROMA_COLLECTION_HISTORICAL_NZZ,
                    CHROMA_PATH, EMBEDDING_MODEL, HISTORICAL_CHUNK_OVERLAP, HISTORICAL_CHUNK_SIZE,
                    HISTORICAL_OCR_DIR, MLFLOW_TRACKING_URI, SCANS_DIR)

CORPUS = "historical"
# Textquelle -> Collection. "tesseract" ist der Produktivindex, "nzz" nur zum Vergleich (#39).
COLLECTIONS = {"tesseract": CHROMA_COLLECTION_HISTORICAL, "nzz": CHROMA_COLLECTION_HISTORICAL_NZZ}
NZZ_ENGINE = "nzz-ocr (huGO)"
MIN_PAGE_CHARS = 200  # leere Seiten, Beilagen mit nur Ornamenten

_MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
           "Oktober", "November", "Dezember"]
# Fraktur-Zeichen auf heutige Zeichen: langes s, Doppelbindestrich, übergeschriebenes e (aͤ = ä)
_CHARS = str.maketrans({"ſ": "s", "⸗": "-", "⹀": "-", "¬": "-"})
_UMLAUT_E = re.compile(r"([aouAOU])ͤ")
_HYPHEN_BREAK = re.compile(r"(\w)[-=]\s*\n\s*(\w)")


def clean_ocr_text(text: str) -> str:
    """OCR-Seitentext für Suche und Embedding: Fraktur-Zeichen, Worttrennung am Zeilenende, Leerraum.

    Die historische Rechtschreibung bleibt (seyn, Theil): sie ist Teil der Quelle.
    """
    text = _UMLAUT_E.sub(lambda m: unicodedata.normalize("NFC", m.group(1) + "̈"), text)
    text = unicodedata.normalize("NFC", text).translate(_CHARS)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def page_title(rec: dict) -> str:
    y, m, d = rec["date"].split("-")
    return f"Zürcher Zeitung, {int(d)}. {_MONTHS[int(m) - 1]} {y}, Seite {int(rec['page_nr'])}"


def chunk_page(rec: dict, run_id: str, size: int = HISTORICAL_CHUNK_SIZE,
               overlap: int = HISTORICAL_CHUNK_OVERLAP) -> list:
    """Chunks einer Seite (Wortfenster wie beim modernen Bestand) mit Herkunfts-Metadaten."""
    words = clean_ocr_text(rec["text"]).split()
    if sum(len(w) for w in words) < MIN_PAGE_CHARS:
        return []
    title = page_title(rec)
    chunks = []
    for index, start in enumerate(range(0, len(words), size - overlap)):
        chunks.append({
            "chunk_id":       f"hist-{rec['file']}-{index}",
            "chunk_text":     f"{title}. " + " ".join(words[start:start + size]),
            "corpus":         CORPUS,
            "article_id":     rec["file"],
            "chunk_index":    index,
            "title":          title,
            "category":       "",
            "author":         "",
            "published_date": rec["date"],
            "page_id":        rec["page_id"],
            "file":           rec["file"],
            "year":           int(rec["year"]),
            "pdf":            rec["pdf"],
            "ocr_engine":     rec["engine"],
            "ingest_run":     run_id,
        })
        if start + size >= len(words):
            break
    return chunks


def load_pages(ocr_dir: Path, years=None, limit: int = None) -> list:
    paths = sorted(p for p in Path(ocr_dir).glob("*/*.json")
                   if not years or int(p.parent.name) in years)
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths[:limit]]


def backup_chroma(path: str = CHROMA_PATH) -> Path:
    dest = Path(f"{path}_backup_{time.strftime('%Y%m%d-%H%M%S')}")
    print(f"Backup {path} -> {dest} ...")
    shutil.copytree(path, dest)
    return dest


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                              cwd=os.path.dirname(__file__)).stdout.strip()
    except OSError:
        return ""


def _log_mlflow(run_id: str, params: dict, metrics: dict) -> None:
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("ingest")
        with mlflow.start_run(run_name=f"historical-{run_id}"):
            mlflow.set_tags({"corpus": CORPUS, "ingest_run": run_id})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
    except Exception as exc:  # noqa: BLE001 - der Import ist wichtiger als das Logging
        print(f"[mlflow] nicht geloggt: {exc}")


def load_nzz_pages(scans: Path, years=None, limit: int = None) -> list:
    """Dieselben Seiten mit der OCR, die die NZZ neben jedes PDF gelegt hat (gleiche Felder wie load_pages)."""
    import csv

    with (Path(scans) / "index.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not years or int(r["datum"][:4]) in years]
    pages = []
    for r in sorted(rows, key=lambda r: r["pdf"])[:limit]:
        txt = (Path(scans) / r["pdf"]).with_suffix(".txt")
        if not txt.exists():
            continue
        pages.append({"page_id": f"nzz_{r['datum'].replace('-', '')}_{int(r['seite']):02d}",
                      "file": Path(r["pdf"]).stem, "date": r["datum"], "year": int(r["datum"][:4]),
                      "page_nr": r["seite"], "pdf": r["pdf"], "engine": NZZ_ENGINE,
                      "text": txt.read_text(encoding="utf-8", errors="replace")})
    return pages


def historical_collection(name: str = CHROMA_COLLECTION_HISTORICAL):
    from embed import get_chroma_collection

    assert name != CHROMA_COLLECTION, "historisch und modern brauchen eigene Collections"
    return get_chroma_collection(CHROMA_PATH, name)


def ingest(ocr_dir: Path, years=None, limit: int = None, reset: bool = False, backup: bool = False,
           dry_run: bool = False, source: str = "tesseract", scans: Path = Path(SCANS_DIR)) -> str:
    run_id = time.strftime("%Y%m%d-%H%M%S")
    name = COLLECTIONS[source]
    pages = load_nzz_pages(scans, years, limit) if source == "nzz" else load_pages(ocr_dir, years, limit)
    if not pages:
        raise SystemExit(f"Keine Seiten für Quelle {source} gefunden")
    chunks = [c for rec in pages for c in chunk_page(rec, run_id)]
    engines = sorted({rec["engine"] for rec in pages})
    print(f"Seiten: {len(pages):,}  ->  Chunks: {len(chunks):,}  (OCR: {', '.join(engines)})  "
          f"-> {name}  Lauf: {run_id}")
    if dry_run or not chunks:
        return run_id

    import chromadb

    from embed import embed_chunks, load_model, upload_to_chroma

    if backup:
        backup_chroma()
    if reset:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
            print(f"Collection {name} geleert (andere Collections unberührt).")

    df = pd.DataFrame(chunks)
    collection = historical_collection(name)
    t0 = time.time()
    embeddings = embed_chunks(load_model(EMBEDDING_MODEL), df["chunk_text"].tolist())
    upload_to_chroma(collection, df, embeddings, extra_meta=["page_id", "file", "year", "pdf", "ocr_engine", "ingest_run"])
    _log_mlflow(run_id, {"source": source, "ocr_dir": str(scans if source == "nzz" else ocr_dir),
                         "ocr_engine": ", ".join(engines), "embedding_model": EMBEDDING_MODEL,
                         "collection": name, "chunk_size": HISTORICAL_CHUNK_SIZE,
                         "chunk_overlap": HISTORICAL_CHUNK_OVERLAP, "git_commit": _git_commit(), "reset": reset},
                {"pages": len(pages), "chunks": len(chunks), "collection_count": collection.count(),
                 "seconds": time.time() - t0})
    print(f"\n✓ Lauf {run_id}: {len(chunks):,} Chunks — {collection.count():,} in {name}")
    return run_id


def delete_run(run_id: str, source: str = "tesseract") -> None:
    from embed import clear_bm25_cache

    collection = historical_collection(COLLECTIONS[source])
    before = collection.count()
    collection.delete(where={"ingest_run": run_id})
    clear_bm25_cache(collection)
    print(f"Lauf {run_id} entfernt: {before - collection.count():,} Chunks gelöscht.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Historische Seiten (OCR) indexieren.")
    parser.add_argument("--source", choices=list(COLLECTIONS), default="tesseract",
                        help="tesseract: unsere OCR (Produktivindex); nzz: alte NZZ-OCR (Vergleichsindex, #39)")
    parser.add_argument("--ocr-dir", type=Path, default=Path(HISTORICAL_OCR_DIR))
    parser.add_argument("--scans", type=Path, default=Path(SCANS_DIR), help="für --source nzz")
    parser.add_argument("--years", type=int, nargs="*", help="nur diese Jahre")
    parser.add_argument("--limit", type=int, help="nur die ersten N Seiten (Test)")
    parser.add_argument("--reset", action="store_true", help="Collection der Quelle vorher leeren")
    parser.add_argument("--backup", action="store_true", help="data/chroma vorher kopieren")
    parser.add_argument("--dry-run", action="store_true", help="nur Seiten und Chunks zählen")
    parser.add_argument("--delete-run", metavar="RUN_ID", help="Chunks eines Laufs wieder entfernen")
    args = parser.parse_args()
    if args.delete_run:
        delete_run(args.delete_run, args.source)
        sys.exit()
    ingest(args.ocr_dir, set(args.years or []), args.limit, args.reset, args.backup, args.dry_run,
           args.source, args.scans)
