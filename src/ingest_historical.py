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

from config import (CHROMA_COLLECTION, CHROMA_COLLECTION_HISTORICAL, CHROMA_PATH, CHUNK_OVERLAP,
                    CHUNK_SIZE, EMBEDDING_MODEL, HISTORICAL_OCR_DIR, MLFLOW_TRACKING_URI)

CORPUS = "historical"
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


def chunk_page(rec: dict, run_id: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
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


def historical_collection():
    from embed import get_chroma_collection

    assert CHROMA_COLLECTION_HISTORICAL != CHROMA_COLLECTION, "historisch und modern brauchen eigene Collections"
    return get_chroma_collection(CHROMA_PATH, CHROMA_COLLECTION_HISTORICAL)


def ingest(ocr_dir: Path, years=None, limit: int = None, reset: bool = False, backup: bool = False,
           dry_run: bool = False) -> str:
    run_id = time.strftime("%Y%m%d-%H%M%S")
    pages = load_pages(ocr_dir, years, limit)
    if not pages:
        raise SystemExit(f"Keine OCR-Seiten unter {ocr_dir} (zuerst scripts/ocr_full_run.py laufen lassen)")
    chunks = [c for rec in pages for c in chunk_page(rec, run_id)]
    engines = sorted({rec["engine"] for rec in pages})
    print(f"Seiten: {len(pages):,}  ->  Chunks: {len(chunks):,}  (OCR: {', '.join(engines)})  Lauf: {run_id}")
    if dry_run or not chunks:
        return run_id

    import chromadb

    from embed import embed_chunks, load_model, upload_to_chroma

    if backup:
        backup_chroma()
    if reset:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        if CHROMA_COLLECTION_HISTORICAL in [c.name for c in client.list_collections()]:
            client.delete_collection(CHROMA_COLLECTION_HISTORICAL)
            print(f"Collection {CHROMA_COLLECTION_HISTORICAL} geleert (moderner Bestand unberührt).")

    df = pd.DataFrame(chunks)
    collection = historical_collection()
    t0 = time.time()
    embeddings = embed_chunks(load_model(EMBEDDING_MODEL), df["chunk_text"].tolist())
    upload_to_chroma(collection, df, embeddings, extra_meta=["page_id", "file", "year", "pdf", "ocr_engine", "ingest_run"])
    _log_mlflow(run_id, {"ocr_dir": str(ocr_dir), "ocr_engine": ", ".join(engines), "embedding_model": EMBEDDING_MODEL,
                         "collection": CHROMA_COLLECTION_HISTORICAL, "chunk_size": CHUNK_SIZE,
                         "chunk_overlap": CHUNK_OVERLAP, "git_commit": _git_commit(), "reset": reset},
                {"pages": len(pages), "chunks": len(chunks), "collection_count": collection.count(),
                 "seconds": time.time() - t0})
    print(f"\n✓ Lauf {run_id}: {len(chunks):,} Chunks — {collection.count():,} in {CHROMA_COLLECTION_HISTORICAL}")
    return run_id


def delete_run(run_id: str) -> None:
    collection = historical_collection()
    before = collection.count()
    collection.delete(where={"ingest_run": run_id})
    print(f"Lauf {run_id} entfernt: {before - collection.count():,} Chunks gelöscht.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Historische Seiten (OCR) indexieren.")
    parser.add_argument("--ocr-dir", type=Path, default=Path(HISTORICAL_OCR_DIR))
    parser.add_argument("--years", type=int, nargs="*", help="nur diese Jahre")
    parser.add_argument("--limit", type=int, help="nur die ersten N Seiten (Test)")
    parser.add_argument("--reset", action="store_true", help="historische Collection vorher leeren")
    parser.add_argument("--backup", action="store_true", help="data/chroma vorher kopieren")
    parser.add_argument("--dry-run", action="store_true", help="nur Seiten und Chunks zählen")
    parser.add_argument("--delete-run", metavar="RUN_ID", help="Chunks eines Laufs wieder entfernen")
    args = parser.parse_args()
    if args.delete_run:
        delete_run(args.delete_run)
        sys.exit()
    ingest(args.ocr_dir, set(args.years or []), args.limit, args.reset, args.backup, args.dry_run)
