"""Schema- und Abdeckungs-Checks für das historische Query-Set (data/eval/ground_truth_historical.jsonl).

Die Datei ist gitignored (Datenübergabe-Bedingungen) und wird über den Team-Drive geteilt.
Fehlt sie lokal, wird das ganze Modul übersprungen.
"""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "data" / "eval" / "ground_truth_historical.jsonl"
SILVER_PAGES_DIR = ROOT / "data" / "ground_truth" / "silver_v1" / "pages"

REQUIRED_KEYS = {"query", "relevant_article_ids", "expected_answer"}
ID_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{5}$")
MIN_QUERIES = 50
MIN_PER_DECADE = 10
DECADES = (1780, 1790, 1800, 1810)

if not QUERIES_PATH.exists():
    pytest.skip(f"{QUERIES_PATH.relative_to(ROOT)} fehlt (nur lokal, via Team-Drive)", allow_module_level=True)


def _decade(article_id: str) -> int:
    """Jahrzehnt aus der Seiten-ID (``YYYY-MM-DD_NN-NNNNN``)."""
    return int(article_id[:4]) // 10 * 10


@pytest.fixture(scope="module")
def raw_lines() -> list[tuple[int, str]]:
    """Nicht-leere Zeilen der JSONL-Datei mit Zeilennummer."""
    with QUERIES_PATH.open(encoding="utf-8") as f:
        return [(i, line) for i, line in enumerate(f, start=1) if line.strip()]


@pytest.fixture(scope="module")
def rows(raw_lines) -> list[dict]:
    """Geparste Queries (setzt gültiges JSON voraus)."""
    return [json.loads(line) for _, line in raw_lines]


def test_every_line_is_valid_json_with_required_keys(raw_lines):
    for lineno, line in raw_lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            pytest.fail(f"Zeile {lineno}: kein gültiges JSON ({exc})")
        assert isinstance(row, dict), f"Zeile {lineno}: kein JSON-Objekt"
        missing = REQUIRED_KEYS - row.keys()
        assert not missing, f"Zeile {lineno}: fehlende Keys {sorted(missing)}"
        assert isinstance(row["query"], str) and row["query"].strip(), f"Zeile {lineno}: leere query"
        assert isinstance(row["expected_answer"], str) and row["expected_answer"].strip(), (
            f"Zeile {lineno}: leere expected_answer"
        )
        ids = row["relevant_article_ids"]
        assert isinstance(ids, list) and ids, f"Zeile {lineno}: relevant_article_ids muss nicht-leere Liste sein"


def test_article_ids_match_scan_file_stem_convention(rows):
    bad = [(i, aid) for i, r in enumerate(rows, start=1) for aid in r["relevant_article_ids"]
           if not isinstance(aid, str) or not ID_PATTERN.match(aid)]
    assert not bad, f"IDs ausserhalb der Konvention YYYY-MM-DD_NN-NNNNN: {bad}"


def test_at_least_min_queries(rows):
    assert len(rows) >= MIN_QUERIES, f"nur {len(rows)} Queries, erwartet >= {MIN_QUERIES}"


def test_no_duplicate_queries(rows):
    counts = Counter(r["query"].strip().casefold() for r in rows)
    dupes = [q for q, n in counts.items() if n > 1]
    assert not dupes, f"doppelte Queries: {dupes}"


def test_no_duplicate_ids_within_query(rows):
    for i, r in enumerate(rows, start=1):
        ids = r["relevant_article_ids"]
        assert len(ids) == len(set(ids)), f"Query {i}: doppelte relevant_article_ids"


def test_at_least_min_queries_per_decade(rows):
    # eine Query zählt für jedes Jahrzehnt, in dem eine ihrer relevanten Seiten liegt
    per_decade = Counter(d for r in rows for d in {_decade(a) for a in r["relevant_article_ids"]})
    short = {d: per_decade.get(d, 0) for d in DECADES if per_decade.get(d, 0) < MIN_PER_DECADE}
    assert not short, f"zu wenige Queries pro Jahrzehnt (min. {MIN_PER_DECADE}): {short}"


def test_every_id_has_a_silver_page(rows):
    if not SILVER_PAGES_DIR.is_dir():
        pytest.skip(f"{SILVER_PAGES_DIR.relative_to(ROOT)} fehlt")
    available = {p.stem for p in SILVER_PAGES_DIR.iterdir() if p.is_file()}
    missing = sorted({a for r in rows for a in r["relevant_article_ids"]} - available)
    assert not missing, f"IDs ohne Datei in {SILVER_PAGES_DIR.relative_to(ROOT)}: {missing}"
