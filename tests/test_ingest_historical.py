import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ingest_historical import chunk_page, clean_ocr_text, page_title  # noqa: E402


def _rec(text, **kw):
    return {"page_id": "nzz_17800122_01", "file": "1780-01-22_01-00001", "date": "1780-01-22", "year": 1780,
            "page_nr": "1", "pdf": "NZZ/1780/1780-01-22_01-00001.pdf",
            "engine": "tesseract:psm=3,lang=german_print,cols=1@norm", "text": text, **kw}


def test_clean_ocr_text_fraktur_and_line_breaks():
    assert clean_ocr_text("daß die Einwoh⸗\nner der Inſel\n\nzuruͤck") == "daß die Einwohner der Insel zurück"
    assert clean_ocr_text("ſeyn Theil  bey") == "seyn Theil bey"  # alte Schreibung bleibt


def test_page_title():
    assert page_title(_rec("")) == "Zürcher Zeitung, 22. Januar 1780, Seite 1"


def test_chunk_page_provenance_and_ids():
    words = " ".join(f"wort{i}" for i in range(1700))
    chunks = chunk_page(_rec(words), "run1", size=1000, overlap=250)
    assert [c["chunk_id"] for c in chunks] == ["hist-1780-01-22_01-00001-0", "hist-1780-01-22_01-00001-1"]
    c = chunks[1]
    assert c["corpus"] == "historical" and c["ingest_run"] == "run1" and c["article_id"] == "1780-01-22_01-00001"
    assert c["page_id"] == "nzz_17800122_01" and c["file"] == "1780-01-22_01-00001"
    assert c["ocr_engine"].startswith("tesseract") and c["pdf"].endswith(".pdf") and c["year"] == 1780
    assert c["published_date"] == "1780-01-22"
    assert c["chunk_text"].startswith("Zürcher Zeitung, 22. Januar 1780, Seite 1. wort750 ")
    assert chunks[1]["chunk_text"].endswith("wort1699")


def test_chunk_page_skips_near_empty_pages():
    assert chunk_page(_rec("— . , Zuͤrcher"), "run1") == []


def test_two_issues_on_one_day_get_distinct_ids():
    words = " ".join(f"wort{i}" for i in range(100))
    a = chunk_page(_rec(words, file="1784-05-05_01-00001", page_id="nzz_17840505_01"), "r")
    b = chunk_page(_rec(words, file="1784-05-05_02-00001", page_id="nzz_17840505_01"), "r")
    assert a[0]["chunk_id"] != b[0]["chunk_id"] and a[0]["article_id"] != b[0]["article_id"]
