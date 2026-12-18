"""GET /scans/{file}: opens the page scan of a historical source (#42)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import api.main as main  # noqa: E402


class FakeCollection:
    pdfs = {"hist-1798-03-07_01-00001-0": "1798/ok.pdf", "hist-evil-0": "../secret.pdf", "hist-gone-0": "1798/gone.pdf"}

    docs = {"hist-1798-03-07_01-00001-2": "Zürcher Zeitung, 7. März 1798, Seite 1. text"}

    def get(self, ids, include):
        if include == ["documents"]:
            return {"documents": [self.docs[i] for i in ids if i in self.docs]}
        return {"metadatas": [{"pdf": self.pdfs[i]} for i in ids if i in self.pdfs]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "scans" / "1798").mkdir(parents=True)
    (tmp_path / "scans" / "1798" / "ok.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "secret.pdf").write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(main, "SCANS_DIR", str(tmp_path / "scans"))
    monkeypatch.setitem(main._state, "corpora", {"historical": (FakeCollection(), None)})
    return TestClient(main.app)  # no context manager: the lifespan (models) must not start


def test_scan_is_served_inline(client):
    r = client.get("/scans/1798-03-07_01-00001")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")


@pytest.mark.parametrize("file", ["unknown", "evil", "gone"])
def test_unknown_outside_or_missing_is_404(client, file):
    assert client.get(f"/scans/{file}").status_code == 404


def test_only_historical_sources_have_a_scan():
    chunk = {"article_id": "x", "title": "t", "chunk_text": "c", "similarity_score": 0.9}
    urls = [main._build_sources([{**chunk, "corpus": c}])[0]["scan_url"] for c in ("historical", "modern")]
    assert urls == ["/scans/x", None]


def test_scan_url_names_the_chunk_of_the_card():
    chunk = {"article_id": "x", "title": "t", "chunk_text": "c", "similarity_score": 0.9,
             "corpus": "historical", "chunk_index": 3}
    assert main._build_sources([chunk])[0]["scan_url"] == "/scans/x?chunk=3"


@pytest.mark.parametrize("chunk", [2, 9])
def test_scan_without_a_match_falls_back_to_the_plain_pdf(client, monkeypatch, chunk):
    monkeypatch.setattr(main, "highlight", lambda path, text: None)
    r = client.get(f"/scans/1798-03-07_01-00001?chunk={chunk}")
    assert r.status_code == 200 and r.content == b"%PDF-1.4"


def test_scan_with_a_match_is_the_marked_pdf(client, monkeypatch):
    monkeypatch.setattr(main, "highlight", lambda path, text: b"%PDF-marked")
    r = client.get("/scans/1798-03-07_01-00001?chunk=2")
    assert r.status_code == 200 and r.content == b"%PDF-marked"
    assert r.headers["content-disposition"].startswith("inline")


def test_highlight_finds_the_passage_and_skips_unrelated_text():
    from scan_highlight import find_spans

    page = ("Nach Pariser Nachrichten sollen in Folge eines Cirkulars die Gebühren steigen "
            "Nach spätern Privatnachrichten aus Lüneburg war Hamburg endlich frey "
            "Der Marschall Davoust soll sich verpflichtet haben mit seinem Corps abzuziehen "
            "Der Kaufmann Balkema zu Embden wurde wegen Einführung Englischer Waaren verurtheilt").split()
    words = [(0, 0, 1, 1, w, 0, 0, i) for i, w in enumerate(page)]
    chunk = ("Zürcher Zeitung, 13. Mai 1814, Seite 3. Nach ſpätern Privatnachrichten aus Lüneburg war "
             "Hamburg endlich frey. Der Marschall Davoust soll sich verpflichtet haben, mit seinem Corps abzuziehen.")
    (lo, hi), = find_spans(chunk, words)
    assert (lo, hi) == (page.index("spätern") - 1, page.index("abzuziehen"))  # "Nach spätern …"
    assert find_spans("ganz anderer Text ohne jeden Bezug zur Seite", words) == []


def test_source_numbers_match_the_context_even_for_low_scores():
    from generate import _build_context

    chunks = [{"article_id": a, "chunk_index": 0, "title": a, "chunk_text": "t", "similarity_score": s}
              for a, s in (("a", 0.8), ("b", 0.0), ("c", 0.6))]
    sources = main._build_sources(chunks, [c["article_id"] for c in chunks])
    context = _build_context(chunks)
    assert [s["article_id"] for s in sources] == ["a", "b", "c"]
    assert all(f"[{s['id']}] Artikel-ID: {s['article_id']}" in context for s in sources)
