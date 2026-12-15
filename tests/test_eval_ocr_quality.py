import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_ocr_quality import passages, scores, word_overlap  # noqa: E402
from ingest_historical import load_nzz_pages  # noqa: E402


def test_word_overlap_is_order_free_and_uses_index_cleaning():
    r = word_overlap("Die Insel Spanien bey Nacht", "Nacht bey Spanien Inſel die")
    assert r == {"word_recall": 1.0, "word_precision": 1.0, "word_f1": 1.0}
    r = word_overlap("a b c d", "a b x")
    assert (round(r["word_recall"], 2), round(r["word_precision"], 2)) == (0.5, 0.67)


def test_passages_skip_masthead_and_spread():
    text = " ".join(f"w{i}" for i in range(200))
    ps = passages(text, n=3, length=30, skip=40)
    assert len(ps) == 3 and all(len(p.split()) == 30 for p in ps)
    assert ps[0].split()[0] == "w72" and ps[2].split()[-1] == "w165"
    assert passages("zu kurz", n=3) == []


def test_scores_dedupe_chunks_of_one_page():
    assert scores(["a", "a", "b", "t"], "t") == {"hit_at_1": 0.0, "hit_at_5": 1.0, "mrr": 1 / 3}


def test_load_nzz_pages_reads_text_next_to_pdf(tmp_path):
    pdf = Path("NZZ/1784/1784-05-05_02-00001.pdf")
    (tmp_path / pdf.parent).mkdir(parents=True)
    (tmp_path / pdf.with_suffix(".txt")).write_text("Zürcher Zeitung", encoding="utf-8")
    with (tmp_path / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["datum", "seite", "pdf"])
        w.writeheader()
        w.writerow({"datum": "1784-05-05", "seite": "1", "pdf": str(pdf)})
        w.writerow({"datum": "1784-05-06", "seite": "1", "pdf": "NZZ/missing.pdf"})
    [p] = load_nzz_pages(tmp_path)
    assert (p["file"], p["page_id"], p["engine"], p["text"]) == ("1784-05-05_02-00001", "nzz_17840505_01",
                                                                 "nzz-ocr (huGO)", "Zürcher Zeitung")
