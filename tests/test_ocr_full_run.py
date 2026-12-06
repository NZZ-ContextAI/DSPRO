import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ocr_full_run import jobs, page_id  # noqa: E402

FIELDS = ["datum", "ausgabe_nr", "seite", "ocr_zeichen", "pdf"]


def _scans(tmp_path, rows):
    for r in rows:
        (tmp_path / r["pdf"]).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / r["pdf"]).write_bytes(b"%PDF")
    with (tmp_path / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def _row(day, page, year=1780):
    return {"datum": f"{year}-01-{day:02d}", "ausgabe_nr": "01", "seite": str(page), "ocr_zeichen": "100",
            "pdf": f"{year}/{year}-01-{day:02d}_01-{page:05d}.pdf"}


def test_jobs_skip_done_missing_and_other_years(tmp_path):
    scans, out = tmp_path / "scans", tmp_path / "out"
    scans.mkdir()
    _scans(scans, [_row(12, 1), _row(12, 2), _row(15, 1, 1781)])
    with (scans / "index.csv").open("a", encoding="utf-8") as f:  # listed, but no PDF
        f.write("1780-01-19,01,1,100,1780/1780-01-19_01-00001.pdf\n")
    (out / "1780").mkdir(parents=True)
    (out / "1780" / "1780-01-12_01-00001.json").write_text("{}")

    total, todo = jobs(scans, out, 4)
    assert total == 3
    assert [Path(j[1]).stem for j in todo] == ["1780-01-12_01-00002", "1781-01-15_01-00001"]
    assert todo[1][2] == str(out / "1781" / "1781-01-15_01-00001.json")

    total, todo = jobs(scans, out, 4, years={1781})
    assert (total, len(todo)) == (1, 1)


def test_page_id_from_index_columns_not_file_name():
    assert page_id({"datum": "1780-05-03", "seite": "1", "pdf": "x/nzz_17800503_0_0_1.pdf"}) == "nzz_17800503_01"
