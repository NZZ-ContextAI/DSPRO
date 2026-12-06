import importlib.util
import json
from pathlib import Path

from PIL import Image

from ocr.engines import Engine

spec = importlib.util.spec_from_file_location(
    "ocr_benchmark", Path(__file__).resolve().parents[1] / "scripts" / "ocr_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

GOLD = {"1785-01-01_01-00001_t0": "Zürich, den 12. Jenner.\nAus Paris wird gemeldet,",
        "1795-03-03_01-00002_t1": "daß der König abgereiset sey."}


class FakeEngine(Engine):
    spec = "fake"

    def transcribe(self, image):
        return "Zürich, den 12. Jenner.\nAus Paris wird gemeldet,"


def make_exp(tmp_path: Path) -> Path:
    exp = tmp_path / "exp"
    (exp / "tiles").mkdir(parents=True)
    (exp / "gold").mkdir()
    pages = [{"page_id": "1785-01-01_01-00001", "year": 1785, "tiles": 2},
             {"page_id": "1795-03-03_01-00002", "year": 1795, "tiles": 2},
             {"page_id": "1800-05-05_01-00001", "year": 1800, "tiles": 2}]
    (exp / "pages.json").write_text(json.dumps(pages), encoding="utf-8")
    for p in pages:
        for k in range(2):
            Image.new("L", (40, 20), 255).save(exp / "tiles" / f"{p['page_id']}_t{k}.jpg")
    for tile, text in GOLD.items():
        (exp / "gold" / f"{tile}.txt").write_text(text, encoding="utf-8")
    (exp / "gold" / "1800-05-05_01-00001_t0.draft.txt").write_text("not gold", encoding="utf-8")
    return exp


def test_run_writes_transcripts_for_gold_pages_and_resumes(tmp_path, monkeypatch):
    exp = make_exp(tmp_path)
    monkeypatch.setattr(bench, "make_engine", lambda s: FakeEngine())
    bench.main(["run", "--exp", str(exp), "--engines", "fake", "--only-gold"])
    out = exp / "transcripts" / "fake"
    assert sorted(p.name for p in out.glob("*.json")) == ["1785-01-01_01-00001.json", "1795-03-03_01-00002.json"]
    rec = json.loads((out / "1785-01-01_01-00001.json").read_text(encoding="utf-8"))
    assert len(rec["tile_texts"]) == 2 and rec["model"] == "fake" and rec["year"] == 1785

    calls = []
    monkeypatch.setattr(FakeEngine, "transcribe", lambda self, img: calls.append(1) or "")
    bench.main(["run", "--exp", str(exp), "--engines", "fake", "--only-gold"])
    assert calls == []  # everything was already done


def test_score_compares_sources_on_common_gold_tiles(tmp_path, monkeypatch):
    exp = make_exp(tmp_path)
    monkeypatch.setattr(bench, "make_engine", lambda s: FakeEngine())
    bench.main(["run", "--exp", str(exp), "--engines", "fake"])
    # a second source (e.g. a VLM) that only covers the first page
    vlm = exp / "transcripts" / "vlm"
    vlm.mkdir()
    (vlm / "1785-01-01_01-00001.json").write_text(json.dumps(
        {"tile_texts": [GOLD["1785-01-01_01-00001_t0"], ""], "seconds": 3.0}), encoding="utf-8")

    rows = bench.score_rows(exp)
    assert {(r["source"], r["tile"]) for r in rows} == {
        ("fake", "1785-01-01_01-00001_t0"), ("fake", "1795-03-03_01-00002_t1"), ("vlm", "1785-01-01_01-00001_t0")}
    summary, by_decade = bench.summarize(rows)
    assert list(summary["tiles"]) == [1, 1]  # only the tile both sources have
    assert summary.loc["vlm", "cer"] == 0.0 and summary.loc["fake", "cer"] == 0.0
    assert list(by_decade.index) == [1780]

    bench.main(["score", "--exp", str(exp)])
    assert (exp / "benchmark" / "summary.md").exists() and (exp / "benchmark" / "scores.csv").exists()


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = bench.bootstrap_ci([0.01, 0.02, 0.03, 0.10, 0.02])
    assert lo <= 0.036 <= hi
    assert bench.bootstrap_ci([0.05] * 10) == (0.05, 0.05)


def test_score_against_silver_reference_skips_reference_and_filters_sources(tmp_path, monkeypatch):
    exp = make_exp(tmp_path)
    monkeypatch.setattr(bench, "make_engine", lambda s: FakeEngine())
    bench.main(["run", "--exp", str(exp), "--engines", "fake"])
    silver = exp / "transcripts" / "vlm_post"
    silver.mkdir()
    for pid in ("1785-01-01_01-00001", "1795-03-03_01-00002"):
        loops = [{"tile": 1, "still_degenerate": True}] if pid.startswith("1795") else []
        (silver / f"{pid}.json").write_text(json.dumps(
            {"page_id": pid, "tile_texts": [GOLD["1785-01-01_01-00001_t0"], "Zürich. Ein langer zweiter Text."],
             "loops": loops}), encoding="utf-8")
    (exp / "transcripts" / "other_vlm").mkdir()  # filtered out by --sources

    rows = bench.score_rows(exp, reference="vlm_post", patterns=["fa*"])
    assert {r["source"] for r in rows} == {"fake"}
    # 1795 t1 is a degenerate tile in the reference and is left out
    assert sorted(r["tile"] for r in rows) == ["1785-01-01_01-00001_t0", "1785-01-01_01-00001_t1",
                                               "1795-03-03_01-00002_t0"]
    bench.main(["score", "--exp", str(exp), "--reference", "vlm_post", "--sources", "fake"])
    out = exp / "benchmark_vs_vlm_post"
    assert (out / "summary.csv").exists() and "CER per decade" not in (out / "summary.md").read_text()


def test_validate_compares_rankings(tmp_path):
    import pandas as pd

    for name, cers in {"silver": [0.10, 0.20, 0.30], "gold": [0.12, 0.35, 0.25]}.items():
        (tmp_path / name).mkdir()
        pd.DataFrame({"cer": cers}, index=pd.Index(["a", "b", "c"], name="source")).to_csv(
            tmp_path / name / "summary.csv")
    table, tau = bench.compare_rankings(*(pd.read_csv(tmp_path / n / "summary.csv", index_col=0)
                                          for n in ("silver", "gold")))
    assert list(table["rank_primary"]) == [1, 2, 3] and list(table["rank_check"]) == [1, 3, 2]
    assert tau == bench.kendall_tau(["a", "b", "c"], ["a", "c", "b"]) == 1 / 3
    bench.main(["validate", str(tmp_path / "silver"), str(tmp_path / "gold")])
    assert "Kendall tau = 0.33" in (tmp_path / "silver" / "ranking.md").read_text()


def test_per_year_takes_first_pages_of_every_year():
    pages = [{"page_id": f"{y}-{i}", "year": y} for y in (1780, 1781) for i in range(3)]
    assert [p["page_id"] for p in bench.per_year(pages, 2)] == ["1780-0", "1780-1", "1781-0", "1781-1"]


def test_run_and_score_log_to_mlflow(tmp_path, monkeypatch):
    import mlflow

    exp = make_exp(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(bench, "make_engine", lambda s: FakeEngine())
    bench.main(["run", "--exp", str(exp), "--engines", "fake", "--only-gold", "--mlflow", "--mlflow-uri", uri])
    bench.main(["score", "--exp", str(exp), "--mlflow", "--mlflow-uri", uri])
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["ocr"])
    tr = runs[runs["tags.stage"] == "transcribe"].iloc[0]
    assert tr["metrics.pages_done"] == 2 and tr["params.engine"] == "fake"
    assert set(runs.loc[runs["tags.stage"] == "benchmark", "tags.mlflow.runName"]) == {"benchmark-exp-vs-gold", "fake"}
    assert (exp / "benchmark" / "cer.png").exists() and (exp / "benchmark" / "speed_vs_cer.png").exists()


def test_short_name_and_pareto():
    import pandas as pd

    assert bench.short_name("tesseract_psm_3_lang_frak2021_norm") == "tesseract frak2021 +norm"
    assert bench.short_name("tesseract_psm_3") == "tesseract Fraktur+deu"
    assert bench.short_name("pero_pero_eu_cz_print_newspapers_2022-09-26_norm_sauvola") == "pero +norm +sauvola"
    assert bench.short_name("tesseract_psm_3_lang_german_print_norm") == "tesseract german print +norm"
    df = pd.DataFrame({"seconds_per_page": [3, 4, 20, 50], "cer": [0.2, 0.3, 0.07, 0.25]}, index=list("abcd"))
    assert bench.pareto(df) == ["a", "c"]
