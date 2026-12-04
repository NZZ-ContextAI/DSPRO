import json

import numpy as np
from PIL import Image

from ocr.compare import agreement, parse_ranking, rank_candidates, score_against_gold
from ocr.llm_backends import encode_image, slug
from scripts import gt_experiment

LINES = ["Zürich, vom 12. Jenner. Man vernimmt", "aus Paris, daß der König bey der", "Versammlung zwey Briefe vorlesen ließ"]


def test_score_against_gold():
    gold = "\n".join(LINES)
    assert score_against_gold(gold, gold) == {"cer": 0, "wer": 0, "recall_cer": 0, "precision_cer": 0}
    s = score_against_gold(gold, gold.replace("bey", "bei"))  # modernised spelling counts as error
    assert 0 < s["cer"] < 0.05 and s["wer"] > 0
    missing = score_against_gold(gold, "\n".join(LINES[:2]))
    assert missing["recall_cer"] > 0.2 and missing["precision_cer"] == 0
    invented = score_against_gold(gold, gold + "\nDiese Zeile steht gar nicht im Druck")
    assert invented["recall_cer"] == 0 and invented["precision_cer"] > 0.1


def test_parse_ranking():
    assert parse_ranking('{"ranking": [2, 1], "scores": {"1": 4, "2": 9}}', 2) == ([2, 1], {1: 4.0, 2: 9.0})
    assert parse_ranking('Here: {"ranking": ["1","2"]}', 2) == ([1, 2], {})
    assert parse_ranking('{"ranking": [1, 1]}', 2) == (None, None)
    assert parse_ranking("no json", 2) == (None, None)


class FakeJudge:
    """Ranks candidates by the number of 'x' characters (fewer = better), whatever their position."""

    def generate(self, prompt, images=(), max_new_tokens=0):
        cands = prompt.split("=== Candidate ")[1:]
        texts = {int(c.split(" ===")[0]): c.split("===\n", 1)[1].split("\n\n")[0] for c in cands}
        order = sorted(texts, key=lambda i: texts[i].count("x"))
        return json.dumps({"ranking": order, "scores": {str(i): 10 - texts[i].count("x") for i in texts}})


def test_rank_candidates_maps_back_to_sources():
    res = rank_candidates(FakeJudge(), None, {"nzz": "a xxx b", "claude": "a b", "gpt": "a x b"}, orders=3)
    assert res["rank"] == {"claude": 1, "gpt": 2, "nzz": 3}
    assert res["score"]["claude"] == 10 and res["score"]["nzz"] == 7


def test_agreement_and_slug():
    assert agreement({"a": "abcd", "b": "abxd"}) == {("a", "b"): 0.25}
    assert slug("anthropic:claude-opus-5-5") == "anthropic_claude-opus-5-5"
    assert slug("ollama:qwen2.5vl:7b") == "ollama_qwen2.5vl_7b"


def test_encode_image_is_jpeg():
    import base64

    assert base64.b64decode(encode_image(Image.new("RGB", (20, 20), "white")))[:2] == b"\xff\xd8"


class FakeBackend:
    max_side = 500

    def __init__(self, spec):
        self.spec, self.calls, self.last_served_by, self.last_usage = spec, 0, spec, {"output_tokens": 10}

    def generate(self, prompt, images=(), max_new_tokens=0):
        assert all(max(im.size) <= self.max_side for im in images)
        self.last_images = len(images)
        if "Candidate" in prompt:
            return FakeJudge().generate(prompt)
        self.calls += 1  # tile 0 holds the first two lines, tile 1 the third
        text = "\n".join(LINES[:2]) if self.calls % 2 else LINES[2]
        return text if "good" in self.spec else text.replace("e", "x")


def _make_scans(root):
    import pymupdf

    page_dir = root / "NZZ/1780/1780-01-12"
    page_dir.mkdir(parents=True)
    arr = np.full((800, 400), 255, np.uint8)
    arr[50:350] = 0
    arr[450:750] = 0
    Image.fromarray(arr).save(root / "scan.png")
    pdf = page_dir / "1780-01-12_01-00001.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=800).insert_image(pymupdf.Rect(0, 0, 400, 800), filename=str(root / "scan.png"))
    doc.save(pdf)
    # NZZ OCR: right text, but garbled "Jenner"
    pdf.with_suffix(".txt").write_text("\n".join(LINES).replace("Jenner", "Jxnnxr"), encoding="utf-8")
    (root / "index.csv").write_text(
        "datum,ocr_zeichen,pdf\n1780-01-12,2000,NZZ/1780/1780-01-12/1780-01-12_01-00001.pdf\n", encoding="utf-8")


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    scans = tmp_path / "scans"
    _make_scans(scans)
    backends = {}
    monkeypatch.setattr(gt_experiment, "make_backend",
                        lambda spec, **_: backends.setdefault(spec, FakeBackend(spec)))
    monkeypatch.setattr(gt_experiment, "MIN_TILE_CHARS", 10)
    base = ["--root", str(tmp_path / "gt"), "--exp", "t"]

    gt_experiment.main(base + ["transcribe", "--models", "fake:good", "fake:bad", "--scans", str(scans),
                               "--tiles", "2", "--workers", "1"])
    exp = gt_experiment.Experiment(tmp_path / "gt" / "t")
    assert [p["tiles"] for p in exp.pages()] == [2]
    assert exp.models() == ["fake_bad", "fake_good"]
    assert backends["fake:good"].calls == 2
    gt_experiment.main(base + ["transcribe", "--models", "fake:good", "--scans", str(scans)])  # resumable
    assert backends["fake:good"].calls == 2

    gt_experiment.main(base + ["--reference", "fake_good", "gold", "--n", "1", "--draft-from", "fake_good"])
    draft = next(exp.gold_dir.glob("*.draft.txt"))
    draft.rename(draft.with_name(draft.name.replace(".draft", "")))  # "hand-corrected" = accepted as is

    gt_experiment.main(base + ["--reference", "fake_good", "judge", "--judge", "fake:good", "--workers", "1"])
    recs = [json.loads(line) for line in (exp.judge_dir / "fake_good.jsonl").open()]
    assert len(recs) == 2 and all(r["rank"]["fake_good"] == min(r["rank"].values()) for r in recs)

    gt_experiment.main(base + ["--reference", "fake_good", "report"])
    report = (exp.root / "report.md").read_text()
    assert "Error rates against hand-corrected gold" in report and "fake_good" in report
    import pandas as pd

    g = pd.read_csv(exp.root / "gold_scores.csv").set_index("source")["cer"]
    assert g["fake_good"] == 0 and g["nzz"] < g["fake_bad"]


def test_variant_with_fewshot_is_excluded_from_gold(tmp_path, monkeypatch):
    scans = tmp_path / "scans"
    _make_scans(scans)
    backends = {}
    monkeypatch.setattr(gt_experiment, "make_backend",
                        lambda spec, **_: backends.setdefault(spec, FakeBackend(spec)))
    monkeypatch.setattr(gt_experiment, "MIN_TILE_CHARS", 10)
    base = ["--root", str(tmp_path / "gt"), "--exp", "t", "--reference", "fake_good"]
    gt_experiment.main(base + ["transcribe", "--models", "fake:good", "--scans", str(scans), "--tiles", "2"])
    gt_experiment.main(base + ["gold", "--n", "2", "--draft-from", "fake_good"])
    exp = gt_experiment.Experiment(tmp_path / "gt" / "t")
    for d in exp.gold_dir.glob("*.draft.txt"):
        d.rename(d.with_name(d.name.replace(".draft", "")))
    example = "1780-01-12_01-00001_t0"

    gt_experiment.main(base + ["transcribe", "--models", "fake:good", "--only-gold", "--name", "good_strict",
                               "--prompt", "strict", "--fewshot", example])
    rec = exp.transcript("good_strict", "1780-01-12_01-00001")
    assert rec["prompt"] == "strict" and rec["fewshot_tile"] == example
    assert backends["fake:good"].last_images == 2  # example image + tile

    gt_experiment.main(base + ["report"])
    import pandas as pd

    g = pd.read_csv(exp.root / "gold_scores.csv")
    assert example not in set(g["tile_id"]) and "good_strict" in set(g["source"])
    assert "excluded as few-shot example" in (exp.root / "report.md").read_text()


PAGE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
 <Page imageFilename="x.tif" imageWidth="400" imageHeight="800"><TextRegion id="r1">
 {lines}
 </TextRegion></Page></PcGts>"""


def test_zenodo_pages_are_scored_at_page_level(tmp_path, monkeypatch):
    import pymupdf

    scans = tmp_path / "scans"
    day = scans / "NZZ_Neue_Zürcher_Zeitung/1780/1780-01-12/01_Zürich"
    day.mkdir(parents=True)
    Image.fromarray(np.full((800, 400), 255, np.uint8)).save(tmp_path / "scan.png")
    pdf = day / "1780-01-12_01-00001.pdf"
    doc = pymupdf.open()
    doc.new_page(width=400, height=800).insert_image(pymupdf.Rect(0, 0, 400, 800), filename=str(tmp_path / "scan.png"))
    doc.save(pdf)
    pdf.with_suffix(".txt").write_text("\n".join(LINES).replace("Jenner", "Jxnnxr"), encoding="utf-8")
    (scans / "index.csv").write_text("datum,ocr_zeichen,pdf\n", encoding="utf-8")
    gt = tmp_path / "zenodo"
    gt.mkdir()
    lines = "".join(f'<TextLine id="l{i}"><Coords points="0,{i * 20} 300,{i * 20} 300,{i * 20 + 15} 0,{i * 20 + 15}"/>'
                    f"<TextEquiv><Unicode>{t}</Unicode></TextEquiv></TextLine>" for i, t in enumerate(LINES))
    (gt / "nzz_17800112_0_0_a1_p1_1.xml").write_text(PAGE_XML.format(lines=lines), encoding="utf-8")

    monkeypatch.setattr(gt_experiment, "make_backend", lambda spec, **_: FakeBackend(spec))
    base = ["--root", str(tmp_path / "gt"), "--exp", "z"]
    gt_experiment.main(base + ["transcribe", "--models", "fake:good", "--scans", str(scans), "--zenodo", str(gt),
                               "--tiles", "2"])
    exp = gt_experiment.Experiment(tmp_path / "gt" / "z")
    assert exp.pages()[0]["zenodo_xml"].endswith("nzz_17800112_0_0_a1_p1_1.xml")
    gt_experiment.main(base + ["report"])
    import pandas as pd

    z = pd.read_csv(exp.root / "zenodo_scores.csv").set_index("source")["recall_cer"]
    assert z["fake_good"] == 0 and z["nzz"] > 0
    assert "Zenodo ground truth" in (exp.root / "report.md").read_text()


def test_find_and_collapse_loops():
    from ocr.transcribe import collapse_loops, find_loops

    text = "\n".join(LINES)
    assert find_loops(text) == [] and find_loops("Preis . . . . . . . 12 fl.") == []  # short leaders are real
    looped = text + "\nNachricht" + " ." * 300
    assert len(find_loops(looped)) == 1
    assert collapse_loops(looped) == text + "\nNachricht ."
    assert find_loops(text + ("\n" + LINES[0]) * 10)  # a whole line repeated


class LoopingBackend(FakeBackend):
    """Loops on full-height tiles, transcribes correctly once the tile is halved."""

    max_side = 1000

    def generate(self, prompt, images=(), max_new_tokens=0):
        self.heights = getattr(self, "heights", []) + [images[-1].height]
        return "Zeile" if images[-1].height < 700 else "Zeile" + " ." * 300


def test_looping_tile_is_split_and_retried(tmp_path, monkeypatch):
    from ocr.transcribe import is_degenerate

    assert is_degenerate("Text 审查 analysis") and not is_degenerate("\n".join(LINES) + " Señor, à Paris")
    scans = tmp_path / "scans"
    _make_scans(scans)
    backend = LoopingBackend("fake:loop")
    monkeypatch.setattr(gt_experiment, "make_backend", lambda spec, **_: backend)
    base = ["--root", str(tmp_path / "gt"), "--exp", "t"]
    gt_experiment.main(base + ["transcribe", "--models", "fake:loop", "--scans", str(scans), "--tiles", "1"])
    rec = gt_experiment.Experiment(tmp_path / "gt" / "t").transcript("fake_loop", "1780-01-12_01-00001")
    assert backend.heights[0] == 800 and len(backend.heights) == 3  # whole tile, then two halves
    assert rec["loops"] == [{"tile": 0, "calls": 3, "still_degenerate": False}]
    assert rec["tile_texts"] == ["Zeile\nZeile"]


def test_postprocess_rules():
    import collections

    from ocr.postprocess import fix_punct_spacing, vote_with_ocr

    assert fix_punct_spacing("haben : und pays , aber — .") == "haben: und pays, aber — ."
    lex = collections.Counter({"leztern": 900, "letztern": 40, "Völker": 500, "Böller": 3, "bey": 5000, "bcy": 2})
    text = "den leztern Böller\nbey uns,"
    new, ch = vote_with_ocr(text, "den letztern Völker bcy uns", lex)
    # OCR wins only where its word is clearly more frequent; layout and punctuation stay from the VLM
    assert new == "den leztern Völker\nbey uns," and ch == [("Böller", "Völker")]
    _, ch = vote_with_ocr(text, "den letztern Völker bcy uns", lex, exclude={"Völker": 499})
    assert ch == []  # a word must not vote for itself


def test_postprocess_command(tmp_path, monkeypatch):
    scans = tmp_path / "scans"
    _make_scans(scans)
    monkeypatch.setattr(gt_experiment, "make_backend", lambda spec, **_: FakeBackend(spec))
    monkeypatch.setattr(gt_experiment, "MIN_TILE_CHARS", 10)
    base = ["--root", str(tmp_path / "gt"), "--exp", "t"]
    gt_experiment.main(base + ["transcribe", "--models", "fake:bad", "--scans", str(scans), "--tiles", "1"])
    lex = tmp_path / "lex.json"
    lex.write_text(json.dumps({"Jenner": 50, "Jxnnxr": 1, "vom": 99}), encoding="utf-8")
    gt_experiment.main(base + ["postprocess", "--source", "fake_bad", "--lexicon", str(lex)])
    exp = gt_experiment.Experiment(tmp_path / "gt" / "t")
    rec = exp.transcript("fake_bad_post", "1780-01-12_01-00001")
    assert rec["postprocess"]["from"] == "fake_bad" and "fake_bad_post" in exp.models()
