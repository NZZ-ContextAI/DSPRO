import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ocr import engines
from ocr.engines import CalamariEngine, KrakenEngine, TesseractEngine, crop_line, make_engine


def test_make_engine_specs():
    t = make_engine("tesseract")
    assert isinstance(t, TesseractEngine) and t.psm == 3 and t.lang == "Fraktur+deu"
    assert make_engine("tesseract:psm=6,lang=frk").settings()["lang"] == "frk"
    assert make_engine("kraken:models/fraktur_v2.mlmodel").name == "kraken_fraktur_v2"
    c = make_engine("calamari:fr19/0.ckpt.json,fr19/1.ckpt.json")
    assert isinstance(c, CalamariEngine) and c.name == "calamari_fr19x2"
    for bad in ("kraken", "calamari:", "abbyy"):
        with pytest.raises(ValueError):
            make_engine(bad)


def test_tesseract_engine_passes_lang_and_psm(monkeypatch):
    seen = {}

    def image_to_string(image, lang, config):
        seen.update(lang=lang, config=config)
        return " Zeile eins\nZeile zwei \n"

    monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(image_to_string=image_to_string))
    assert TesseractEngine(psm=4).transcribe(Image.new("L", (20, 10))) == "Zeile eins\nZeile zwei"
    assert seen == {"lang": "Fraktur+deu", "config": "--psm 4"}


def _pairs(cmd):
    """(input, output) pairs of a kraken command line."""
    return [(cmd[i + 1], cmd[i + 2]) for i, a in enumerate(cmd) if a == "-i"]


def test_kraken_engine_runs_all_images_in_one_call(monkeypatch):
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        for k, (_, out) in enumerate(_pairs(cmd)):
            Path(out).write_text(f"Zeile {k}a\nZeile {k}b\n", encoding="utf-8")

    monkeypatch.setattr(engines, "_run", fake_run)
    eng = KrakenEngine(model="m.mlmodel", kraken_bin="kr")
    texts = eng.transcribe_many([Image.new("L", (20, 10)), Image.new("L", (20, 10))])
    assert texts == ["Zeile 0a\nZeile 0b", "Zeile 1a\nZeile 1b"]
    assert len(calls) == 1 and calls[0][:2] == ["kr", "-r"]
    assert calls[0][-5:] == ["segment", "-bl", "ocr", "-m", "m.mlmodel"]
    assert eng.transcribe(Image.new("L", (20, 10))) == "Zeile 0a\nZeile 0b"


def test_calamari_engine_segments_then_predicts_in_line_order(monkeypatch):
    def fake_run(cmd):
        if cmd[-2:] == ["segment", "-bl"]:  # kraken segmentation: image 0 has two lines, image 1 none
            for k, (_, out) in enumerate(_pairs(cmd)):
                lines = [{"boundary": [[0, 0], [10, 0], [10, 4], [0, 4]]},
                         {"boundary": [[0, 5], [10, 5], [10, 9], [0, 9]]}] if k == 0 else []
                Path(out).write_text(json.dumps({"lines": lines}), encoding="utf-8")
        else:  # calamari: one .pred.txt per line image
            images = cmd[cmd.index("--data.images") + 1:]
            for i, img in enumerate(images):
                Path(img).with_suffix(".pred.txt").write_text(f"Zeile {i}\n", encoding="utf-8")

    monkeypatch.setattr(engines, "_run", fake_run)
    eng = CalamariEngine(checkpoints=["a.ckpt.json"], calamari_bin="cp", kraken_bin="kr")
    assert eng.transcribe_many([Image.new("L", (10, 10)), Image.new("L", (10, 10))]) == ["Zeile 0\nZeile 1", ""]


def test_crop_line_is_padded_and_clipped():
    img = Image.new("L", (50, 20))
    assert crop_line(img, [[5, 5], [30, 5], [30, 12], [5, 12]]).size == (29, 11)
    assert crop_line(img, [[0, 0], [60, 0], [60, 30]]).size == (50, 20)


def test_kraken_device_from_env(monkeypatch):
    monkeypatch.setenv("KRAKEN_DEVICE", "cuda:0")
    assert engines._kraken_cmd("kr") == ["kr", "-d", "cuda:0", "-r"]
    monkeypatch.delenv("KRAKEN_DEVICE")
    assert engines._kraken_cmd("kr") == ["kr", "-r"]


def test_preprocessing_suffix_wraps_any_engine(monkeypatch):
    e = make_engine("tesseract:lang=frak2021@norm+sauvola")
    assert e.name == "tesseract_psm_3_lang_frak2021_norm_sauvola"
    assert e.settings()["preprocess"] == "norm+sauvola" and e.settings()["lang"] == "frak2021"
    seen = []
    monkeypatch.setattr(TesseractEngine, "transcribe", lambda self, img: seen.append(set(np.asarray(img).ravel().tolist())) or "x")
    gradient = Image.linear_gradient("L").resize((60, 40))
    assert e.transcribe_many([gradient]) == ["x"]
    assert seen[0] <= {0, 255}  # binarised before the engine saw it
    with pytest.raises(ValueError):
        make_engine("tesseract@blur")


def test_pero_engine_reads_page_xml_in_document_order(monkeypatch):
    ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"

    def fake_run(cmd, env=None):
        assert env == {"PYTHONUTF8": "1"} and cmd[:4] == ["py", "pf.py", "-c", "m/config.ini"]
        xml = Path(cmd[cmd.index("--output-xml-path") + 1])
        lines = "".join(f"<TextLine><TextEquiv><Unicode>{t}</Unicode></TextEquiv></TextLine>"
                        for t in ("Zürich, den 12.", "Jenner."))
        (xml / "img_000.xml").write_text(f'<PcGts xmlns="{ns}"><Page><TextRegion>{lines}</TextRegion>'
                                         "</Page></PcGts>", encoding="utf-8")

    monkeypatch.setattr(engines, "_run", fake_run)
    e = make_engine("pero:m/config.ini")
    e.python, e.script = "py", "pf.py"
    assert e.name == "pero_m"
    assert e.transcribe_many([Image.new("L", (10, 10)), Image.new("L", (10, 10))]) == ["Zürich, den 12.\nJenner.", ""]


def test_cols_step_reads_blocks_in_order(monkeypatch):
    from ocr import preprocess as pp

    e = make_engine("tesseract:lang=frak2021@norm+cols")
    assert e.name == "tesseract_psm_3_lang_frak2021_norm_cols"
    monkeypatch.setattr(pp, "split_columns", lambda img: [img.crop((0, 0, 10, 10)), img.crop((10, 0, 20, 10))])
    monkeypatch.setattr(TesseractEngine, "transcribe_many", lambda self, imgs: [f"block{i}" for i in range(len(imgs))])
    assert e.transcribe_many([Image.new("L", (20, 10)), Image.new("L", (20, 10))]) == ["block0\nblock1", "block2\nblock3"]


def test_tesseract_thresholding_option(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(
        image_to_string=lambda image, lang, config: seen.update(config=config) or "x"))
    e = make_engine("tesseract:lang=german_print,thresh=2@norm+up2")
    assert e.name == "tesseract_psm_3_lang_german_print_thresh_2_norm_up2"
    e.transcribe(Image.new("L", (20, 10), 255))
    assert seen["config"] == "--psm 3 -c thresholding_method=2"


def test_reorder_by_columns_reads_left_column_then_right():
    from ocr.engines import reorder_by_columns

    # Tesseract merged each left and right line into one line; a heading runs across on top
    words = [  # (line, left, top, width, text)
        (1, 10, 0, 600, "Kopfzeile"), (1, 620, 0, 300, "quer"),
        (2, 10, 50, 100, "links1"), (2, 600, 50, 100, "rechts1"),
        (3, 10, 80, 100, "links2"), (3, 600, 80, 100, "rechts2")]
    data = {"text": [w[4] for w in words], "conf": [90] * 6, "block_num": [1] * 6, "par_num": [1] * 6,
            "line_num": [w[0] for w in words], "left": [w[1] for w in words], "top": [w[2] for w in words],
            "width": [w[3] for w in words]}
    assert reorder_by_columns(data, [500]) == "Kopfzeile quer\nlinks1\nlinks2\nrechts1\nrechts2"
    assert reorder_by_columns(data, []) == "Kopfzeile quer\nlinks1 rechts1\nlinks2 rechts2"
    assert make_engine("tesseract:lang=german_print,cols=1@norm").name == "tesseract_psm_3_lang_german_print_cols_1_norm"
