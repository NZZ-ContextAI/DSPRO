"""Classic OCR engines behind one interface: ``engine.transcribe(image) -> text``.

Every engine takes a PIL image (a page or a horizontal tile of a page) and returns plain text,
one printed line per text line. That makes them interchangeable in the benchmark
(``scripts/ocr_benchmark.py``) and comparable with the VLM transcriptions.

Engine specs (``make_engine``):

    tesseract                       Tesseract, lang Fraktur+deu, automatic page segmentation (psm 3)
    tesseract:psm=6                 any Tesseract option as key=value, comma separated (psm, lang)
    kraken:<model.mlmodel>          Kraken baseline segmentation + recognition with that model
    calamari:<a.ckpt.json,b.ckpt…>  Kraken segmentation, Calamari recognition (several ckpts = voting)
    pero:<model_dir/config.ini>     PERO-OCR (layout + line recognition), TU Brno
    <any spec>@norm+sauvola         preprocess the image first (see ocr/preprocess.py)
    <any spec>@norm+cols            ... and cut it into columns, read one after the other

Kraken and Calamari are called through their command line tools, not imported. Both pin their
own torch/tensorflow versions, so they usually live in a separate virtualenv; point to the tools
with ``KRAKEN_BIN`` / ``CALAMARI_BIN`` if they are not on ``PATH``. ``KRAKEN_DEVICE`` (e.g. ``cuda:0``)
runs Kraken on the GPU. PERO-OCR needs Python <= 3.10: ``PERO_PYTHON`` is that interpreter,
``PERO_SCRIPT`` the ``user_scripts/parse_folder.py`` of a pero-ocr checkout.
"""
import json
import os
import xml.etree.ElementTree as ET
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

TESSERACT_LANG = "Fraktur+deu"


class Engine:
    """Base class; ``spec`` is the string the engine was built from, ``name`` a folder-safe id."""

    spec: str = ""

    @property
    def name(self) -> str:
        return "".join(c if c.isalnum() or c in "-." else "_" for c in self.spec).strip("_")

    def transcribe(self, image: Image.Image) -> str:
        return self.transcribe_many([image])[0]

    def transcribe_many(self, images: list) -> list:
        """Several images at once; engines with a slow start (model loading) override this."""
        return [self.transcribe(img) for img in images]

    def settings(self) -> dict:
        """Parameters worth recording next to the output (and in MLflow)."""
        return {}


# ─── Tesseract ────────────────────────────────────────────────────────────────

@dataclass
class TesseractEngine(Engine):
    lang: str = TESSERACT_LANG
    psm: int = 3  # 3 = automatic layout analysis; 6 = one uniform block (reads across columns)
    thresh: int = None  # Tesseract's own binarisation: 0 Otsu (default), 1 LeptonicaOtsu (adaptive), 2 Sauvola
    cols: bool = False  # reorder the recognised words by column (see reorder_by_columns)

    @property
    def spec(self) -> str:
        return (f"tesseract:psm={self.psm}" + ("" if self.lang == TESSERACT_LANG else f",lang={self.lang}")
                + ("" if self.thresh is None else f",thresh={self.thresh}") + (",cols=1" if self.cols else ""))

    def transcribe(self, image: Image.Image) -> str:
        import pytesseract

        config = f"--psm {self.psm}" + ("" if self.thresh is None else f" -c thresholding_method={self.thresh}")
        if not self.cols:
            return pytesseract.image_to_string(image, lang=self.lang, config=config).strip()
        from ocr.preprocess import find_column_gutters

        data = pytesseract.image_to_data(image, lang=self.lang, config=config, output_type=pytesseract.Output.DICT)
        # a word must reach well across a gutter (1 % of the width) to count as running across
        return reorder_by_columns(data, find_column_gutters(image), tol=max(image.width // 100, 4))

    def settings(self) -> dict:
        # TESSDATA_PREFIX points to extra models (e.g. frak2021, german_print from UB Mannheim)
        return {"lang": self.lang, "psm": self.psm, "thresh": self.thresh, "cols": self.cols,
                "tessdata": os.environ.get("TESSDATA_PREFIX")}


def reorder_by_columns(data: dict, gutters: list, tol: int = 4) -> str:
    """Text of Tesseract word boxes (``image_to_data``) in column reading order.

    Tesseract recognises the words well but its lines often run across the column rule. Every
    Tesseract line is split at the gutters into one piece per column; a line with a word that
    straddles a gutter runs across the page and stays whole. Reading order: top to bottom, and
    wherever a full-width line comes after column text, the columns read so far are emitted first
    (left column, then right), then the full-width line.
    """
    lines = {}
    for i, word in enumerate(data["text"]):
        if not str(word).strip() or float(data["conf"][i]) < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((data["left"][i], data["top"][i], data["width"][i], str(word).strip()))
    bounds = [float("-inf"), *gutters, float("inf")]
    out, cols = [], [[] for _ in range(len(gutters) + 1)]  # pieces per column: (top, text)

    def flush():
        for col in cols:
            out.extend(t for _, t in sorted(col, key=lambda c: c[0]))
            col.clear()

    for words in sorted(lines.values(), key=lambda ws: min(w[1] for w in ws)):
        words.sort()
        top = min(w[1] for w in words)
        if any(x + tol < g < x + w - tol for x, _, w, _ in words for g in gutters):
            flush()  # runs across: columns above it come first
            out.append(" ".join(w[3] for w in words))
            continue
        for k in range(len(cols)):
            piece = [w for w in words if bounds[k] <= w[0] + w[2] / 2 < bounds[k + 1]]
            if piece:
                cols[k].append((min(w[1] for w in piece), " ".join(w[3] for w in piece)))
    flush()
    return "\n".join(out)


# ─── Kraken / Calamari (command line) ─────────────────────────────────────────

def _kraken_cmd(kraken_bin: str = None) -> list:
    """Kraken executable plus the global options (``-r`` raw output, device from ``KRAKEN_DEVICE``)."""
    cmd = [kraken_bin or os.environ.get("KRAKEN_BIN", "kraken")]
    if os.environ.get("KRAKEN_DEVICE"):
        cmd += ["-d", os.environ["KRAKEN_DEVICE"]]
    return cmd + ["-r"]


def _run(cmd: list, env: dict = None) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed ({proc.returncode}):\n{proc.stderr[-2000:]}")


def kraken_segment(images: list, kraken_bin: str = None) -> list:
    """Baseline segmentation with Kraken's default model, one call for all images.

    Returns one list of line polygons per image, in the order Kraken lists the lines.
    """
    with tempfile.TemporaryDirectory() as tmp:
        pairs = []
        for i, img in enumerate(images):
            src, out = Path(tmp) / f"in_{i:03d}.png", Path(tmp) / f"seg_{i:03d}.json"
            img.save(src)
            pairs += ["-i", str(src), str(out)]
        _run([*_kraken_cmd(kraken_bin), *pairs, "segment", "-bl"])
        segs = [json.loads((Path(tmp) / f"seg_{i:03d}.json").read_text(encoding="utf-8")) for i in range(len(images))]
    return [[line["boundary"] for line in seg.get("lines", []) if line.get("boundary")] for seg in segs]


def crop_line(image: Image.Image, boundary, pad: int = 2) -> Image.Image:
    """Bounding box of a line polygon, slightly padded and clipped to the image."""
    xs, ys = [p[0] for p in boundary], [p[1] for p in boundary]
    box = (max(min(xs) - pad, 0), max(min(ys) - pad, 0),
           min(max(xs) + pad, image.width), min(max(ys) + pad, image.height))
    return image.crop(box)


@dataclass
class KrakenEngine(Engine):
    model: str
    kraken_bin: str = None

    @property
    def spec(self) -> str:
        return f"kraken:{Path(self.model).stem}"

    def transcribe_many(self, images: list) -> list:
        with tempfile.TemporaryDirectory() as tmp:
            pairs = []
            for i, img in enumerate(images):
                src, out = Path(tmp) / f"in_{i:03d}.png", Path(tmp) / f"out_{i:03d}.txt"
                img.save(src)
                pairs += ["-i", str(src), str(out)]
            _run([*_kraken_cmd(self.kraken_bin), *pairs, "segment", "-bl", "ocr", "-m", self.model])
            return [(Path(tmp) / f"out_{i:03d}.txt").read_text(encoding="utf-8").strip() for i in range(len(images))]

    def settings(self) -> dict:
        return {"model": self.model, "device": os.environ.get("KRAKEN_DEVICE", "cpu")}


@dataclass
class CalamariEngine(Engine):
    checkpoints: list = field(default_factory=list)
    calamari_bin: str = None
    kraken_bin: str = None

    @property
    def spec(self) -> str:
        stem = Path(self.checkpoints[0]).parent.name or Path(self.checkpoints[0]).stem
        return f"calamari:{stem}" + (f"x{len(self.checkpoints)}" if len(self.checkpoints) > 1 else "")

    def transcribe_many(self, images: list) -> list:
        calamari_bin = self.calamari_bin or os.environ.get("CALAMARI_BIN", "calamari-predict")
        segs = kraken_segment(images, self.kraken_bin)
        with tempfile.TemporaryDirectory() as tmp:
            per_image, paths = [], []
            for i, (img, lines) in enumerate(zip(images, segs)):
                own = []
                for j, boundary in enumerate(lines):
                    p = Path(tmp) / f"img{i:03d}_line{j:04d}.png"
                    crop_line(img, boundary).convert("L").save(p)
                    own.append(p)
                per_image.append(own)
                paths += own
            if paths:
                _run([calamari_bin, "--checkpoint", *self.checkpoints, "--data.images", *map(str, paths)])

            def read(p):
                pred = p.with_suffix(".pred.txt")
                return pred.read_text(encoding="utf-8").strip() if pred.exists() else ""

            return ["\n".join(read(p) for p in own).strip() for own in per_image]

    def settings(self) -> dict:
        return {"checkpoints": self.checkpoints}


# ─── PERO-OCR (command line) ──────────────────────────────────────────────────

def page_xml_text(xml_path) -> str:
    """Text of a PAGE XML file: the lines of every region, in document order."""
    root = ET.parse(xml_path).getroot()
    lines = []
    for line in root.iterfind(".//{*}TextLine"):
        uni = line.find("{*}TextEquiv/{*}Unicode")
        if uni is not None and uni.text and uni.text.strip():
            lines.append(uni.text.strip())
    return "\n".join(lines)


@dataclass
class PeroEngine(Engine):
    config: str
    python: str = None
    script: str = None

    @property
    def spec(self) -> str:
        return f"pero:{Path(self.config).parent.name}"

    def transcribe_many(self, images: list) -> list:
        python = self.python or os.environ.get("PERO_PYTHON", "python")
        script = self.script or os.environ.get("PERO_SCRIPT", "parse_folder.py")
        with tempfile.TemporaryDirectory() as tmp:
            src, xml = Path(tmp) / "in", Path(tmp) / "xml"
            src.mkdir(), xml.mkdir()
            for i, img in enumerate(images):
                img.convert("RGB").save(src / f"img_{i:03d}.png")
            _run([python, script, "-c", self.config, "-i", str(src), "--output-xml-path", str(xml),
                  "--gpu-id", os.environ.get("PERO_GPU", "0")], env={"PYTHONUTF8": "1"})
            return [page_xml_text(xml / f"img_{i:03d}.xml") if (xml / f"img_{i:03d}.xml").exists() else ""
                    for i in range(len(images))]

    def settings(self) -> dict:
        return {"config": self.config}


# ─── preprocessing wrapper ────────────────────────────────────────────────────

@dataclass
class PreprocessedEngine(Engine):
    """Any engine, fed images that went through ``ocr.preprocess.preprocess(image, steps)`` first.

    The step ``cols`` is layout, not an image filter: each original image is cut into reading-order blocks
    (``ocr.preprocess.split_columns``: full-width part on top, then the columns left to right), the
    engine reads every block and the texts are joined in that order.
    """
    inner: Engine
    steps: str

    @property
    def spec(self) -> str:
        return f"{self.inner.spec}@{self.steps}"

    def transcribe_many(self, images: list) -> list:
        from ocr.preprocess import preprocess, split_columns

        steps = self.steps.split("+")
        filters = "+".join(s for s in steps if s != "cols")
        blocks = []
        for img in images:  # split the original scan (pixel sizes of the gutter search), then filter
            blocks.append([preprocess(b, filters) for b in (split_columns(img) if "cols" in steps else [img])])
        texts = iter(self.inner.transcribe_many([b for bl in blocks for b in bl]))
        return ["\n".join(t for t in (next(texts) for _ in bl) if t.strip()) for bl in blocks]

    def settings(self) -> dict:
        return {**self.inner.settings(), "preprocess": self.steps}


# ─── factory ──────────────────────────────────────────────────────────────────

def make_engine(spec: str) -> Engine:
    spec, _, steps = spec.partition("@")
    if steps:
        from ocr.preprocess import preprocess

        filters = "+".join(s for s in steps.split("+") if s != "cols")
        preprocess(Image.new("L", (40, 40), 255), filters)  # unknown step -> ValueError now, not mid-run
        return PreprocessedEngine(make_engine(spec), steps)
    kind, _, arg = spec.partition(":")
    if kind == "tesseract":
        opts = dict(kv.split("=", 1) for kv in arg.split(",") if kv)
        return TesseractEngine(lang=opts.get("lang", TESSERACT_LANG), psm=int(opts.get("psm", 3)),
                               thresh=int(opts["thresh"]) if "thresh" in opts else None,
                               cols=opts.get("cols", "0") not in ("0", "false"))
    if kind == "kraken":
        if not arg:
            raise ValueError("kraken needs a model: kraken:<path/to/model.mlmodel>")
        return KrakenEngine(model=arg)
    if kind == "calamari":
        if not arg:
            raise ValueError("calamari needs checkpoints: calamari:<a.ckpt.json,b.ckpt.json>")
        return CalamariEngine(checkpoints=arg.split(","))
    if kind == "pero":
        if not arg:
            raise ValueError("pero needs a config: pero:<model_dir/config.ini>")
        return PeroEngine(config=arg)
    raise ValueError(f"unknown engine {spec!r} (tesseract, kraken:<model>, calamari:<ckpts>, pero:<config>)")
