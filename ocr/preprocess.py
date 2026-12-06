"""Image preprocessing before OCR, mainly against show-through (ink from the back of the page).

The scans are greyscale; the back side shows through as a faint grey mirror image and the paper is
unevenly yellowed. A single global threshold (what Tesseract does internally, Otsu) then turns
show-through into black specks that get read as characters. The steps here:

    norm     divide by a smooth background estimate: uneven paper tone and lighting disappear,
             the page becomes white with dark ink (greyscale is kept)
    sauvola  adaptive binarisation (Sauvola): the threshold follows the local mean and contrast, so
             faint show-through falls below it while real ink stays black
    contrast stretch grey values (1 % / 99 % percentiles) to the full range
    up15/up2 enlarge 1.5x / 2x (Lanczos)
    sharp    unsharp mask

Steps chain with ``+`` (``norm+sauvola``) and are applied left to right. Engines take them as a
suffix of their spec: ``tesseract:lang=frak2021@norm+sauvola`` (see ``ocr/engines.py``).
"""
import numpy as np
from PIL import Image
from scipy import ndimage


def _grey(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def normalize_background(image: Image.Image, size: int = 61) -> Image.Image:
    """Divide by the background (grey closing removes the dark ink, a blur smooths the rest)."""
    g = _grey(image)
    small = g[::4, ::4]  # background varies slowly: estimate it at 1/4 resolution
    bg = ndimage.grey_closing(small, size=(size // 4 + 1, size // 4 + 1))
    bg = ndimage.uniform_filter(bg, size=size // 4 + 1)
    bg = ndimage.zoom(bg, (g.shape[0] / bg.shape[0], g.shape[1] / bg.shape[1]), order=1)
    out = np.clip(g / np.maximum(bg, 1) * 255, 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def sauvola(image: Image.Image, window: int = 31, k: float = 0.2, r: float = 128) -> Image.Image:
    """Sauvola binarisation: threshold = mean * (1 + k * (std / r - 1)) in a ``window`` around each pixel."""
    g = _grey(image)
    mean = ndimage.uniform_filter(g, size=window)
    sq = ndimage.uniform_filter(g * g, size=window)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    thresh = mean * (1 + k * (std / r - 1))
    return Image.fromarray(np.where(g > thresh, 255, 0).astype(np.uint8))


def stretch_contrast(image: Image.Image, low: float = 1, high: float = 99) -> Image.Image:
    g = _grey(image)
    lo, hi = np.percentile(g, [low, high])
    out = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def upscale(image: Image.Image, factor: float = 2.0) -> Image.Image:
    """Enlarge (Lanczos): Tesseract reads best at a lower-case height of ~30 px, the scans are smaller."""
    return image.resize((round(image.width * factor), round(image.height * factor)), Image.LANCZOS)


def sharpen(image: Image.Image) -> Image.Image:
    """Unsharp mask: crisper strokes after the slight blur of the scan (and of upscaling)."""
    from PIL import ImageFilter

    return image.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2))


STEPS = {"norm": normalize_background, "sauvola": sauvola, "contrast": stretch_contrast,
         "up15": lambda im: upscale(im, 1.5), "up2": upscale, "sharp": sharpen}


def preprocess(image: Image.Image, steps: str) -> Image.Image:
    """Apply ``steps`` (e.g. ``"norm+sauvola"``) left to right; empty = unchanged."""
    for step in filter(None, steps.split("+")):
        if step not in STEPS:
            raise ValueError(f"unknown preprocessing step {step!r} ({', '.join(STEPS)})")
        image = STEPS[step](image)
    return image


# ─── layout: column split ─────────────────────────────────────────────────────

def _gutter_candidates(ink: np.ndarray, w: int, min_col: float, rule: float, gap: float) -> dict:
    """``{x: strength}`` of rule (thin, much darker than text) and gap (wide, much lighter) positions."""
    text = np.median(ink[int(w * 0.1):int(w * 0.9)]) + 1e-6
    smooth = ndimage.uniform_filter1d(ink, size=max(w // 100, 3))
    out, run = {}, []
    for x in range(int(w * min_col), int(w * (1 - min_col))):
        if ink[x] > max(rule, 3 * text) and ink[x] == ink[max(x - 3, 0):x + 4].max():
            out[x] = ink[x]  # vertical rule: strongest first
        if smooth[x] < gap * text:
            run.append(x)
        elif run:
            out.setdefault(run[len(run) // 2], 0.0)  # white gap: its middle
            run = []
    if run:
        out.setdefault(run[len(run) // 2], 0.0)
    return out


def find_column_gutters(image: Image.Image, min_col: float = 0.2, rule: float = 0.35, gap: float = 0.15) -> list:
    """x positions where the lower half of the band splits into columns (vertical rule or white gap).

    The ink density of every pixel column is compared with the typical density of the text: a
    thin column much darker than the text is a printed rule, a wide stretch much lighter is a gap.
    Only the rows with text in the lower half of the text are used: full-width headings, a masthead or a table of contents sit on top
    of the columns, never below them (``column_start`` finds where the columns begin). Splits closer
    than ``min_col`` (fraction of the width) to the edge or to each other are dropped.
    """
    dark = np.asarray(normalize_background(image), dtype=np.float64) < 128
    h, w = dark.shape
    # rows with text only: a blank bottom (end of the page) would look like a gap anywhere
    rows = np.flatnonzero(ndimage.uniform_filter1d(dark.mean(axis=1), 5) > 0.02)
    if len(rows) < 20:
        return []
    rows = rows[rows >= (rows[0] + rows[-1]) // 2]  # lower half of the text
    cands = _gutter_candidates(dark[rows].mean(axis=0), w, min_col, rule, gap)
    gutters = []
    for x, _ in sorted(cands.items(), key=lambda kv: -kv[1]):
        if all(abs(x - y) > w * min_col for y in gutters):
            gutters.append(x)
    return sorted(gutters)


def column_start(image: Image.Image, gutters: list, half: int = 4, win: int = 10, cross: float = 0.3) -> int:
    """First row from which the columns run down to the bottom (0 = columns over the whole band).

    Per gutter, a row does not belong to the columns when
    * the gutter is a printed rule (dark in most text rows), the rule is missing in that row and
      there is text right next to it on both sides: above the rule a heading runs across;
    * the gutter is a white gap and the row has ink in it: a line runs across.
    Walking up from the bottom in windows of ``win`` rows, the columns start below the first window
    where at least ``cross`` of the rows do not belong. Returns the height if that is the bottom.
    """
    g = np.asarray(normalize_background(image), dtype=np.float64) < 128
    h = g.shape[0]
    has_text = ndimage.uniform_filter1d(g.mean(axis=1), 5) > 0.02
    outside = np.zeros(h, dtype=bool)
    for x in gutters:
        def band(a, b):
            return ndimage.uniform_filter1d(g[:, max(a, 0):max(b, 1)].any(axis=1).astype(float), 5) > 0.5

        core = band(x - half, x + half + 1)
        # the rule is a thin isolated line; a letter on the gutter position has ink right next to it
        rule_row = core & ~(band(x - 2 * half - 1, x - half - 1) & band(x + half + 2, x + 2 * half + 2))
        both_sides = band(x - 6 * half, x - half - 2) & band(x + half + 2, x + 6 * half)
        if rule_row[has_text].mean() > 0.6:  # printed rule: no rule there, text on both sides
            outside |= has_text & ~rule_row & both_sides
        else:  # white gap
            outside |= core
    start = h
    for top in range((h - 1) // win * win, -1, -win):
        if outside[top:top + win].mean() >= cross:
            break
        start = top
    if 0 < start < h and g[:start].mean() < 0.01:  # only blank margin above
        start = 0
    return start


def split_columns(image: Image.Image, min_height: float = 0.3, **kw) -> list:
    """Reading-order blocks: the full-width part on top (if any), then every column left to right.

    Without gutters, or when the columns cover less than ``min_height`` of the band, the image is
    returned whole.
    """
    gutters = find_column_gutters(image, **kw)
    if not gutters:
        return [image]
    y0 = column_start(image, gutters)
    if image.height - y0 < min_height * image.height:
        return [image]
    xs = [0, *gutters, image.width]
    top = [image.crop((0, 0, image.width, y0))] if y0 > 20 else []
    return top + [image.crop((a, y0, b, image.height)) for a, b in zip(xs, xs[1:])]
