"""Rahmt einen Quellenabschnitt im Original-Scan ein.

Die huGO-PDFs tragen eine eigene Textebene mit Wortpositionen. Der Chunk-Text stammt aus einer
anderen OCR (Tesseract, normalisiert), deshalb wird unscharf über Wortpaare abgeglichen.
"""
import re
import unicodedata

import pymupdf

_PREFIX = re.compile(r"^Zürcher Zeitung, [^.]*\d{4}, Seite \d+\.\s*")
_MIN_KEY = 3          # kurze Wörter (der, und, zu) tragen kaum Information
_MIN_HIT_RATIO = 0.3  # so viele Chunk-Wörter müssen gefunden sein, sonst kein Rahmen
_MAX_GAP = 6          # Wörter Abstand, bis ein neuer Bereich beginnt
_MIN_RUN = 6          # kürzere Treffer sind Zufall
_PAD = 3.0
_COLOR = (0.85, 0.1, 0.1)


def _key(word: str) -> str:
    """Vergleichsschlüssel: Kleinbuchstaben ohne Akzente, ſ→s, nur Buchstaben, höchstens 6 Zeichen."""
    w = unicodedata.normalize("NFKD", word.replace("ſ", "s").lower())
    w = "".join(c for c in w if c.isalpha())
    return w[:6]


def _keys(text: str) -> list[str]:
    return [_key(t) for t in text.split()]


def find_spans(chunk_text: str, words: list) -> list[tuple[int, int]]:
    """Wortbereiche (erstes, letztes PDF-Wort) des Abschnitts; leer, wenn nichts passt.

    Ein Chunk kann aus mehreren Stücken bestehen (die OCR hängt Spalten aneinander). Deshalb
    zählt jedes Paar aufeinanderfolgender Wörter, das auch im Chunk vorkommt, und dicht
    beieinanderliegende Treffer bilden einen Bereich.
    """
    chunk = [k for k in _keys(_PREFIX.sub("", chunk_text)) if len(k) >= _MIN_KEY]
    pairs = set(zip(chunk, chunk[1:]))
    sig = [(i, _key(w[4])) for i, w in enumerate(words)]
    sig = [(i, k) for i, k in sig if len(k) >= _MIN_KEY]
    marked = sorted({i for (i, a), (j, b) in zip(sig, sig[1:]) if (a, b) in pairs for i in (i, j)})
    runs, spans = [], []
    for i in marked:
        if runs and i - runs[-1][-1] <= _MAX_GAP:
            runs[-1].append(i)
        else:
            runs.append([i])
    spans = [(r[0], r[-1]) for r in runs if len(r) >= _MIN_RUN]
    covered = sum(len(r) for r in runs if len(r) >= _MIN_RUN)
    return spans if chunk and covered >= _MIN_HIT_RATIO * len(chunk) else []


def _boxes(words: list) -> list:
    """Ein Rechteck pro Textblock, übereinanderliegende Blöcke derselben Spalte zusammengefasst."""
    blocks: dict[int, pymupdf.Rect] = {}
    for w in words:
        r = pymupdf.Rect(w[:4])
        blocks[w[5]] = blocks[w[5]] | r if w[5] in blocks else r
    merged: list = []
    for r in sorted(blocks.values(), key=lambda r: (round(r.x0 / 40), r.y0)):
        last = merged[-1] if merged else None
        overlap = last and min(last.x1, r.x1) - max(last.x0, r.x0) > 0.5 * min(last.width, r.width)
        if overlap and r.y0 - last.y1 < 25:
            merged[-1] = last | r
        else:
            merged.append(r)
    return merged


def highlight(pdf_path, chunk_text: str) -> bytes | None:
    """PDF mit rotem Rahmen um den Abschnitt; None, wenn der Abschnitt nicht gefunden wird."""
    doc = pymupdf.open(pdf_path)
    try:
        for page in doc:
            words = page.get_text("words")
            spans = find_spans(chunk_text, words)
            if not spans:
                continue
            for r in _boxes([w for lo, hi in spans for w in words[lo:hi + 1]]):
                page.draw_rect(r + (-_PAD, -_PAD, _PAD, _PAD), color=_COLOR, width=2)
            return doc.tobytes()
        return None
    finally:
        doc.close()
