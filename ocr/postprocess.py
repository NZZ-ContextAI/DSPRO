"""Rule-based post-correction of a VLM transcription, using the NZZ OCR as a second opinion.

The VLM (Qwen) reads most words right, but sometimes modernises a spelling ('leztern' ->
'letztern', 'andrer' -> 'anderer') or misreads a word ('Völker' -> 'Böller'). The NZZ OCR has
other, more random errors. Where both align word by word and disagree, the word that is more
frequent in the whole NZZ OCR corpus wins: real historical spellings recur thousands of times,
random OCR garbage rarely. Punctuation and line layout always stay as the VLM wrote them.
"""
import collections
import difflib
import re
from pathlib import Path

_TOKEN = re.compile(r"\S+")
_CORE = re.compile(r"^(\W*)(.*?)([\W]*)$", re.S)  # leading punctuation, word, trailing punctuation/hyphen
_WORD = re.compile(r"[^\W\d_]+")
_SPACE_BEFORE_PUNCT = re.compile(r"(?<=\w) +(?=[,.;:!?](?:\s|$))")


def build_lexicon(txt_files) -> collections.Counter:
    """Word frequencies (letters only, length > 1) over OCR text files."""
    lex = collections.Counter()
    for f in txt_files:
        lex.update(w for w in _WORD.findall(Path(f).read_text(encoding="utf-8", errors="replace")) if len(w) > 1)
    return lex


def _split(token: str):
    return _CORE.match(token).groups()


def fix_punct_spacing(text: str) -> str:
    """'haben :' -> 'haben:' (the VLM often puts a space before punctuation; the print has none)."""
    return _SPACE_BEFORE_PUNCT.sub("", text)


def vote_with_ocr(text: str, ocr: str, lexicon, ratio: float = 3.0, min_count: int = 5,
                  exclude: collections.Counter = None) -> tuple:
    """Replace VLM words by the aligned OCR word when the OCR word is clearly more frequent.

    Only 1:1 aligned word pairs whose letters differ are considered. ``exclude`` holds word counts
    to subtract from ``lexicon`` (e.g. the OCR of the same page, so a word does not vote for itself).
    Returns ``(new_text, changes)`` with ``changes`` a list of ``(vlm_word, ocr_word)``.
    """
    exclude = exclude or {}

    def freq(w):
        return max(lexicon.get(w, 0) - exclude.get(w, 0), 0)

    spans = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
    vw, ow = [s[2] for s in spans], ocr.split()
    replace = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, vw, ow, autojunk=False).get_opcodes():
        if tag != "replace" or i2 - i1 != j2 - j1:
            continue
        for a, b in zip(range(i1, i2), range(j1, j2)):
            pre, core, post = _split(vw[a])
            ocore = _split(ow[b])[1]
            if not core or not ocore or core == ocore or not _WORD.fullmatch(ocore):
                continue
            if freq(ocore) >= min_count and freq(ocore) >= ratio * max(freq(core), 1):
                replace[a] = (pre + ocore + post, (core, ocore))
    out, last, changes = [], 0, []
    for k, (s, e, tok) in enumerate(spans):
        out.append(text[last:s])
        if k in replace:
            out.append(replace[k][0])
            changes.append(replace[k][1])
        else:
            out.append(tok)
        last = e
    out.append(text[last:])
    return "".join(out), changes


def postprocess(text: str, ocr: str = None, lexicon=None, exclude=None, **vote_kw) -> str:
    text = fix_punct_spacing(text)
    if ocr and lexicon is not None:
        text, _ = vote_with_ocr(text, ocr, lexicon, exclude=exclude, **vote_kw)
    return text
