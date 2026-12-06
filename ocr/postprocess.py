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


# ─── lexicon correction of classic OCR output ─────────────────────────────────

_LETTERS = "abcdefghijklmnopqrstuvwxyzäöüßABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÜ"
# typical Fraktur OCR confusions that are not a single character edit
_MULTI = [("rn", "m"), ("m", "rn"), ("ii", "ü"), ("ü", "ii"), ("ni", "m"), ("in", "m"), ("ck", "k"), ("tz", "z")]


def _edits1(word: str) -> set:
    """Every string one deletion, substitution, insertion or swap away, plus the multi-char confusions."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    out = {a + b[1:] for a, b in splits if b}
    out |= {a + c + b[1:] for a, b in splits if b for c in _LETTERS}
    out |= {a + c + b for a, b in splits for c in _LETTERS}
    out |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    for x, y in _MULTI:
        i = word.find(x)
        while i >= 0:
            out.add(word[:i] + y + word[i + len(x):])
            i = word.find(x, i + 1)
    out.discard(word)
    return out


def lexicon_correct(text: str, lexicon, exclude: collections.Counter = None, known: int = 20,
                    min_count: int = 50, ratio: float = 20.0, min_len: int = 3) -> tuple:
    """Replace rare OCR words by a frequent lexicon word one edit away.

    A word with at least ``known`` occurrences is left alone (real historical spellings recur).
    Otherwise the most frequent candidate one edit away (``_edits1``) replaces it if it occurs at
    least ``min_count`` times and ``ratio`` times more often than the word itself. Capitalisation
    of the first letter is kept; punctuation, numbers and layout are untouched. ``exclude`` holds
    word counts to subtract from the lexicon (the NZZ OCR of the same page, so it cannot hint).
    Returns ``(new_text, changes)``.
    """
    exclude = exclude or {}
    cache = {}

    def freq(w):
        return max(lexicon.get(w, 0) - exclude.get(w, 0), 0)

    def best(word):
        if word in cache:
            return cache[word]
        own, fix = freq(word), None
        if own < known:  # candidates keep the case of the first letter ("Die" must not become "die")
            cands = [(freq(c), c) for c in _edits1(word) if c[:1].isupper() == word[:1].isupper()]
            f, c = max(cands, default=(0, None))
            if c and f >= min_count and f >= ratio * max(own, 1):
                fix = c
        cache[word] = fix
        return fix

    changes = []

    def sub(m):
        w = m.group()
        if len(w) < min_len:
            return w
        low_form = w[0].lower() + w[1:]
        if freq(w) >= known or (w[0].isupper() and freq(low_form) >= known):  # known, also at a sentence start
            return w
        fix = best(w)
        if fix is None and w[0].isupper() and len(w) > 1:  # sentence start: try the lower-case form
            low = best(low_form)
            fix = low[0].upper() + low[1:] if low else None
        if fix is None:
            return w
        changes.append((w, fix))
        return fix

    return _WORD.sub(sub, text), changes
