import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_normalization import bootstrap_diff  # noqa: E402
from normalize import build_map, modern_form, normalize_text, tokenize  # noqa: E402

MODERN = Counter({w: 5000 for w in ["sein", "teil", "kanzlei", "jetzt", "ging", "grenze", "österreich", "passiert",
                                    "verhältnis", "wissen", "her", "wieder", "bei", "waren"]}
                 | {"thron": 300, "wiesen": 1000, "heer": 1000, "wider": 400})


@pytest.mark.parametrize("old,new", [
    ("seyn", "sein"), ("theil", "teil"), ("canzley", "kanzlei"), ("jezt", "jetzt"), ("gieng", "ging"),
    ("gränze", "grenze"), ("oestreich", "österreich"), ("passirt", "passiert"), ("verhältniss", "verhältnis")])
def test_old_spelling(old, new):
    assert modern_form(old, MODERN)[0] == new


@pytest.mark.parametrize("word", ["thron", "wiesen", "heer", "wider", "zürich", "ab"])
def test_real_words_stay(word):
    assert modern_form(word, MODERN) is None


def test_build_map_skips_rare_words():
    table = build_map(Counter({"seyn": 10, "theil": 2}), MODERN)
    assert table == {"seyn": ["sein", ["ey→ei"], 10]}


def test_tokenize_strips_punctuation_and_eszett():
    assert tokenize("Daß Paris?") == ["dass", "paris"]
    assert tokenize("Seyn, Theil!", {"seyn": "sein"}) == ["sein", "theil"]


def test_normalize_text_keeps_case_and_punctuation():
    assert normalize_text("Der Theil, groß zu seyn.", {"theil": "teil", "seyn": "sein"}) == "Der Teil, gross zu sein."


def test_bootstrap_diff():
    mean, lo, hi = bootstrap_diff([0, 0, 1, 1], [1, 1, 1, 1])
    assert mean == 0.5 and lo <= 0.5 <= hi
