import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_chunk_size import dense_search, embed_cached, page_scores, page_year, parse_size  # noqa: E402


def test_parse_size():
    assert parse_size("200/50") == (200, 50)
    with pytest.raises(ValueError):
        parse_size("50/50")


def test_dense_search_is_exact_and_sorted():
    m = np.eye(4, dtype=np.float32)
    q = np.array([[0.1, 0.9, 0.5, 0.0], [1, 0, 0.2, 0.1]], dtype=np.float32)
    assert dense_search(q, m, 3).tolist() == [[1, 2, 0], [0, 2, 3]]


def test_page_scores_take_best_relevant_page():
    assert page_scores(["a", "b", "c"], ["c", "b"]) == {"hit_at_1": 0.0, "hit_at_5": 1.0, "mrr": 0.5}


def test_embed_cached_reuses_parts(tmp_path):
    class Model:
        calls = 0

        def encode(self, texts, **kw):
            self.calls += 1
            return np.ones((len(texts), 2))

    m = Model()
    assert embed_cached(m, ["a", "b"], tmp_path / "x").shape == (2, 2)
    embed_cached(m, ["a", "b"], tmp_path / "x")
    assert m.calls == 1
    with pytest.raises(SystemExit):
        embed_cached(m, ["a"], tmp_path / "x")


def test_page_year_handles_both_file_names():
    assert page_year("1784-05-05_02-00001") == 1784
    assert page_year("nzz_18120121_0_0_4") == 1812
