import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("eval_historical", ROOT / "scripts" / "eval_historical.py")
eh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eh)

from evaluate import evaluate_retrieval  # noqa: E402

KEYS = ["hit_at_1", "hit_at_5", "mrr"]


def _row(h1, h5, mrr, decade):
    return {"hit_at_1": h1, "hit_at_5": h5, "mrr": mrr, "decade": decade}


ROWS = [
    _row(1.0, 1.0, 1.0, 1780),
    _row(0.0, 1.0, 0.5, 1780),
    _row(0.0, 0.0, 0.0, 1790),
    _row(1.0, 1.0, 1.0, None),  # keine Scan-ID: zählt nur gesamt
]


def test_aggregate_overall():
    # hit@1 (1+0+0+1)/4, hit@5 (1+1+0+1)/4, mrr (1+0.5+0+1)/4
    assert eh.aggregate_metrics(ROWS, KEYS)["overall"] == pytest.approx(
        {"hit_at_1": 0.5, "hit_at_5": 0.75, "mrr": 0.625, "n_queries": 4})


def test_aggregate_per_decade_skips_queries_without_decade():
    by_decade = eh.aggregate_metrics(ROWS, KEYS)["by_decade"]
    assert list(by_decade) == [1780, 1790]
    assert by_decade[1780] == pytest.approx({"hit_at_1": 0.5, "hit_at_5": 1.0, "mrr": 0.75, "n_queries": 2})
    assert by_decade[1790] == pytest.approx({"hit_at_1": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "n_queries": 1})


def test_aggregate_without_any_decade_has_empty_groups():
    agg = eh.aggregate_metrics([_row(1.0, 1.0, 1.0, None)], KEYS)
    assert agg["by_decade"] == {}
    assert eh.flatten_metrics(agg) == {"hit_at_1": 1.0, "hit_at_5": 1.0, "mrr": 1.0, "n_queries": 1}


def test_aggregate_rejects_empty_input():
    with pytest.raises(ValueError):
        eh.aggregate_metrics([], KEYS)


def test_flatten_metric_names():
    flat = eh.flatten_metrics(eh.aggregate_metrics(ROWS, KEYS))
    assert flat["hit_at_1"] == 0.5
    assert flat["hit_at_1_1780"] == 0.5
    assert flat["mrr_1780"] == 0.75
    assert flat["n_queries_1790"] == 1
    assert set(flat) == {f"{k}{s}" for k in [*KEYS, "n_queries"] for s in ["", "_1780", "_1790"]}


@pytest.mark.parametrize("ids, expected", [
    (["1780-10-21_01-00004"], 1780),
    (["1815-06-03_01-00002", "1790-01-01_01-00001"], 1810),  # nur die erste ID zählt
    (["a1b2c3"], None),  # moderne Artikel-ID
    (["1780-10-21_01-0004"], None),  # Stamm zu kurz
    ([], None),
])
def test_decade_of(ids, expected):
    assert eh.decade_of(ids) == expected


def test_first_relevant_rank_counts_deduplicated_articles():
    results = [{"article_id": a} for a in ["x", "x", "y", "z", "y"]]
    assert eh.first_relevant_rank(results, ["z"]) == 3
    assert eh.first_relevant_rank(results, ["q"]) is None
    assert eh.first_relevant_rank([], ["z"]) is None


def test_first_relevant_rank_is_consistent_with_mrr():
    results = [{"article_id": a} for a in ["x", "x", "y", "z"]]
    assert evaluate_retrieval(results, ["z"], k=5)["mrr"] == pytest.approx(1 / eh.first_relevant_rank(results, ["z"]))
