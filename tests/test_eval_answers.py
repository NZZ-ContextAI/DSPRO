import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_answers import parse_verdict, summarise  # noqa: E402
from make_historical_questions import parse_answer  # noqa: E402


def test_parse_verdict_takes_last_valid():
    raw = 'thought {"faithful": 5}<channel|>```json\n{"faithful": 2, "correct": 1, "abstained": false, "reason": "x"}```'
    assert parse_verdict(raw)["correct"] == 1
    assert parse_verdict("nothing") is None


def test_parse_question_needs_all_fields():
    assert parse_answer('{"frage": "a", "antwort": "b", "beleg": "c"}')["frage"] == "a"
    assert parse_answer('{"frage": "a"}') is None


def test_summarise_separates_unanswerable():
    def row(answerable, found, faithful, correct, abstained):
        return dict(answerable=answerable, page_found=found, faithful=faithful, correct=correct, abstained=abstained)
    s = summarise([row(True, True, 2, 2, False), row(True, False, 1, 0, True), row(False, False, 2, 0, True),
                   row(True, True, None, None, None)])
    assert s["correct_full"] == 0.5 and s["correct_full_if_page_found"] == 1.0
    assert s["abstained_unanswerable"] == 1.0 and s["n_not_judged"] == 1
