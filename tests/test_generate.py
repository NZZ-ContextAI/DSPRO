import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate import NO_ANSWER, _load_prompt, build_messages, expand_neighbours, join_overlapping  # noqa: E402


def chunk(corpus):
    return {"article_id": corpus, "chunk_index": 0, "chunk_text": "Text", "title": "T", "corpus": corpus}


def test_historical_sources_use_the_question_answer_prompt():
    for chunks in ([chunk("historical")], [chunk("modern"), chunk("historical")]):
        system, user = build_messages("Was geschah 1798?", chunks)
        assert system["content"].startswith(_load_prompt("system_prompt_historical.md"))
        assert user["content"].endswith("Frage: Was geschah 1798?")


def test_mixed_rule_only_with_modern_sources():
    only_old, = build_messages("x", [chunk("historical")])[:1]
    mixed, = build_messages("x", [chunk("modern"), chunk("historical")])[:1]
    assert "Früher" not in only_old["content"] and "Früher" in mixed["content"]


def test_modern_sources_keep_the_overview_prompt():
    system, user = build_messages("Was geschah?", [chunk("modern")])
    assert system["content"] == _load_prompt("system_prompt.md")
    assert user["content"].count("Frage: ") == 1


def test_join_overlapping_drops_the_repeated_words():
    assert join_overlapping("a b c d", "c d e") == "a b c d e"
    assert join_overlapping("a b", "x y") == "a b x y"


def test_expand_neighbours_reads_around_the_hit_once_per_page():
    words = {0: "a b c", 1: "c d e", 2: "e f g", 5: "x y z"}

    class Collection:
        def get(self, ids, include):
            hits = [(i, "T. " + words[int(i.rsplit("-", 1)[1])]) for i in ids if int(i.rsplit("-", 1)[1]) in words]
            return {"ids": [i for i, _ in hits], "documents": [d for _, d in hits]}

    def hit(n, corpus="historical"):
        return {"article_id": "p", "chunk_index": n, "chunk_text": "T. " + words[n], "title": "T",
                "corpus": corpus, "similarity_score": n}

    out = expand_neighbours([hit(1), hit(5)], Collection(), neighbours=1)
    assert len(out) == 1 and out[0]["similarity_score"] == 1
    assert out[0]["chunk_text"] == "a b c d e f g [...] x y z"
    modern = [hit(1, "modern")]
    assert expand_neighbours(modern, Collection()) == modern


def test_refusal_wording_matches_the_prompt():
    assert NO_ANSWER in _load_prompt("system_prompt_historical.md")
