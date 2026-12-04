"""Comparing several transcriptions of the same scan tile.

Three signals, from most to least objective:

1. ``score_against_gold``: error rates against a hand-corrected transcription of the tile (gold).
   The only real accuracy measure; needs manual work, so it is done for a small subset of tiles.
2. ``rank_candidates``: an LLM judge sees the tile image and all candidates (anonymised, shuffled)
   and ranks them. Scales to every tile, but a judge may prefer its own model's style.
3. ``agreement``: pairwise CER between sources. Says how different they are, not who is right.
"""
import json
import random
import re

from .text import cer, line_cer, wer

RANK_PROMPT = (
    "The image is part of a page of the Neue Zürcher Zeitung (1780-1815), printed in German "
    "black-letter (Fraktur) type. Below are {n} candidate transcriptions of the text in the image. "
    "Judge them only by how faithfully they reproduce what is printed: penalise wrong, missing, "
    "invented or repeated words and characters, and modernised or 'corrected' historical "
    "spellings. Ignore line breaks, hyphenation, long s vs. s, and the reading order of columns.\n\n"
    "{candidates}\n\n"
    "Answer with JSON only, best candidate first, for example:\n"
    '{{"ranking": [2, 1, 3], "scores": {{"1": 6, "2": 9, "3": 3}}}}\n'
    "where scores are 0-10 (10 = no visible error)."
)


def score_against_gold(gold: str, hyp: str) -> dict:
    """Error rates of ``hyp`` against the gold transcription of the same tile.

    ``cer``/``wer`` compare the texts in order. ``recall_cer`` matches every gold line in the
    hypothesis (missing or misread text), ``precision_cer`` matches every hypothesis line in the
    gold (invented or duplicated text); both ignore reading order.
    """
    return {
        "cer": cer(gold, hyp, norm=True),
        "wer": wer(gold, hyp, norm=True),
        "recall_cer": line_cer(gold.splitlines(), hyp, min_len=4),
        "precision_cer": line_cer(hyp.splitlines(), gold, min_len=4),
    }


def score_page_against_lines(gt_lines, hyp: str) -> dict:
    """Page-level scores against line-based ground truth whose line order may differ from ``hyp``.

    Only the order-independent rates make sense here: the GT lines follow the annotators'
    region order, the hypothesis the model's reading order.
    """
    return {
        "recall_cer": line_cer(gt_lines, hyp),
        "precision_cer": line_cer(hyp.splitlines(), "\n".join(gt_lines)),
    }


def _format_candidates(texts) -> str:
    return "\n\n".join(f"=== Candidate {i} ===\n{t}" for i, t in enumerate(texts, 1))


def parse_ranking(answer: str, n: int):
    """Return (ranking, scores) with 1-based candidate numbers, or (None, None) if unusable."""
    m = re.search(r"\{.*\}", answer, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return None, None
    ranking = data.get("ranking")
    if not isinstance(ranking, list):
        return None, None
    try:
        ranking = [int(r) for r in ranking]
    except (TypeError, ValueError):
        return None, None
    if sorted(ranking) != list(range(1, n + 1)):
        return None, None
    scores = {}
    for k, v in (data.get("scores") or {}).items():
        try:
            scores[int(k)] = float(v)
        except (TypeError, ValueError):
            pass
    return ranking, scores


def rank_candidates(judge, image, candidates: dict, orders: int = 2, seed: int = 0,
                    max_new_tokens: int = 4000) -> dict:
    """Let ``judge`` rank ``candidates`` ({source: text}) for one tile image.

    Each round shows the candidates in a different shuffled order with neutral numbers, so the
    judge sees neither source names nor a fixed position. Returns per source the mean rank
    (1 = best) and mean score over the rounds that parsed, plus the raw rounds.
    """
    names = sorted(candidates)
    rng = random.Random(seed)
    rounds = []
    for _ in range(orders):
        order = names[:]
        rng.shuffle(order)
        prompt = RANK_PROMPT.format(n=len(order), candidates=_format_candidates(candidates[s] for s in order))
        answer = judge.generate(prompt, [image], max_new_tokens=max_new_tokens)
        ranking, scores = parse_ranking(answer, len(order))
        rounds.append({"order": order, "ranking": ranking, "scores": scores, "raw": None if ranking else answer})
    ok = [r for r in rounds if r["ranking"]]
    out = {"rounds": rounds, "rank": {}, "score": {}}
    for s in names:
        if not ok:
            break
        ranks = [r["ranking"].index(r["order"].index(s) + 1) + 1 for r in ok]
        out["rank"][s] = sum(ranks) / len(ranks)
        sc = [r["scores"][r["order"].index(s) + 1] for r in ok if r["order"].index(s) + 1 in r["scores"]]
        out["score"][s] = sum(sc) / len(sc) if sc else None
    return out


def agreement(texts: dict) -> dict:
    """Pairwise CER between sources, ``{(a, b): cer(a as reference, b)}`` for a < b."""
    names = sorted(texts)
    return {(a, b): cer(texts[a], texts[b], norm=True) for i, a in enumerate(names) for b in names[i + 1:]}
