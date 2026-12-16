"""Quality of the LLM answers on the historical pages (#40): small sample, LLM judge plus human sheet.

For every question: retrieve as in production, generate the answer, let a *different* local LLM judge it
against the retrieved pages and the expected answer, and write a sheet for a human second opinion.

* ``faithful``  2 = every statement is in the sources, 1 = minor error or addition, 0 = invented or contradicted
* ``correct``   2 = question answered correctly, 1 = partly, 0 = wrong or not answered (answerable questions only)
* ``abstained`` the answer says that the sources do not contain it (wanted for unanswerable questions)

The output contains NZZ content: keep it local, do not commit.

    python scripts/eval_answers.py --questions data/eval/answers/questions_eval.jsonl --mlflow
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (CHROMA_COLLECTION_HISTORICAL, CHROMA_PATH, EVAL_TOP_K_FINAL, EVAL_TOP_K_RETRIEVAL,  # noqa: E402
                    LLM_MODEL, MLFLOW_TRACKING_URI, RRF_K)

JUDGE_PROMPT = """Du prüfst die Antwort eines Recherchesystems streng und nüchtern.

FRAGE: {question}

ERWARTETE ANTWORT: {expected}

QUELLEN, die das System hatte (Zürcher Zeitung 1780–1815, OCR-Text in alter Rechtschreibung):
{context}

ANTWORT DES SYSTEMS:
{answer}

Bewerte:
- "faithful": 2 = jede inhaltliche Aussage der Antwort steht so in den Quellen; 1 = kleine Ungenauigkeit oder Ergänzung; 0 = etwas Wesentliches ist erfunden oder widerspricht den Quellen. Prüfe nur gegen die QUELLEN, nicht gegen dein Wissen.
- "correct": 2 = die Frage ist im Sinn der erwarteten Antwort beantwortet; 1 = teilweise; 0 = falsch oder nicht beantwortet.
- "abstained": true, wenn die Antwort klar sagt, dass die Quellen die Frage nicht beantworten, sonst false.
- "reason": ein Satz; nenne bei faithful < 2 die falsche Aussage.

Antworte nur mit JSON: {{"faithful": 0, "correct": 0, "abstained": false, "reason": "..."}}"""


def parse_verdict(raw: str):
    """Last valid verdict in the judge's output, else ``None``."""
    for m in reversed(re.findall(r"\{[^{}]*\}", raw, flags=re.S)):
        try:
            v = json.loads(m)
        except json.JSONDecodeError:
            continue
        if v.get("faithful") in (0, 1, 2) and v.get("correct") in (0, 1, 2) and isinstance(v.get("abstained"), bool):
            return v
    return None


def summarise(rows: list) -> dict:
    """Shares over the judged questions; answerable and unanswerable ones separately."""
    judged = [r for r in rows if r["faithful"] is not None]
    yes = [r for r in judged if r["answerable"]]
    no = [r for r in judged if not r["answerable"]]
    found = [r for r in yes if r["page_found"]]

    def share(group, test):
        return round(sum(map(test, group)) / len(group), 3) if group else None

    return {
        "n_answerable": len(yes), "n_unanswerable": len(no), "n_not_judged": len(rows) - len(judged),
        "page_found": share(yes, lambda r: r["page_found"]),
        "faithful_full": share(judged, lambda r: r["faithful"] == 2),
        "faithful_mostly": share(judged, lambda r: r["faithful"] >= 1),
        "correct_full": share(yes, lambda r: r["correct"] == 2),
        "correct_partly": share(yes, lambda r: r["correct"] >= 1),
        "correct_full_if_page_found": share(found, lambda r: r["correct"] == 2),
        "abstained_unanswerable": share(no, lambda r: r["abstained"]),
        "abstained_answerable": share(yes, lambda r: r["abstained"]),
    }


def main() -> None:
    import chromadb
    import ollama
    import pandas as pd

    from generate import NO_ANSWER, _build_context, expand_neighbours, generate
    from retrieval import build_bm25_index, load_models, retrieve_corpora

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--judge", default="gemma4:latest")
    ap.add_argument("--collection", default=CHROMA_COLLECTION_HISTORICAL)
    ap.add_argument("--prompt", help="prompt file in src/prompts (default: as in production)")
    ap.add_argument("--name", default="today", help="name of the variant (output folder, MLflow run)")
    ap.add_argument("--out", type=Path, default=Path("data/eval/answers"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()
    assert args.judge != LLM_MODEL, "the judge must not rate its own answers"
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)

    questions = [json.loads(x) for x in args.questions.read_text(encoding="utf-8").splitlines() if x.strip()][:args.limit]
    collection = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(args.collection)
    corpora = {"historical": (collection, build_bm25_index(collection, corpus="historical"))}
    model, _ = load_models()
    rows, contexts = [], []
    for i, q in enumerate(questions, 1):
        chunks = retrieve_corpora(q["query"], model, corpora, None, EVAL_TOP_K_RETRIEVAL, EVAL_TOP_K_FINAL, RRF_K)
        chunks = expand_neighbours(chunks, collection)
        pages = list(dict.fromkeys(c["article_id"] for c in chunks))
        rows.append({"query": q["query"], "answerable": bool(q["relevant_article_ids"]),
                     "expected": q["expected_answer"], "evidence": q.get("evidence", ""),
                     "relevant": ";".join(q["relevant_article_ids"]), "retrieved": ";".join(pages),
                     "page_found": bool(set(pages) & set(q["relevant_article_ids"])),
                     "answer": generate(q["query"], chunks, args.prompt)})
        contexts.append(_build_context(chunks))
        print(f"answer {i}/{len(questions)}", flush=True)
    ollama.generate(model=LLM_MODEL, keep_alive=0)  # free the GPU for the judge

    for i, (r, context) in enumerate(zip(rows, contexts), 1):
        prompt = JUDGE_PROMPT.format(question=r["query"], expected=r["expected"], context=context, answer=r["answer"])
        verdict = None
        for seed in range(3):
            raw = ollama.chat(model=args.judge, think=True, keep_alive="5m", messages=[{"role": "user", "content": prompt}],
                              options={"temperature": 0, "seed": seed, "num_ctx": 24576, "num_predict": 4000})
            verdict = parse_verdict(raw.message.content)
            if verdict:
                break
        if r["answer"].strip() == NO_ANSWER:  # fixed wording: no need to ask the judge, who miscounts it
            verdict = {"faithful": 2, "correct": 0, "abstained": True, "reason": "fixed refusal"}
        r.update({k: (verdict or {}).get(k) for k in ("faithful", "correct", "abstained", "reason")},
                 human_faithful="", human_correct="", human_comment="")
        print(f"judge {i}/{len(rows)} {verdict}", flush=True)
        pd.DataFrame(rows).to_csv(out / "answers.csv", index=False)

    result = summarise(rows)
    (out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    parts = [f"# Antworten prüfen ({args.name})\n\n{json.dumps(result, indent=1)}\n"]
    for i, (r, context) in enumerate(zip(rows, contexts), 1):
        parts.append(f"## {i}. {r['query']}\n\n**Erwartet:** {r['expected']}\n\n**Beleg:** {r['evidence']}\n\n"
                     f"**Richtige Seite gefunden:** {r['page_found']} ({r['relevant']})\n\n"
                     f"**Urteil {args.judge}:** faithful {r['faithful']}, correct {r['correct']}, "
                     f"abstained {r['abstained']}. {r['reason']}\n\n{r['answer']}\n\n"
                     f"<details><summary>Quellen</summary>\n\n{context}\n\n</details>\n")
    (out / "answers.md").write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps(result, indent=1))

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("rag-evaluation")
        with mlflow.start_run(run_name=f"answers-{args.name}"):
            mlflow.set_tags({"story": "#40", "corpus": "historical", "stage": "answers"})
            mlflow.log_params({"llm": LLM_MODEL, "judge": args.judge, "collection": args.collection,
                               "questions": args.questions.name, "top_k": EVAL_TOP_K_FINAL,
                               "prompt": args.prompt or "production"})
            mlflow.log_metrics({k: v for k, v in result.items() if v is not None})


if __name__ == "__main__":
    main()
