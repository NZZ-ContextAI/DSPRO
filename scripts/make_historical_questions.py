"""Synthetic questions in modern German for silver pages (local LLM), as a stand-in query set.

One question per page whose answer is on that page. Used where many queries are needed (spelling
normalization, chunk size). It does not replace the reviewed set of #37: the questions are LLM-made and
other pages may answer them too. The output contains NZZ content: keep it local, do not commit.

    python scripts/make_historical_questions.py --out data/eval/answers/questions_synthetic.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

PROMPT = """Unten steht eine Seite der Zürcher Zeitung vom {date} in alter Rechtschreibung.
Wähle die konkreteste Nachricht der Seite und formuliere dazu EINE Frage, wie sie eine heutige Journalistin in ein Suchfeld eintippt.

Regeln:
- heutiges Deutsch und heutige Schreibweise, eigene Worte, keine Formulierungen aus dem Text kopieren
- ohne Kenntnis der Seite verständlich: nenne Person, Ort oder Ereignis und das Jahr {year}
- nicht nach «dem Text», «der Seite» oder «der Zeitung» fragen
- die Antwort steht eindeutig auf der Seite
- keine Inserate, Preise oder Verwaltungsangaben der Zeitung, wenn es Nachrichten gibt

Antworte nur mit JSON: {{"frage": "...", "antwort": "kurze Antwort in einem Satz", "beleg": "wörtliche Stelle aus der Seite, höchstens 30 Wörter"}}

Seite:
{text}"""


def parse_answer(raw: str):
    """The last JSON object of an LLM answer with all three fields, else ``None``."""
    for m in reversed(re.findall(r"\{[^{}]*\}", raw, flags=re.S)):
        try:
            rec = json.loads(m)
        except json.JSONDecodeError:
            continue
        if all(isinstance(rec.get(k), str) and rec[k].strip() for k in ("frage", "antwort", "beleg")):
            return rec
    return None


def main() -> None:
    import ollama

    from eval_ocr_quality import DEFAULT_SILVER, silver_pages

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silver", type=Path, default=DEFAULT_SILVER)
    ap.add_argument("--model", default="gemma4:latest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    done = set()
    if args.out.exists():  # resumable
        done = {json.loads(line)["relevant_article_ids"][0] for line in args.out.open(encoding="utf-8")}
    pages = [p for p in silver_pages(args.silver) if p["file"] not in done][:args.limit]
    with args.out.open("a", encoding="utf-8") as f:
        for i, p in enumerate(pages, 1):
            r = ollama.chat(model=args.model, think=True, keep_alive="10m",
                            options={"temperature": 0.2, "num_ctx": 12288, "num_predict": 3000, "seed": 0},
                            messages=[{"role": "user", "content": PROMPT.format(
                                date=p["file"][:10], year=p["year"], text=p["text"])}])
            rec = parse_answer(r.message.content)
            if rec is None:
                print(f"{i}/{len(pages)} {p['file']}: no valid answer", flush=True)
                continue
            f.write(json.dumps({"query": rec["frage"].strip(), "relevant_article_ids": [p["file"]],
                                "expected_answer": rec["antwort"].strip(), "evidence": rec["beleg"].strip(),
                                "source": f"synthetic:{args.model}"}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(pages)} {p['file']} {r.total_duration / 1e9:.0f}s", flush=True)


if __name__ == "__main__":
    main()
