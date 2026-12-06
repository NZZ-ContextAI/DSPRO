"""OCR post-correction with a small text-only LLM (local Ollama server).

The model gets OCR text in chunks of a few lines and returns the same lines with reading errors
fixed. It does not see the image, so it can only repair characters that the context makes obvious;
what the OCR missed or read in the wrong order stays wrong. The prompt asks to keep the historical
spelling (no modernisation) and the line breaks.

Guards against the typical failures of small models:
* a chunk whose answer differs too much from the input (similarity below ``min_sim``, i.e. the
  model rewrote, summarised, translated or hallucinated) is left uncorrected;
* chunks that are mostly noise (masthead ornaments, < ``min_letters`` letters) are not sent at all.
"""
import json
import re
import time
import urllib.request

from rapidfuzz.distance import Levenshtein

SYSTEM = """Du bist ein Korrektor für OCR-Text aus der Zürcher Zeitung ({year}, Frakturdruck).
Der Benutzer schickt dir OCR-Text. Du antwortest ausschliesslich mit demselben Text, in dem offensichtliche Lesefehler der Texterkennung korrigiert sind (falsche, fehlende oder vertauschte Buchstaben, z.B. "Regieruug" -> "Regierung").

Regeln:
- Behalte die historische Rechtschreibung genau bei (z.B. "seyn", "Theil", "bey", "Jenner"). NICHT modernisieren, keine Wörter ergänzen.
- Ändere Namen, Orte, Zahlen und Daten nur, wenn der Fehler eindeutig ist.
- Gleiche Zeilen und Zeilenumbrüche, Worttrennungen am Zeilenende ("Einwoh-") bleiben.
- Unklare Stellen lässt du unverändert stehen.
- Keine Erklärungen, keine Anführungszeichen, keine Einleitung: nur der Text."""


def ollama_chat(model: str, system: str, text: str, think: bool = False,
                url: str = "http://localhost:11434", timeout: int = 600) -> str:
    body = {"model": model, "stream": False, "think": think,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 4096}}
    req = urllib.request.Request(f"{url}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]


def _clean(answer: str) -> str:
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
    answer = answer.rsplit("<channel|>", 1)[-1].strip()  # gemma4 leaks its reasoning before this
    answer = re.sub(r"^```\w*\n|\n```$", "", answer).strip()  # code fences
    return answer


def chunks(text: str, lines: int = 20) -> list:
    rows = text.split("\n")
    return ["\n".join(rows[i:i + lines]) for i in range(0, len(rows), lines)]


def correct(text: str, model: str, year: int, think: bool = False, chat=ollama_chat, lines: int = 20,
            min_sim: float = 0.8, min_letters: float = 0.5) -> tuple:
    """Corrected ``text`` and stats ``{"chunks", "sent", "rejected", "seconds"}``."""
    out, stats = [], {"chunks": 0, "sent": 0, "rejected": 0, "seconds": 0.0}
    for chunk in chunks(text, lines):
        stats["chunks"] += 1
        letters = sum(c.isalpha() for c in chunk)
        if not chunk.strip() or letters < min_letters * len(chunk.replace(" ", "").replace("\n", "")):
            out.append(chunk)
            continue
        t0 = time.time()
        answer = _clean(chat(model, SYSTEM.format(year=year), chunk, think=think))
        stats["seconds"] += time.time() - t0
        stats["sent"] += 1
        if Levenshtein.normalized_similarity(chunk, answer) < min_sim:
            stats["rejected"] += 1
            out.append(chunk)
        else:
            out.append(answer)
    return "\n".join(out), stats


def word_changes(before: str, after: str, reference: str) -> dict:
    """How many changed words were right before / are right after (by the reference's word set).

    ``fixed``: wrong -> right, ``broken``: right -> wrong, ``other``: wrong -> still wrong (or right
    -> other right word). An approximation: a word counts as right if it occurs in the reference.
    """
    from difflib import SequenceMatcher

    ref = set(reference.split())
    a, b = before.split(), after.split()
    res = {"fixed": 0, "broken": 0, "other": 0}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        for old, new in zip(a[i1:i2], b[j1:j2]):
            was, now = old in ref, new in ref
            res["fixed" if now and not was else "broken" if was and not now else "other"] += 1
    return res
