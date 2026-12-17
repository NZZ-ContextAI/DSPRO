"""Historische Schreibweisen (1780–1815) auf heutige abbilden: Regeln + Wortschatz-Kontrolle (#33).

Reine Regeln übergeneralisieren (th→t macht aus «Thron» «Tron»). Eine Änderung gilt deshalb nur, wenn
das Ergebnis im Wortschatz der modernen NZZ vorkommt und das Original dort (fast) nicht. Aus dem
historischen Vokabular entsteht so einmalig eine Tabelle alt → neu; angewendet wird nur die Tabelle.

Nur für die Suche gedacht: Der angezeigte Text und Zitate behalten die Schreibweise der Quelle.

    python src/normalize.py            # Tabelle aus ChromaDB bauen -> SPELLING_MAP
"""
import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from config import CHROMA_COLLECTION, CHROMA_COLLECTION_HISTORICAL, CHROMA_PATH, SPELLING_MAP

WORD = re.compile(r"[^\W_]+")

# (Name, Muster, Ersatz) auf kleingeschriebenen Wörtern, in denen ß schon ss ist
RULES = [(name, re.compile(pattern), repl) for name, pattern, repl in [
    ("th→t",      r"th",                 "t"),      # Theil, Rath, thun
    ("dt→t",      r"dt",                 "t"),      # todt, getödtet
    ("ey→ei",     r"ey",                 "ei"),     # bey, seyn, Freyheit
    ("ay→ai",     r"ay",                 "ai"),     # May
    ("y→i",       r"y",                  "i"),      # Tyrol
    ("c→k",       r"c(?![hk])",          "k"),      # Canzley, Congress
    ("c→z",       r"c(?=[eiäy])",        "z"),      # Officier
    ("ck→k",      r"ck",                 "k"),      # Artickel
    ("k→ck",      r"(?<!c)k",            "ck"),
    ("ir→ier",    r"ir(?=(t|te|ten|tem|ter|tes|en|end|ende|enden|ung|ungen)$)", "ier"),  # passirt
    ("ie→i",      r"ie",                 "i"),      # gieng, giebt
    ("i→ie",      r"i(?!e)",             "ie"),     # dis, vil
    ("ä→e",       r"ä",                  "e"),      # Gränze
    ("e→ä",       r"e",                  "ä"),      # nemlich
    ("zt→tzt",    r"(?<!t)z(?=t)",       "tz"),     # jezt, sezt
    ("z→tz",      r"(?<=[aeiouäöü])z",   "tz"),     # Plaz
    ("aa→a",      r"aa",                 "a"),      # Waaren
    ("ee→e",      r"ee",                 "e"),
    ("oo→o",      r"oo",                 "o"),
    ("oh→o",      r"oh",                 "o"),      # Pohlen
    ("^ue→ü",     r"^ue",                "ü"),      # Uebergang (Umlaut-Versal)
    ("^oe→ö",     r"^oe",                "ö"),      # Oesterreich
    ("^ae→ä",     r"^ae",                "ä"),      # Aegypten
    ("oestr→österr", r"^(oe|ö)str(?=eich)", "österr"),
    ("niss→nis",  r"niss$",              "nis"),    # Verhältniß
    ("nn→n",      r"nn$",                "n"),      # darinn, Kaiserinn
    ("s→ss",      r"(?<!s)s(?!s)",       "ss"),     # blos
    ("tt→t",      r"tt",                 "t"),      # brittisch
    ("t→tt",      r"(?<!t)t(?!t)",       "tt"),     # Mitwoch
    ("ff→f",      r"ff",                 "f"),
    ("ll→l",      r"ll",                 "l"),      # alliirt
    ("ph→f",      r"ph",                 "f"),      # Westphalen
    ("ii→ii",     r"iir",                "iier"),   # alliirten
]]

# Wörter, die keine Schreibregel erreicht (kurz gehalten)
LEXICAL = {"itzt": "jetzt", "izt": "jetzt", "jenner": "januar", "jänner": "januar", "hornung": "februar",
           "buonaparte": "bonaparte", "nro": "nr"}

MAX_RULES = 3       # Verhältniß... höchstens drei Regeln pro Wort (z. B. Canzley: c→k, ey→ei)
MIN_TARGET = 20     # so oft muss die neue Form in der modernen NZZ stehen
MIN_RATIO = 10      # und so viel häufiger sein als die alte Form

# Regeln, die oft ein anderes echtes Wort treffen (wiesen→wissen, Heer→her, Mähren→mehren): nur für
# Wörter, die es in der modernen NZZ praktisch nicht gibt, nicht für sehr kurze, und nur eine davon pro Wort
WEAK = {"ä→e", "e→ä", "i→ie", "ie→i", "s→ss", "ee→e", "aa→a", "oo→o", "oh→o", "nn→n", "tt→t", "t→tt", "ll→l",
        "ff→f", "k→ck", "ck→k", "z→tz", "ir→ier", "y→i"}
WEAK_MAX_KNOWN = 15
WEAK_MIN_LENGTH = 4
KEEP = {"wider", "denn", "kommissarien", "commissarien"}  # eigene Wörter, die eine Regel trotzdem trifft


def base_form(word: str) -> str:
    """Kleinschreibung und ß→ss (Schweizer Schreibung, wie im modernen Bestand)."""
    return word.lower().replace("ß", "ss")


def candidates(word: str, max_rules: int = MAX_RULES) -> dict:
    """Alle Formen, die mit höchstens ``max_rules`` Regeln erreichbar sind: ``{form: (regeln)}``."""
    found = {word: ()}
    frontier = [word]
    for _ in range(max_rules):
        step = []
        for form in frontier:
            for name, pattern, repl in RULES:
                # jede Fundstelle einzeln und alle zusammen
                variants = {pattern.sub(repl, form)}
                variants |= {form[:m.start()] + repl + form[m.end():] for m in pattern.finditer(form)}
                for new in variants:
                    if new not in found:
                        found[new] = found[form] + (name,)
                        step.append(new)
        frontier = step
    return found


def modern_form(word: str, modern: Counter) -> tuple:
    """(neue Form, Regeln) für ein altes Wort in Grundform, oder ``None``, wenn nichts sicher passt.

    Wenige Regeln gehen vor; bei gleich vielen gewinnt die häufigere moderne Form.
    """
    if word in LEXICAL:
        return LEXICAL[word], ("lexikon",)
    if len(word) < 3 or word in KEEP:
        return None
    weak_ok = len(word) >= WEAK_MIN_LENGTH and modern[word] <= WEAK_MAX_KNOWN
    need = max(MIN_TARGET, MIN_RATIO * modern[word])
    hits = [(len(rules), -modern[form], form, rules)
            for form, rules in candidates(word).items() if rules and modern[form] >= need and len(form) > 2
            and sum(r in WEAK for r in rules) <= weak_ok]
    if not hits:
        return None
    _, _, form, rules = min(hits)
    return form, rules


def build_map(historical: Counter, modern: Counter, min_count: int = 3) -> dict:
    """Tabelle ``{alt: [neu, [regeln], anzahl]}`` für alle Wörter, die im historischen Bestand vorkommen."""
    table = {}
    for word, n in historical.most_common():
        if n < min_count:
            break
        hit = modern_form(word, modern)
        if hit:
            table[word] = [hit[0], list(hit[1]), n]
    return table


@lru_cache(maxsize=4)
def load_map(path: str = SPELLING_MAP) -> dict:
    """``{alt: neu}``; leer, wenn die Tabelle noch nicht gebaut ist."""
    p = Path(path)
    return {k: v[0] for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}


def tokenize(text: str, spelling: dict = None) -> list:
    """Suchwörter ohne Satzzeichen, ß→ss und (mit ``spelling``) in heutiger Schreibweise."""
    words = [base_form(w) for w in WORD.findall(text)]
    return [spelling.get(w, w) for w in words] if spelling else words


def normalize_text(text: str, spelling: dict) -> str:
    """Fliesstext mit heutiger Schreibweise; Satzzeichen und Grossschreibung am Wortanfang bleiben."""
    def sub(m):
        word = m.group()
        new = spelling.get(base_form(word), word.replace("ß", "ss"))
        return new[0].upper() + new[1:] if word[0].isupper() else new
    return WORD.sub(sub, text)


def vocabulary(collection, batch_size: int = 5000) -> Counter:
    words = Counter()
    for offset in range(0, collection.count(), batch_size):
        for doc in collection.get(limit=batch_size, offset=offset, include=["documents"])["documents"]:
            words.update(w for w in tokenize(doc) if w.isalpha())
    return words


def main() -> None:
    import chromadb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(SPELLING_MAP))
    args = ap.parse_args()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    table = build_map(vocabulary(client.get_collection(CHROMA_COLLECTION_HISTORICAL)),
                      vocabulary(client.get_collection(CHROMA_COLLECTION)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(table):,} Schreibweisen -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
