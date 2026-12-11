# Historisches Query-Set (1780–1815)

Retrieval-Evaluation für die historische Collection `chunks_historical`.
Datei: `data/eval/ground_truth_historical.jsonl` (lokal, **nicht im Repo**, siehe unten).

## Aufbau

- Grundlage sind die Seiten aus `data/ground_truth/silver_v1/pages/` (Silver-Transkriptionen
  der huGO-Scans, eine `.txt` pro Seite).
- Pro ausgewählter Seite wurden Fragen formuliert, deren Antwort auf dieser Seite steht,
  dazu eine Referenzantwort (`expected_answer`) aus dem Seiteninhalt.
- Die Fragen wurden LLM-gestützt aus den Silver-Transkriptionen entworfen und werden von
  einem zweiten Teammitglied geprüft, was Seiten bevorzugen kann, die die Transkriptionen
  gut wiedergeben.
- Fragen und Antworten sind in **modernem Deutsch** formuliert (keine historische
  Schreibweise wie `ſ`, `seyn`, `bey`), so wie heutige Nutzer:innen fragen würden.
  Damit wird gemessen, ob die Suche die Lücke zwischen moderner Anfrage und
  historischem OCR-Text überbrückt.
- Die Fragen sind über die Jahrzehnte 1780, 1790, 1800 und 1810 verteilt
  (mindestens 10 pro Jahrzehnt).

Format pro Zeile (identisch mit `data/eval/ground_truth.jsonl`):

```json
{"query": "…", "relevant_article_ids": ["1780-10-21_01-00004"], "expected_answer": "…"}
```

## ID-Konvention

`relevant_article_ids` enthält Seiten-IDs der Form `YYYY-MM-DD_NN-NNNNN`
(Regex `^\d{4}-\d{2}-\d{2}_\d{2}-\d{5}$`).

Die ID ist der **Dateistamm des Scans** (`1780-10-21_01-00004.pdf` → `1780-10-21_01-00004`)
und entspricht genau dem Metadatenfeld `article_id` der Chunks in `chunks_historical`
(gesetzt in `src/ingest_historical.py`). Da es für 1780–1815 keine Artikelsegmentierung
gibt, ist die Seite die Retrieval-Einheit; `evaluate.py` vergleicht die `article_id`
der Treffer direkt mit diesen IDs.

## Stand und Einschränkungen

- **Pro Query ist bisher nur eine relevante Seite gelabelt.** Weitere Seiten, die die Frage
  ebenfalls beantworten (z. B. dieselbe Meldung in einer Folgeausgabe), zählen derzeit als
  Fehltreffer. Hit@k und MRR sind dadurch eher unterschätzt.
- **Der zweite Review ist noch offen.** `data/eval/historical_review_sheet.csv` enthält
  dafür die Spalten `reviewer_ok (y/n)`, `reviewer_comment` und
  `extra_relevant_pages_found`. Gefundene Zusatzseiten werden nach dem Review in
  `relevant_article_ids` nachgetragen.

## Ablage und Weitergabe

`ground_truth_historical.jsonl` und `historical_review_sheet.csv` enthalten Inhalte aus dem
NZZ-Archiv und fallen unter die Bedingungen der Datenübergabe. Beide Dateien sind in
`.gitignore` eingetragen, werden **nicht committet** und nur über den **Team-Drive**
geteilt. Zum Arbeiten die Dateien vom Team-Drive nach `data/eval/` kopieren.

## Checks

```bash
.venv/bin/python -m pytest tests/test_historical_queries.py -v
```

Prüft gültiges JSON und Pflichtfelder, ID-Format, mindestens 50 Queries, keine Duplikate,
mindestens 10 Queries pro Jahrzehnt und dass jede ID eine Datei in
`data/ground_truth/silver_v1/pages/` hat. Fehlt die JSONL-Datei, wird das ganze Modul
übersprungen; fehlt der Silver-Ordner, nur der letzte Check.

## Auswertung auf der GPU-Workstation

Voraussetzung: `data/chroma` mit befüllter `chunks_historical` (bzw. `chunks` für `modern`/`both`)
und das Query-Set in `data/eval/`. Nur Retrieval, keine Generierung; Lauf wird in MLflow
(Experiment `rag-evaluation`) geloggt, inkl. Metriken pro Jahrzehnt (`hit_at_1_1780`, …)
und `eval/per_query_<corpus>.csv` als Artefakt.

```bash
.venv/bin/python scripts/eval_historical.py --limit 3 --run-name smoke          # Kurztest
.venv/bin/python scripts/eval_historical.py --run-name hist_baseline            # historisch
.venv/bin/python scripts/eval_historical.py --corpus both --run-name hist_both  # beide Collections
make mlflow                                                                     # Ergebnisse ansehen
```

## Auswertung mit `evaluate.py`

Voraussetzung: `chunks_historical` ist befüllt (`make ingest-historical`).

`src/experiment.py` ist fest auf das moderne Set und die moderne Collection eingestellt.
Für das historische Set werden die Funktionen aus `src/evaluate.py` direkt verwendet
(aus `src/` heraus ausführen):

```python
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (BASE_DIR, CHROMA_COLLECTION_HISTORICAL, CHROMA_PATH, EMBEDDING_MODEL,
                    EVAL_TOP_K_FINAL, EVAL_TOP_K_RETRIEVAL, RERANKER_MODEL, RRF_K,
                    USE_RERANKING, USE_RRF)
from embed import get_chroma_collection
from evaluate import evaluate_retrieval, load_ground_truth
from retrieval import build_bm25_index, retrieve

gt = load_ground_truth(f"{BASE_DIR}/data/eval/ground_truth_historical.jsonl")
collection = get_chroma_collection(CHROMA_PATH, CHROMA_COLLECTION_HISTORICAL)
model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
reranker = CrossEncoder(RERANKER_MODEL) if USE_RERANKING else None
bm25 = build_bm25_index(collection, corpus="historical") if USE_RRF else None

metrics = []
for sample in gt:
    results = retrieve(sample["query"], model, collection, reranker,
                       top_k_retrieval=EVAL_TOP_K_RETRIEVAL, top_k_rerank=EVAL_TOP_K_FINAL,
                       bm25_index=bm25, rrf_k=RRF_K, corpus="historical")
    metrics.append(evaluate_retrieval(results, sample["relevant_article_ids"], k=EVAL_TOP_K_FINAL))

for key in metrics[0]:
    print(key, round(sum(m[key] for m in metrics) / len(metrics), 3))
```

Ergebnisse, die berichtet werden, müssen als MLflow-Run geloggt werden.
