# ocr
Fraktur OCR: image preprocessing, Tesseract baseline, Kraken fine-tuning, second model (Calamari/TrOCR). Experiments are logged to MLflow (experiment `ocr`).

## VLM ground-truth pipeline (huGO scans 1780–1815)
Goal: decide whether the NZZ's own OCR or a VLM transcription is the better ground truth for embeddings/answer checking.

```
data/nzz_zips/nzz_<year>.zip ──extract_nzz.py──▶ data/nzz_scans/   (PDFs + NZZ OCR .txt + index.csv)
                    ──explore_nzz.py──▶ data/exploration/ (coverage, OCR volume, image size)
                    ──run_vlm_ocr.py──▶ data/vlm_ocr/<run>/pages/*.json|txt   (VLM transcription)
                    ──judge_ocr.py────▶ data/vlm_ocr/<run>/judge.jsonl (small VLM judge, per tile)
```

```bash
python scripts/extract_nzz.py                       # idempotent; skips zips still downloading
python scripts/explore_nzz.py
python scripts/run_vlm_ocr.py --per-year 5          # stratified sample, resumable
python scripts/judge_ocr.py --run Qwen3-VL-8B-Instruct
```
Notes: the transcriber needs a *vision*-language model (Qwen-VL family); a text-only LLM cannot read the scan. Pages are cut into horizontal tiles (`--tiles`) to keep each decode short. The judge sees the image and runs both A/B orders; disagreement counts as a tie.

Track a finished run in MLflow (experiment `ocr`, view with `make mlflow`):
```bash
python scripts/log_mlflow.py --run Qwen3-VL-8B-Instruct
```
Logs model/tiles/GPU as params; CER between NZZ OCR and VLM text (disagreement, not quality), judge win rates and seconds per page as metrics; `meta.json` and `judge.jsonl` as artifacts. Runs copied back from the hub work the same way.

## Ground-truth experiment with API vision LLMs (`scripts/gt_experiment.py`)
Question: which transcription is closest to the scan: the NZZ OCR or a large vision LLM (Claude, GPT, Gemini, …)?
Pages are cut into horizontal tiles (`--tiles 4`, ~1900 px wide, below the 2576 px API limit); every model transcribes
the same tiles with the diplomatic prompt from `ocr/transcribe.py`. Output: `data/gt_experiment/<exp>/`.

```bash
# 1. transcribe (resumable; start small, API calls cost money)
python scripts/gt_experiment.py transcribe --models anthropic:claude-opus-5-5 openai:gpt-5.1 --limit 5
# 2. gold set: drafts for N tiles, spread over the decades -> correct by hand, save as <tile>.txt
python scripts/gt_experiment.py gold --n 15
# 3. LLM judge: sees the tile, ranks all candidates (anonymised, shuffled, 2 orders)
python scripts/gt_experiment.py judge --judge anthropic:claude-opus-5-5
# 4. report.md + gold_scores.csv
python scripts/gt_experiment.py report
```
Human ground truth from Zenodo (Ströbel & Clematide 2019, 36 front pages 1780–1815 overlap with the scans;
CC BY-NC 4.0 per its README): `python scripts/download_zenodo.py`, then `transcribe --zenodo` adds those pages;
`report` scores them per page (section 0, order-independent line CER). Prompt variants: `--prompt strict`,
`--repetition-penalty 1.0`, `--fewshot <gold tile>` (that tile is left out of the gold scores), `--name <source>`,
`--only-gold`.

Degenerate output (a repetition loop such as `. . . .` until the token limit, or CJK characters) is detected per
tile; the tile is then halved at a line gap and transcribed again, at most twice (quarter tiles). A loop that
survives is collapsed to one copy; `loops` in the page JSON and `loop_tiles` in the report record it.
`transcribe --redo-loops` redoes finished pages that still contain degenerate tiles.

Resolution: the scans are only ~1900 px wide and the tiles already use them at full size, so smaller tiles do
not add detail (and wide, short bands make the model read across both columns). Cutting tiles into columns,
with or without 2x upscaling, was tested on the 28 gold tiles and did not help (CER 1.6% / 1.8% vs. 1.6%).

Post-correction (`ocr/postprocess.py`, `python scripts/gt_experiment.py postprocess --source <folder>`) writes a
new source `<folder>_post`: it removes spaces before punctuation and, where the VLM and the NZZ OCR align word
by word but disagree, takes the OCR word if it is clearly more frequent in the whole NZZ OCR (word lexicon built
once, cached in `data/gt_experiment/nzz_lexicon.json`; the page's own OCR does not count). This fixes modernised
spellings (`letztern` -> `leztern`) and misreadings (`Böller` -> `Völker`). `--no-ocr` applies only the spacing rule.

Backends (`ocr/llm_backends.py`): `anthropic:`, `openai:`, `gemini:`, `openrouter:`, `ollama:`, `local:` (HF model on GPU);
keys from `.env`. Several experiments side by side with `--exp <name>`.

How to read the report:
- **Gold error rates** are the only real accuracy measure. `cer`/`wer` compare in order, `recall_cer` = missing or
  misread text, `precision_cer` = invented/duplicated text. Drafts are pre-filled from one model (`--draft-from`,
  or `empty`); correct them strictly against the image, otherwise the gold leans towards that model.
- **Judge ranks** scale to all tiles but are a model's opinion; a judge that also transcribed may prefer its own
  output, so cross-check with a second judge (`--judge gemini:…`) and the gold numbers.
- **Disagreement** (pairwise CER) only shows how different the sources are.
- The NZZ OCR exists per page only; its lines are placed on tiles by fuzzy matching (`ocr.judge.split_by_tile`)
  against the gold text or the `--reference` model's transcription.
- Claude runs with adaptive thinking, `--effort medium` by default, and server-side refusal fallback; pages answered
  by a fallback model show up as `fallback_pages` in the coverage table.

## Benchmark: classic engines vs. VLMs on the gold tiles (`scripts/ocr_benchmark.py`)
Engines (`ocr/engines.py`) share one interface, `engine.transcribe(image) -> text`:
`tesseract` (Fraktur+deu, `psm=3` default), `kraken:<model.mlmodel>`, `calamari:<ckpt,…>` (Kraken
segmentation + Calamari lines). Kraken/Calamari run via their CLIs, so they can live in their own venv
(`KRAKEN_BIN`, `CALAMARI_BIN`); `bash scripts/check_deps.sh` lists what is installed.

```bash
python scripts/ocr_benchmark.py run --exp data/gt_experiment/default --engines tesseract tesseract:psm=6 --only-gold
python scripts/ocr_benchmark.py score --exp data/gt_experiment/default --mlflow
```
`run` writes `transcripts/<engine>/<page>.json` in the same format as the VLM transcripts. `score` scores every
source on the gold tiles they all cover -> `benchmark/summary.md` + `scores.csv`: diplomatic `cer`/`wer`,
`cer_norm` (long s, hyphenation, whitespace normalised), order-independent `recall_cer`/`precision_cer`, a 95 %
bootstrap CI of the CER and CER per decade. `ocr.text.cer` is diplomatic by default; pass `norm=True` to normalise.

### Silver reference, PERO-OCR, preprocessing and column order
- `score --reference <source>` scores against a transcript source instead of gold, e.g. the post-corrected
  Qwen transcription of 360 pages (`local_Qwen_Qwen3-VL-8B-Instruct_post`, CER 0.012 on gold); `--sources`
  limits the scored sources (glob), `--by-decade` adds the decade table. `validate <silver> <gold>` compares
  both rankings (Kendall tau). `run --per-year N` samples slow engines evenly over 1780–1815; `run --mlflow`
  logs progress per page, `score --mlflow` the metrics plus `cer.png` / `speed_vs_cer.png`.
- `pero:<model_dir/config.ini>`: PERO-OCR (TU Brno), needs Python <= 3.10 (`PERO_PYTHON`, `PERO_SCRIPT`).
  Kraken on the GPU with `KRAKEN_DEVICE=cuda:0`; extra Tesseract models via `TESSDATA_PREFIX`
  (`frak2021`, `german_print` from UB Mannheim).
- Preprocessing as a spec suffix (`ocr/preprocess.py`): `@norm` (background normalisation),
  `@sauvola`, `@contrast`, `@up15`/`@up2`, `@sharp`, `@cols` (cut into columns). For Tesseract,
  `cols=1` instead reorders the recognised words by column (Tesseract's lines run across the column rule).
- Best classic setup so far: `tesseract:lang=german_print,cols=1@norm` (gold CER 0.030 / WER 0.086,
  silver weighted CER 0.118 / WER 0.217, ~5 s/page). PERO has fewer character errors on silver but more
  word errors (missing umlauts); Kraken loses ~20 % of the text in its line segmentation.

```bash
export TESSDATA_PREFIX=models/tessdata
python scripts/ocr_benchmark.py run --exp data/ocr_benchmark/silver --per-year 2 --mlflow \
    --engines tesseract:lang=german_print,cols=1@norm
python scripts/ocr_benchmark.py score --exp data/ocr_benchmark/silver \
    --reference local_Qwen_Qwen3-VL-8B-Instruct_post --sources 'tesseract*' 'pero*' --mlflow
python scripts/ocr_benchmark.py validate data/ocr_benchmark/silver/benchmark_vs_local_Qwen_Qwen3-VL-8B-Instruct_post \
    data/ocr_benchmark/default/benchmark
```

### LLM post-correction (tested, not used)
`llmcorrect --model <ollama model>` sends the OCR text in chunks of 20 lines to a local text-only LLM
(`ocr/llm_correct.py`; answers that differ too much from the input are discarded) and writes
`<source>_llm_<model>`; it counts words fixed / broken against the reference. On the 28 gold tiles it does not
pay off for `tesseract:lang=german_print,cols=1@norm`:

| | CER | WER | s/page | words fixed / broken |
|---|---|---|---|---|
| Tesseract alone | 0.031 | 0.088 | 5 | – |
| + gemma4 (8B, `--think`) | 0.035 | 0.088 | ~84 | 25 / 20 |
| + llama3.1:8b | 0.050 | 0.133 | ~26 | 83 / 219 |

qwen3:4b produced no usable answer. The model fixes real misreadings (Kruppen → Truppen) but also modernises the
period spelling (Sizungen → Sitzungen, Erndte → Ernte, sammt → samt) despite the prompt, and costs 15× the OCR time.
Modern spelling for search belongs in a separate normalisation step, not in the archive text.

## Full run over all scans (`scripts/ocr_full_run.py`)
Reads all 16,720 huGO pages with the benchmark winner (`tesseract:lang=german_print,cols=1@norm`), using exactly the
benchmark's tiling (4 bands, grey JPEG q92): the output for a benchmark page is identical to its benchmark transcript.
Writes `data/ocr_full/<engine>/<year>/<file>.json|txt` with the index.csv metadata (`page_id` as in `historical/`,
e.g. `nzz_17800112_01`), resumable, failed pages in `errors.jsonl`. 20 processes on 24 cores: ~6,400 pages/h.

```bash
export TESSDATA_PREFIX=models/tessdata
python scripts/ocr_full_run.py --scans data/nzz_scans --limit 20   # smoke test
python scripts/ocr_full_run.py --scans data/nzz_scans --mlflow     # all pages; progress + ETA in MLflow
```
