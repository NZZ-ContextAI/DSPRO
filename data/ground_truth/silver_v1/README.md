# NZZ 1780–1815: silver ground truth v1

Machine-made reference transcriptions of 360 NZZ pages (10 per year, 1780–1815), used to measure the OCR
pipeline. They are clearly better than the NZZ's own OCR but are **not** hand-checked: treat them as a
"silver" standard.

## Contents

- `pages/<page_id>.txt`: one transcription per page, UTF-8. The page id matches the scan
  `data/nzz_scans/<pdf>` listed in `manifest.csv`.
- `manifest.csv`: `page_id, year, pdf, chars, tiles, loop_tiles, ocr_replacements`.

## How it was made

1. Every page scan was cut into 4 horizontal tiles (`scripts/gt_experiment.py transcribe --per-year 10`,
   seed 42; pages with fewer than 300 OCR characters were not sampled).
2. Each tile was transcribed by **Qwen3-VL-8B-Instruct** on a local GPU (greedy decoding, repetition penalty
   1.05, diplomatic prompt in `ocr/transcribe.py`). A tile whose output degenerated into a repetition loop
   was halved and transcribed again (`loop_tiles` > 0, 2 pages).
3. Post-correction (`scripts/gt_experiment.py postprocess`, `ocr/postprocess.py`): spaces before punctuation
   removed; where Qwen and the NZZ OCR disagree on an aligned word, the NZZ word is taken if it is at least
   twice as frequent in the whole NZZ OCR corpus (`ocr_replacements`, 7,851 words in total).

Conventions: long s (ſ) written as s; historical spelling, line breaks and line-end hyphens kept; reading
order column by column.

## Accuracy

Measured with the same method on independent, human-corrected references (not on these 360 pages):

| reference | this method | NZZ OCR |
|---|---|---|
| 28 hand-corrected tiles (CER / WER) | 1.2% / 6.8% | 3.7% / 18.4% |
| Zenodo ground truth, 36 pages (line CER) | 2.5% | 4.9% |

The Zenodo numbers are higher for both because its transcription rules differ (e.g. I/J).

## Known limitations

- Residual errors are systematic, not random: ß/ss swaps, line-end hyphenation occasionally joined,
  single Cyrillic look-alike letters inside German words.
- Differences between OCR systems smaller than about 1 percentage point CER are within the error of this
  reference; confirm them on the hand-corrected tiles.
- Do not evaluate a pipeline that itself uses Qwen3-VL or the NZZ-OCR word vote against this set: it would
  be measured against its own output.
- Pages are a random sample; ads, tables and supplements are covered only as often as they occur.
