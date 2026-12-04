"""Page transcription with a VLM: tile the scan, transcribe each tile, join."""
import re

from PIL import Image

from .pages import fit, split_rows

PROMPT = (
    "This image is part of a page of the Neue Zürcher Zeitung (1780-1815), printed in German "
    "black-letter (Fraktur) type. Make a DIPLOMATIC transcription: reproduce exactly the letters "
    "that are printed, character by character. Do NOT modernise, normalise or correct anything. "
    "Keep the historical spelling, for example 'bey', 'zwey', 'sey', 'jezt', 'Wittwe', 'Artickel', "
    "'unsre', 'unsrer', 'Thür', 'Freytag', 'Aprill', and keep ß or ss, c, k or z, y or i, th and "
    "all abbreviations exactly as printed. Never expand contractions or complete shortened words. "
    "If a word looks like a typo, copy the typo. Keep punctuation, capitalisation and the printed "
    "line breaks, including hyphens at line ends. Reading order: column by column, top to bottom. "
    "Write the long s (ſ) as a normal s. Skip ornaments and page rules. Output only the transcription."
)


# Stricter variant, written after the first gold comparison: the VLM read the letters well but
# modernised spellings (ss -> ß, z -> tz, th -> t, inserted e) and put spaces before punctuation.
# The examples are deliberately not taken from the gold tiles.
STRICT_PROMPT = (
    "This image is part of a page of the Neue Zürcher Zeitung (1780-1815), printed in German "
    "black-letter (Fraktur) type, sometimes with passages in roman type. Make a strictly "
    "DIPLOMATIC transcription: write exactly the letters that are printed, character by character.\n"
    "Rules:\n"
    "1. Never modernise. Spellings that differ from modern German are correct and must stay as "
    "printed, e.g. 'Thal', 'Theil', 'Noth', 'sezen', 'Plaz', 'jezt', 'giebt', 'Hülfe', 'Kayser', "
    "'bey', 'seyn', 'Aprill', 'Artickel'.\n"
    "2. ss and ß: write ß only where a ß ligature is printed, ss where two s are printed. Do not "
    "convert one into the other.\n"
    "3. Do not insert or drop letters to make a word look modern (no added 'e', no 'tz' for 'z', "
    "no 't' for 'th', no 'p' for 'b').\n"
    "4. The long s (ſ) is written as a normal s, also in roman type ('sur', not 'fur').\n"
    "5. Keep the printed punctuation, but no space before , . ; : ! ?\n"
    "6. Keep the printed line breaks and the hyphens at line ends.\n"
    "7. Reading order: the left column top to bottom, then the right column. Skip ornaments and "
    "page rules. Copy typos as printed.\n"
    "Output only the transcription."
)

PROMPTS = {"diplomatic": PROMPT, "strict": STRICT_PROMPT}

FEWSHOT_PREFIX = (
    "The first image is an example. Its correct transcription, following the rules below, is:\n"
    "<example>\n{example}\n</example>\n\n"
    "Now transcribe the SECOND image in exactly the same way.\n\n"
)


def build_prompt(variant: str = "diplomatic", example_text: str = None) -> str:
    """Prompt for one tile; with ``example_text`` the example image must be passed first."""
    prompt = PROMPTS[variant]
    return FEWSHOT_PREFIX.format(example=example_text.strip()) + prompt if example_text else prompt


# A short unit (". ", a word, a whole line) repeated back to back. Greedy decoding sometimes gets
# stuck in such a loop and fills the rest of the token budget with it.
_REPEAT = re.compile(r"(.{1,200}?)\1{4,}", re.S)
MIN_LOOP_CHARS = 200  # shorter repeats can be real (dotted leaders, "- - -" rules)


def find_loops(text: str) -> list:
    """Spans ``(start, end, unit)`` where ``unit`` repeats for at least ``MIN_LOOP_CHARS`` characters."""
    return [(m.start(), m.end(), m.group(1)) for m in _REPEAT.finditer(text)
            if m.end() - m.start() >= MIN_LOOP_CHARS and m.group(1).strip()]


# Chinese/Japanese/Korean characters in a transcription of a German page mean the model drifted.
# (Single Cyrillic look-alikes such as "е" inside a German word do occur, but are misreadings, not drift.)
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def is_degenerate(text: str) -> bool:
    """Output that is clearly not a transcription: a repetition loop or characters of a foreign script."""
    return bool(find_loops(text) or _FOREIGN.search(text))


def collapse_loops(text: str) -> str:
    """Replace every repetition loop by a single copy of its unit (damage control for a last resort)."""
    for start, end, unit in reversed(find_loops(text)):
        text = text[:start] + unit + text[end:]
    return text


def transcribe_page(vlm, img: Image.Image, tiles: int = 3, max_side: int = 2560,
                    max_new_tokens: int = 4096) -> list:
    """Return one transcription per horizontal tile (kept separate for tile-level judging)."""
    return [vlm.generate(PROMPT, [fit(tile, max_side)], max_new_tokens=max_new_tokens)
            for tile in split_rows(img, tiles)]
