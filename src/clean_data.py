import re
from pathlib import Path

RAW_PATH = Path("data/raw/voynich_eva.txt")
OUT_PATH = Path("data/processed/voynich_clean.txt")

# Compiled once so we don't rebuild them for every line
CURLY_NOTES = re.compile(r"\{.*?\}")
INLINE_TAGS = re.compile(r"<.*?>")
ALTERNATIVES = re.compile(r"\[([^|\]]*)\|[^\]]*\]")  # [a|b] -> a
WORD_BREAKS = re.compile(r"[.,]")                     # sure and unsure spaces
NON_LETTERS = re.compile(r"[^a-z\s]")
EXTRA_SPACES = re.compile(r"\s+")


def clean_ivtff(input_path: Path, output_path: Path) -> None:
    clean_lines = []

    with input_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            # Real text lines start with a locus tag like <f1r.1,@P0>.
            # Comments (#), blanks and anything else get skipped.
            if not line.startswith("<"):
                continue

            # Throw away the locus tag, keep what comes after the first ">"
            _, _, text = line.partition(">")

            text = CURLY_NOTES.sub("", text)    # {comments}
            text = INLINE_TAGS.sub("", text)    # <! ... >, <-> and friends
            text = ALTERNATIVES.sub(r"\1", text)  # keep the first reading

            # In EVA both "." and "," mark a space, so treat them the same
            text = WORD_BREAKS.sub(" ", text)

            # Only lowercase letters and spaces survive
            text = NON_LETTERS.sub("", text.lower())
            text = EXTRA_SPACES.sub(" ", text).strip()

            if text:
                clean_lines.append(text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    total_words = sum(len(l.split()) for l in clean_lines)
    print(f"Done: {len(clean_lines)} clean lines saved to {output_path}")
    print(f"Roughly {total_words} words in total")


if __name__ == "__main__":
    clean_ivtff(RAW_PATH, OUT_PATH)