from pathlib import Path

PROCESSED_DIR = Path("data/processed")
VOYNICH_CLEAN = PROCESSED_DIR / "voynich_clean.txt"
LATIN_CLEAN = PROCESSED_DIR / "de_bello_gallico_clean.txt"
OUTPUT_PATH = PROCESSED_DIR / "baseline_latin_verbose_clean.txt"

# Deterministic verbose substitution table:
# Maps each Latin letter to a structured 1- to 3-character token.
# Average expansion factor is ~1.5-1.7x, which compresses per-character entropy
# while preserving all 26 letters and word/line boundaries.
VERBOSE_MAP = {
    "a": "ol",
    "b": "qok",
    "c": "ch",
    "d": "da",
    "e": "dy",
    "f": "fo",
    "g": "sh",
    "h": "hy",
    "i": "in",
    "j": "ji",
    "k": "ke",
    "l": "al",
    "m": "am",
    "n": "an",
    "o": "or",
    "p": "po",
    "q": "qo",
    "r": "ar",
    "s": "ey",
    "t": "ot",
    "u": "ee",
    "v": "vo",
    "w": "wa",
    "x": "ax",
    "y": "yi",
    "z": "za",
}


def get_target_word_count(voynich_path: Path) -> int:
    text = voynich_path.read_text(encoding="utf-8")
    return len(text.split())


def encode_verbose_latin(latin_text: str, target_words: int) -> str:
    out_lines = []
    word_count = 0

    for line in latin_text.splitlines():
        words = line.split()
        if not words:
            continue

        encoded_words = []
        for w in words:
            if word_count >= target_words:
                break
            enc = "".join(VERBOSE_MAP.get(ch, ch) for ch in w)
            encoded_words.append(enc)
            word_count += 1

        if encoded_words:
            out_lines.append(" ".join(encoded_words))
        if word_count >= target_words:
            break

    return "\n".join(out_lines)


def main():
    if not VOYNICH_CLEAN.exists():
        raise FileNotFoundError(f"Missing reference file: {VOYNICH_CLEAN}")
    if not LATIN_CLEAN.exists():
        raise FileNotFoundError(f"Missing Latin control file: {LATIN_CLEAN}")

    target_words = get_target_word_count(VOYNICH_CLEAN)
    latin_text = LATIN_CLEAN.read_text(encoding="utf-8")

    verbose_text = encode_verbose_latin(latin_text, target_words)
    OUTPUT_PATH.write_text(verbose_text, encoding="utf-8")

    words = verbose_text.split()
    lines = verbose_text.splitlines()
    unique_chars = len(set(verbose_text))
    print(
        f"[OK] {OUTPUT_PATH.name} | Words: {len(words):,} | "
        f"Chars: {len(verbose_text):,} | Lines: {len(lines):,} | "
        f"Unique chars: {unique_chars}"
    )


if __name__ == "__main__":
    main()