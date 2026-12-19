import re
import unicodedata
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
VOYNICH_CLEAN = PROCESSED_DIR / "voynich_clean.txt"

# Control texts to process
CONTROL_FILES = [
    "de_bello_gallico.txt",
    "el_quijote.txt",
    "frankenstein.txt",
    "fundamenta_krestomatio.txt",
]


def get_target_word_count(reference_path: Path) -> int:
    """Count exact words in the cleaned Voynich corpus to match corpus size."""
    text = reference_path.read_text(encoding="utf-8")
    return len(text.split())


def strip_diacritics(text: str) -> str:
    """Normalize accents and diacritics (e.g., á -> a, ñ -> n, ĉ -> c, ŭ -> u)."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def clean_and_truncate(input_path: Path, output_path: Path, target_words: int):
    """
    Clean raw Project Gutenberg text:
    - Strip diacritics and lowercase everything
    - Remove punctuation, asterisks (*), numbers, and weird tabs
    - Keep only a-z, spaces, and newlines
    - Truncate to the exact target word count
    """
    raw_text = input_path.read_text(encoding="utf-8", errors="ignore")
    clean_lines = []
    word_count = 0

    for line in raw_text.splitlines():
        # Remove diacritics and convert to lowercase
        line = strip_diacritics(line.lower())

        # Replace tabs and non-letter characters (asterisks, punctuation, digits) with spaces
        line = re.sub(r"[^a-z\s]", " ", line)

        # Collapse multiple spaces/tabs into a single space and strip ends
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        words = line.split()

        # Check if adding this line exceeds the target word count
        if word_count + len(words) >= target_words:
            remaining = target_words - word_count
            if remaining > 0:
                clean_lines.append(" ".join(words[:remaining]))
                word_count += remaining
            break

        clean_lines.append(line)
        word_count += len(words)

    final_text = "\n".join(clean_lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(final_text, encoding="utf-8")

    unique_chars = len(set(final_text))
    print(
        f"[OK] {output_path.name:<30} | Words: {word_count:,} | "
        f"Lines: {len(clean_lines):,} | Unique chars: {unique_chars}"
    )


def main():
    if not VOYNICH_CLEAN.exists():
        raise FileNotFoundError(f"Reference file not found: {VOYNICH_CLEAN}")

    target_words = get_target_word_count(VOYNICH_CLEAN)
    print(f"Target word count (from Voynich): {target_words:,}\n")

    for filename in CONTROL_FILES:
        in_path = RAW_DIR / filename
        if not in_path.exists():
            print(f"[SKIP] Missing file: {in_path}")
            continue

        out_name = filename.replace(".txt", "_clean.txt")
        out_path = PROCESSED_DIR / out_name
        clean_and_truncate(in_path, out_path, target_words)


if __name__ == "__main__":
    main()