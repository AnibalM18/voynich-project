import random
import re
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
VOYNICH_CLEAN = PROCESSED_DIR / "voynich_clean.txt"
LATIN_CLEAN = PROCESSED_DIR / "de_bello_gallico_clean.txt"

SEED = 42


def get_voynich_stats(voynich_path: Path) -> tuple[int, float]:
    """Return exact word count and average words per line of the cleaned Voynich text."""
    text = voynich_path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    words = text.split()
    avg_words_per_line = len(words) / max(1, len(lines))
    return len(words), avg_words_per_line


def format_into_lines(words: list[str], avg_words_per_line: float, rng: random.Random) -> str:
    """Group words into lines with realistic line-length variance matching Voynich."""
    lines = []
    idx = 0
    n = len(words)
    base_len = max(3, int(round(avg_words_per_line)))
    while idx < n:
        line_len = max(2, base_len + rng.randint(-2, 2))
        lines.append(" ".join(words[idx : idx + line_len]))
        idx += line_len
    return "\n".join(lines)


def report_corpus(out_path: Path, text: str):
    words = text.split()
    lines = text.splitlines()
    unique_chars = len(set(text))
    print(
        f"[OK] {out_path.name:<38} | Words: {len(words):,} | "
        f"Chars: {len(text):,} | Lines: {len(lines):,} | Unique chars: {unique_chars}"
    )


# =====================================================================
# Baseline 1: Cardan Grille / Syllable Table (Gordon Rugg's Method)
# =====================================================================
def generate_cardan_grille(target_words: int, avg_words_per_line: float, rng: random.Random) -> str:
    """
    Simulate a 15th-century Cardan Grille moved over a 2D table of syllable
    components (prefixes, roots/medials, suffixes).

    The grille exposes 3 cells at a time to form a pseudo-word. Moving the grille
    locally across nearby rows/columns (with occasional jumps to a new grille or
    table section) reproduces both rigid word-internal structure and local
    paragraph-level repetition.
    """
    # Syllable inventories covering all 26 lowercase letters for fair vocab size
    prefixes = [
        "ch", "sh", "qo", "ok", "ot", "da", "sa", "ta", "ka", "pa", "fo", "po",
        "la", "ma", "na", "ra", "va", "ba", "ga", "wa", "za", "ja", "xa", "",
    ]
    medials = [
        "eo", "ee", "ai", "ol", "or", "al", "ar", "ke", "te", "che", "she",
        "ko", "to", "do", "lo", "mo", "no", "ro", "so", "bu", "gu", "vu", "qu", "yi",
    ]
    suffixes = [
        "dy", "in", "iin", "aiin", "ey", "hy", "ky", "ly", "my", "ny", "ry",
        "al", "ar", "ol", "or", "am", "an", "om", "on", "us", "es", "is", "ax", "ez",
    ]

    # Build a 24x12 2D syllable table (4 groups of 3 columns: prefix, medial, suffix)
    n_rows = 24
    n_col_groups = 4
    table = []
    for _ in range(n_rows):
        row = []
        for _ in range(n_col_groups):
            row.append(
                (
                    rng.choice(prefixes),
                    rng.choice(medials),
                    rng.choice(suffixes),
                )
            )
        table.append(row)

    # Define 4 Cardan grille masks: each mask specifies (row_offset, col_group) for
    # prefix, medial, and suffix holes.
    grilles = [
        [(0, 0), (1, 1), (0, 2)],
        [(0, 1), (2, 2), (1, 3)],
        [(1, 0), (0, 2), (2, 3)],
        [(2, 1), (1, 0), (0, 3)],
    ]

    words = []
    row_cursor = 0
    active_grille = grilles[0]

    for i in range(target_words):
        # Periodically switch grille or jump to a different region of the table
        # (simulates turning a page or starting a new section)
        if i % 120 == 0:
            active_grille = rng.choice(grilles)
            row_cursor = rng.randrange(n_rows)
        elif rng.random() < 0.15:
            # Small local shift of the grille
            row_cursor = (row_cursor + rng.choice([-1, 0, 1, 2])) % n_rows
        else:
            # Normal step down the table
            row_cursor = (row_cursor + 1) % n_rows

        p_off, m_off, s_off = active_grille
        p = table[(row_cursor + p_off[0]) % n_rows][p_off[1]][0]
        m = table[(row_cursor + m_off[0]) % n_rows][m_off[1]][1]
        s = table[(row_cursor + s_off[0]) % n_rows][s_off[1]][2]

        word = f"{p}{m}{s}"
        if not word:
            word = "ol"
        words.append(word)

    return format_into_lines(words, avg_words_per_line, rng)


# =====================================================================
# Baseline 2: Renaissance Homophonic Cipher on Latin
# =====================================================================
def generate_latin_homophonic(latin_text: str, target_words: int, rng: random.Random) -> str:
    """
    Apply a 15th-century-style homophonic substitution cipher to Latin.
    High-frequency Latin letters are mapped randomly to multiple 1- or 2-character
    tokens drawn from a-z, flattening unigram frequencies while preserving word
    boundaries and line structure.
    """
    homophones = {
        "e": ["k", "w", "za", "xe"],
        "i": ["y", "z", "qi", "vy"],
        "a": ["x", "j", "wa", "ko"],
        "u": ["q", "vu", "jo", "ku"],
        "t": ["b", "pe", "ti", "bo"],
        "s": ["f", "ha", "su", "fe"],
        "r": ["g", "do", "ra"],
        "n": ["h", "la", "no"],
        "o": ["p", "me", "po"],
        "m": ["v", "ma", "mu"],
        "c": ["d", "ca", "co"],
        "l": ["n", "le"],
        "d": ["r", "da"],
        "p": ["s", "pa"],
        "q": ["t", "qu"],
        "b": ["c"],
        "g": ["l"],
        "v": ["m"],
        "f": ["o"],
        "h": ["u"],
        "x": ["i"],
        "k": ["e"],
        "y": ["a"],
        "z": ["g"],
        "j": ["f"],
        "w": ["h"],
    }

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
            enc = "".join(rng.choice(homophones.get(ch, [ch])) for ch in w)
            encoded_words.append(enc)
            word_count += 1

        if encoded_words:
            out_lines.append(" ".join(encoded_words))
        if word_count >= target_words:
            break

    return "\n".join(out_lines)


# =====================================================================
# Baseline 3: Abbreviated / Vowel-Stripped Latin (Medieval Shorthand)
# =====================================================================
def abbreviate_latin_word(word: str) -> str:
    """
    Simulate medieval Latin scribal abbreviations (notae / abjad-style compression):
    1. Replace common Latin inflectional endings with single-letter markers.
    2. Strip internal vowels (keeping the initial character so words never vanish).
    """
    # Common medieval Latin suffix contractions
    suffix_rules = [
        ("ibus", "b"),
        ("orum", "r"),
        ("arum", "r"),
        ("tion", "c"),
        ("ment", "m"),
        ("que", "q"),
        ("tur", "t"),
        ("rum", "r"),
        ("ius", "x"),
        ("um", "m"),
        ("us", "s"),
        ("is", "z"),
        ("ae", "e"),
    ]

    w = word
    for suffix, repl in suffix_rules:
        if len(w) > len(suffix) + 1 and w.endswith(suffix):
            w = w[: -len(suffix)] + repl
            break

    # Strip non-initial vowels (abjad-style compression)
    if len(w) > 2:
        first = w[0]
        rest = re.sub(r"[aeiou]", "", w[1:])
        w = first + rest if rest else w[:2]

    return w


def generate_latin_abbreviated(latin_text: str, target_words: int) -> str:
    """Apply medieval Latin abbreviation rules across the entire Latin control corpus."""
    out_lines = []
    word_count = 0

    for line in latin_text.splitlines():
        words = line.split()
        if not words:
            continue

        abbr_words = []
        for w in words:
            if word_count >= target_words:
                break
            abbr_words.append(abbreviate_latin_word(w))
            word_count += 1

        if abbr_words:
            out_lines.append(" ".join(abbr_words))
        if word_count >= target_words:
            break

    return "\n".join(out_lines)


# =====================================================================
# Main
# =====================================================================
def main():
    if not VOYNICH_CLEAN.exists():
        raise FileNotFoundError(f"Missing reference file: {VOYNICH_CLEAN}")
    if not LATIN_CLEAN.exists():
        raise FileNotFoundError(f"Missing Latin control file: {LATIN_CLEAN}")

    rng = random.Random(SEED)
    target_words, avg_wpl = get_voynich_stats(VOYNICH_CLEAN)
    latin_text = LATIN_CLEAN.read_text(encoding="utf-8")

    print(
        f"Reference (Voynich): {target_words:,} words | "
        f"Avg words/line: {avg_wpl:.2f}\n"
    )

    # 1. Cardan Grille / Syllable Table
    cardan_text = generate_cardan_grille(target_words, avg_wpl, rng)
    cardan_path = PROCESSED_DIR / "baseline_cardan_grille_clean.txt"
    cardan_path.write_text(cardan_text, encoding="utf-8")
    report_corpus(cardan_path, cardan_text)

    # 2. Latin Homophonic Cipher
    homo_text = generate_latin_homophonic(latin_text, target_words, rng)
    homo_path = PROCESSED_DIR / "baseline_latin_homophonic_clean.txt"
    homo_path.write_text(homo_text, encoding="utf-8")
    report_corpus(homo_path, homo_text)

    # 3. Abbreviated / Vowel-Stripped Latin
    abbr_text = generate_latin_abbreviated(latin_text, target_words)
    abbr_path = PROCESSED_DIR / "baseline_latin_abbreviated_clean.txt"
    abbr_path.write_text(abbr_text, encoding="utf-8")
    report_corpus(abbr_path, abbr_text)

    print("\nAll 3 medieval baseline corpora generated successfully!")


if __name__ == "__main__":
    main()