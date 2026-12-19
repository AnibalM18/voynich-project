import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. Configuration
# ==========================================
RAW_FILE = Path("data/raw/voynich_eva.txt")
RESULTS_DIR = Path("results/tfidf_sections")

MIN_WORDS_PER_FOLIO = 15
TOP_KEYWORDS_PER_SECTION = 15
SEED = 42

SECTION_NAMES = {
    "H": "Herbal",
    "A": "Astronomical",
    "Z": "Zodiac",
    "B": "Biological",
    "C": "Cosmological",
    "P": "Pharmaceutical",
    "S": "Stars/Recipes",
    "T": "Text-only",
    "?": "Unknown",
}

SECTION_COLORS = {
    "Herbal": "#2CA02C",
    "Astronomical": "#1F77B4",
    "Zodiac": "#17BECF",
    "Biological": "#E377C2",
    "Cosmological": "#9467BD",
    "Pharmaceutical": "#FF7F0E",
    "Stars/Recipes": "#D62728",
    "Text-only": "#8C564B",
    "Unknown": "#7F7F7F",
}

CURRIER_COLORS = {
    "A": "#1F77B4",
    "B": "#D62728",
    "?": "#BBBBBB",
}


# ==========================================
# 2. IVTFF Parser
# ==========================================
PAGE_HEADER_RE = re.compile(r"^<(f\d+[rv]\d*)>\s*(.*)$")
TEXT_LINE_RE = re.compile(r"^<(f\d+[rv]\d*)\.[^>]+>\s+(.*)$")
META_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9?]+)")
ALT_RE = re.compile(r"\[([^:\]]+):[^\]]+\]")
INLINE_TAG_RE = re.compile(r"<[^>]*>|\{[^}]*\}")


def clean_ivtff_line(raw_text: str) -> list[str]:
    """Clean a single IVTFF transcription line into pure EVA words."""
    # Remove inline tags like <->, <$>, <!figure> and {...} comments
    text = INLINE_TAG_RE.sub(" ", raw_text)
    # Resolve uncertain bracketed readings [a:o] -> a
    text = ALT_RE.sub(r"\1", text)
    # Remove uncertainty/editorial markers that sit inside words
    text = re.sub(r"[!?*%@'\"]", "", text)
    # Split on IVTFF word separators ('.', ',', whitespace, '-', '=')
    raw_tokens = re.split(r"[.,\s\-=]+", text)
    # Keep purely alphabetic EVA tokens
    tokens = [re.sub(r"[^a-z]", "", tok.lower()) for tok in raw_tokens]
    return [t for t in tokens if t]


def parse_ivtff(file_path: Path) -> list[dict]:
    """Parse voynich_eva.txt into an ordered list of folio records."""
    folios_order = []
    folio_meta = {}
    folio_tokens = defaultdict(list)

    with file_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Check for page header: <f1r> <! $Q=A $P=A ... $I=H $L=A ...>
            m_page = PAGE_HEADER_RE.match(line)
            if m_page:
                folio_id, rest = m_page.group(1), m_page.group(2)
                if folio_id not in folio_meta:
                    folios_order.append(folio_id)
                meta = dict(META_RE.findall(rest))
                folio_meta[folio_id] = {
                    "section_code": meta.get("I", "?"),
                    "section": SECTION_NAMES.get(meta.get("I", "?"), "Unknown"),
                    "currier": meta.get("L", "?"),
                    "hand": meta.get("H", "?"),
                    "quire": meta.get("Q", "?"),
                }
                continue

            # Check for text line: <f1r.1,@P0> fachys.ykal.ar...
            m_text = TEXT_LINE_RE.match(line)
            if m_text:
                folio_id, content = m_text.group(1), m_text.group(2)
                if folio_id not in folio_meta:
                    folios_order.append(folio_id)
                    folio_meta[folio_id] = {
                        "section_code": "?",
                        "section": "Unknown",
                        "currier": "?",
                        "hand": "?",
                        "quire": "?",
                    }
                tokens = clean_ivtff_line(content)
                if tokens:
                    folio_tokens[folio_id].extend(tokens)

    records = []
    for fid in folios_order:
        tokens = folio_tokens.get(fid, [])
        if len(tokens) < MIN_WORDS_PER_FOLIO:
            continue
        meta = folio_meta[fid]
        records.append({
            "folio": fid,
            "section": meta["section"],
            "currier": meta["currier"],
            "hand": meta["hand"],
            "quire": meta["quire"],
            "n_tokens": len(tokens),
            "text": " ".join(tokens),
        })
    return records


# ==========================================
# 3. TF-IDF & Similarity Analysis
# ==========================================
def compute_tfidf_analysis(records: list[dict]) -> dict:
    docs = [r["text"] for r in records]
    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.95,
        token_pattern=r"(?u)\b[a-z]+\b",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(docs)
    feature_names = np.array(vectorizer.get_feature_names_out())
    folio_sim = cosine_similarity(tfidf_matrix)

    # Intra-section vs. Inter-section similarity
    sections = [r["section"] for r in records]
    n = len(records)
    intra_sims, inter_sims = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if sections[i] == sections[j]:
                intra_sims.append(folio_sim[i, j])
            else:
                inter_sims.append(folio_sim[i, j])

    # Section-level aggregated TF-IDF (mean vector per section)
    unique_sections = []
    for s in sections:
        if s not in unique_sections:
            unique_sections.append(s)

    section_vectors = []
    section_keywords = {}
    section_stats = {}

    for sec in unique_sections:
        idxs = [i for i, r in enumerate(records) if r["section"] == sec]
        sec_mat = tfidf_matrix[idxs]
        mean_vec = np.asarray(sec_mat.mean(axis=0)).ravel()
        section_vectors.append(mean_vec)

        top_idx = np.argsort(mean_vec)[::-1][:TOP_KEYWORDS_PER_SECTION]
        section_keywords[sec] = [
            (str(feature_names[k]), round(float(mean_vec[k]), 4))
            for k in top_idx
            if mean_vec[k] > 0
        ]

        currier_counts = defaultdict(int)
        for i in idxs:
            currier_counts[records[i]["currier"]] += 1

        section_stats[sec] = {
            "n_folios": len(idxs),
            "n_tokens": sum(records[i]["n_tokens"] for i in idxs),
            "currier_distribution": dict(currier_counts),
        }

    section_sim_matrix = cosine_similarity(np.vstack(section_vectors))

    # 2D projection of folios (SVD -> t-SNE)
    n_svd = min(30, tfidf_matrix.shape[1] - 1, len(records) - 1)
    svd = TruncatedSVD(n_components=n_svd, random_state=SEED)
    reduced = svd.fit_transform(tfidf_matrix)

    perplexity = min(25, max(5, (len(records) - 1) // 5))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    )
    coords_2d = tsne.fit_transform(reduced)

    return {
        "tfidf_matrix": tfidf_matrix,
        "folio_sim": folio_sim,
        "unique_sections": unique_sections,
        "section_sim_matrix": section_sim_matrix,
        "section_keywords": section_keywords,
        "section_stats": section_stats,
        "coords_2d": coords_2d,
        "mean_intra_sim": float(np.mean(intra_sims)) if intra_sims else 0.0,
        "mean_inter_sim": float(np.mean(inter_sims)) if inter_sims else 0.0,
        "vocab_size": len(feature_names),
    }


# ==========================================
# 4. Visualizations
# ==========================================
def plot_folio_heatmap(records: list[dict], analysis: dict, output_dir: Path):
    """Folio x Folio cosine similarity heatmap with Section and Currier sidebars."""
    sim = analysis["folio_sim"]
    n = len(records)

    fig = plt.figure(figsize=(13.5, 11.5))
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[0.04, 0.04, 1.0],
        height_ratios=[0.04, 1.0],
        wspace=0.02,
        hspace=0.02,
    )

    ax_top_sec = fig.add_subplot(gs[0, 2])
    ax_left_sec = fig.add_subplot(gs[1, 0])
    ax_left_cur = fig.add_subplot(gs[1, 1])
    ax_heat = fig.add_subplot(gs[1, 2])

    # Main heatmap
    im = ax_heat.imshow(sim, cmap="magma", vmin=0.0, vmax=0.45, aspect="auto")
    ax_heat.set_title(
        f"Voynich Manuscript: Folio × Folio TF-IDF Cosine Similarity ({n} Folios)\n"
        f"Intra-Section Mean: {analysis['mean_intra_sim']:.3f} vs. "
        f"Inter-Section Mean: {analysis['mean_inter_sim']:.3f}",
        fontsize=12.5,
        fontweight="bold",
        pad=32,
    )

    # Tick labels every ~15 folios
    step = max(1, n // 15)
    ticks = list(range(0, n, step))
    tick_labels = [records[i]["folio"] for i in ticks]
    ax_heat.set_xticks(ticks)
    ax_heat.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8.5)
    ax_heat.set_yticks(ticks)
    ax_heat.set_yticklabels([])
    ax_heat.set_xlabel("Folio (Manuscript Order)", fontsize=10.5)

    # Colorbars for Section (top & far left) and Currier Language (inner left)
    sec_rgb = np.array([
        matplotlib.colors.to_rgb(SECTION_COLORS.get(r["section"], "#7F7F7F"))
        for r in records
    ])
    cur_rgb = np.array([
        matplotlib.colors.to_rgb(CURRIER_COLORS.get(r["currier"], "#BBBBBB"))
        for r in records
    ])

    ax_top_sec.imshow(sec_rgb[np.newaxis, :, :], aspect="auto")
    ax_top_sec.set_xticks([])
    ax_top_sec.set_yticks([])
    ax_top_sec.set_ylabel("Sec", fontsize=8, rotation=0, labelpad=14, va="center")

    ax_left_sec.imshow(sec_rgb[:, np.newaxis, :], aspect="auto")
    ax_left_sec.set_xticks([])
    ax_left_sec.set_yticks(ticks)
    ax_left_sec.set_yticklabels(tick_labels, fontsize=8.5)
    ax_left_sec.set_xlabel("Sec", fontsize=8)

    ax_left_cur.imshow(cur_rgb[:, np.newaxis, :], aspect="auto")
    ax_left_cur.set_xticks([])
    ax_left_cur.set_yticks([])
    ax_left_cur.set_xlabel("A/B", fontsize=8)

    # Colorbar for cosine similarity
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.035, pad=0.02)
    cbar.set_label("TF-IDF Cosine Similarity", fontsize=10)

    # Legend below figure
    present_secs = analysis["unique_sections"]
    sec_patches = [
        mpatches.Patch(color=SECTION_COLORS.get(s, "#7F7F7F"), label=s)
        for s in present_secs
    ]
    cur_patches = [
        mpatches.Patch(color=CURRIER_COLORS["A"], label="Currier A"),
        mpatches.Patch(color=CURRIER_COLORS["B"], label="Currier B"),
    ]
    fig.legend(
        handles=sec_patches + cur_patches,
        loc="lower center",
        ncol=min(6, len(sec_patches) + 2),
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.52, 0.01),
    )

    plt.subplots_adjust(bottom=0.11, top=0.90)
    out_path = output_dir / "folio_similarity_heatmap.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved folio similarity heatmap: {out_path}")


def plot_section_matrix(analysis: dict, output_dir: Path):
    """Section x Section mean TF-IDF similarity matrix."""
    secs = analysis["unique_sections"]
    mat = analysis["section_sim_matrix"]

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(secs)))
    ax.set_yticks(range(len(secs)))
    ax.set_xticklabels(secs, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(secs, fontsize=10)

    for i in range(len(secs)):
        for j in range(len(secs)):
            val = mat[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9.5, fontweight="bold")

    ax.set_title(
        "Section × Section Lexical Similarity (Mean TF-IDF Vectors)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")

    plt.tight_layout()
    out_path = output_dir / "section_similarity_matrix.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved section similarity matrix: {out_path}")


def plot_folios_2d(records: list[dict], analysis: dict, output_dir: Path):
    """2-panel t-SNE of folios colored by Section (left) and Currier Language (right)."""
    coords = analysis["coords_2d"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))
    fig.suptitle(
        f"Voynich Folios in TF-IDF Space (SVD → t-SNE, {len(records)} Folios)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: By Section
    ax1 = axes[0]
    for sec in analysis["unique_sections"]:
        idxs = [i for i, r in enumerate(records) if r["section"] == sec]
        ax1.scatter(
            coords[idxs, 0],
            coords[idxs, 1],
            c=SECTION_COLORS.get(sec, "#7F7F7F"),
            s=55,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
            label=f"{sec} ({len(idxs)})",
        )
    ax1.set_title("Colored by Illustration Section ($I)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("t-SNE 1")
    ax1.set_ylabel("t-SNE 2")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="best")

    # Panel 2: By Currier Language
    ax2 = axes[1]
    for cur in ["A", "B", "?"]:
        idxs = [i for i, r in enumerate(records) if r["currier"] == cur]
        if not idxs:
            continue
        label = f"Currier {cur} ({len(idxs)})" if cur != "?" else f"Unassigned ({len(idxs)})"
        ax2.scatter(
            coords[idxs, 0],
            coords[idxs, 1],
            c=CURRIER_COLORS.get(cur, "#BBBBBB"),
            s=55,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
            label=label,
        )
    ax2.set_title("Colored by Currier Dialect ($L)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("t-SNE 1")
    ax2.set_ylabel("t-SNE 2")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9.5, loc="best")

    plt.tight_layout()
    out_path = output_dir / "folios_2d_by_section_currier.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved 2D folio projection: {out_path}")


# ==========================================
# 5. Report Saving
# ==========================================
def save_reports(records: list[dict], analysis: dict, output_dir: Path):
    summary = {
        "n_folios_analyzed": len(records),
        "tfidf_vocab_size": analysis["vocab_size"],
        "mean_intra_section_sim": round(analysis["mean_intra_sim"], 4),
        "mean_inter_section_sim": round(analysis["mean_inter_sim"], 4),
        "section_stats": analysis["section_stats"],
        "section_keywords": analysis["section_keywords"],
    }
    (output_dir / "tfidf_sections_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "VOYNICH MANUSCRIPT — TF-IDF SECTION & FOLIO ANALYSIS REPORT",
        "=" * 68,
        f"Folios analyzed (≥{MIN_WORDS_PER_FOLIO} words): {len(records)}",
        f"TF-IDF vocabulary size (min_df=2): {analysis['vocab_size']:,}",
        f"Mean Intra-Section Folio Similarity: {analysis['mean_intra_sim']:.4f}",
        f"Mean Inter-Section Folio Similarity: {analysis['mean_inter_sim']:.4f}",
        f"Thematic Cohesion Ratio (Intra / Inter): "
        f"{analysis['mean_intra_sim'] / max(1e-9, analysis['mean_inter_sim']):.2f}x",
        "",
    ]

    for sec in analysis["unique_sections"]:
        st = analysis["section_stats"][sec]
        kws = analysis["section_keywords"][sec]
        kw_str = ", ".join(f"{w} ({s:.3f})" for w, s in kws)
        lines.append("-" * 68)
        lines.append(
            f"SECTION: {sec} | Folios: {st['n_folios']} | "
            f"Tokens: {st['n_tokens']:,} | Currier: {st['currier_distribution']}"
        )
        lines.append(f"  Top TF-IDF Keywords: {kw_str}")
        lines.append("")

    report_path = output_dir / "tfidf_sections_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Report] Saved text report: {report_path}")


# ==========================================
# 6. Main
# ==========================================
def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing IVTFF file: {RAW_FILE}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Parsing IVTFF transcription: {RAW_FILE}")
    records = parse_ivtff(RAW_FILE)
    print(f"Extracted {len(records)} folios with ≥{MIN_WORDS_PER_FOLIO} words.")

    analysis = compute_tfidf_analysis(records)
    print(
        f"TF-IDF Vocab: {analysis['vocab_size']:,} | "
        f"Intra-Section Sim: {analysis['mean_intra_sim']:.4f} | "
        f"Inter-Section Sim: {analysis['mean_inter_sim']:.4f}"
    )

    plot_folio_heatmap(records, analysis, RESULTS_DIR)
    plot_section_matrix(analysis, RESULTS_DIR)
    plot_folios_2d(records, analysis, RESULTS_DIR)
    save_reports(records, analysis, RESULTS_DIR)

    print(f"\nCompleted! Results saved in: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()