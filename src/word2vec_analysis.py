import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

# ==========================================
# 1. Configuration
# ==========================================
DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/word2vec")

CORPORA = {
    "Voynich": "voynich_clean.txt",
    "Latin (De Bello Gallico)": "de_bello_gallico_clean.txt",
    "Baseline: Cardan Grille": "baseline_cardan_grille_clean.txt",
}

# Word2Vec hyperparameters (tuned for ~38k-word corpora)
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 5
SG = 1          # 1 = Skip-gram (better for smaller corpora & rare words)
EPOCHS = 30
SEED = 42
WORKERS = 1     # workers=1 ensures full determinism with SEED

# Analysis & plotting parameters
TOP_N_PLOT = 120        # Top N frequent words to project into 2D t-SNE
TOP_N_ANNOTATE = 45     # Number of most frequent words labeled on the 3-panel plot
N_CLUSTERS = 5          # K-Means clusters for structural comparison

VOYNICH_SPOTLIGHT = ["daiin", "ol", "chedy", "shedy", "aiin", "qokeedy", "chol", "qokain"]


# ==========================================
# 2. Data Loading & Word2Vec Training
# ==========================================
def load_sentences(file_path: Path) -> list[list[str]]:
    """Read cleaned text file and split each non-empty line into a list of words."""
    text = file_path.read_text(encoding="utf-8")
    sentences = [line.split() for line in text.splitlines() if line.strip()]
    return sentences


def train_word2vec(sentences: list[list[str]]) -> Word2Vec:
    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        sg=SG,
        epochs=EPOCHS,
        seed=SEED,
        workers=WORKERS,
    )
    return model


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


# ==========================================
# 3. Quantitative Embedding Analysis
# ==========================================
def analyze_corpus(name: str, sentences: list[list[str]], model: Word2Vec) -> dict:
    all_words = [w for sent in sentences for w in sent]
    word_counts = Counter(all_words)
    vocab = list(model.wv.index_to_key)  # Already sorted by descending frequency

    top_n = min(TOP_N_PLOT, len(vocab))
    top_words = vocab[:top_n]
    raw_vecs = np.array([model.wv[w] for w in top_words], dtype=np.float32)
    norm_vecs = normalize_vectors(raw_vecs)

    # Pairwise cosine similarity matrix for top words
    sim_matrix = norm_vecs @ norm_vecs.T
    np.fill_diagonal(sim_matrix, -1.0)

    # Top-1 and Top-5 nearest neighbor similarities for each top word
    top1_sims = sim_matrix.max(axis=1)
    top5_sims = np.sort(sim_matrix, axis=1)[:, -5:].mean(axis=1)

    # Off-diagonal global pairwise cosine similarity
    triu_idx = np.triu_indices(top_n, k=1)
    global_sims = sim_matrix[triu_idx]

    # K-Means clustering on L2-normalized vectors (spherical k-means approx.)
    k = min(N_CLUSTERS, max(2, top_n // 10))
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(norm_vecs)
    sil_score = float(silhouette_score(norm_vecs, cluster_labels, metric="cosine"))

    # t-SNE 2D projection
    perplexity = min(30, max(5, (top_n - 1) // 4))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    )
    coords_2d = tsne.fit_transform(norm_vecs)

    # Collect nearest neighbors for top 10 frequent words (+ spotlight words for Voynich)
    probe_words = list(top_words[:10])
    if name == "Voynich":
        for w in VOYNICH_SPOTLIGHT:
            if w in model.wv and w not in probe_words:
                probe_words.append(w)

    neighbors_dict = {}
    for w in probe_words:
        nn = model.wv.most_similar(w, topn=8)
        neighbors_dict[w] = [(nbr, round(float(score), 4)) for nbr, score in nn]

    return {
        "name": name,
        "total_tokens": len(all_words),
        "unique_words": len(word_counts),
        "vocab_min_count": len(vocab),
        "top_words": top_words,
        "top_counts": [word_counts[w] for w in top_words],
        "coords_2d": coords_2d,
        "cluster_labels": cluster_labels,
        "top1_sims": top1_sims,
        "top5_sims": top5_sims,
        "metrics": {
            "total_tokens": len(all_words),
            "unique_words": len(word_counts),
            "vocab_min_count": len(vocab),
            "mean_global_cos_sim": round(float(global_sims.mean()), 4),
            "std_global_cos_sim": round(float(global_sims.std()), 4),
            "mean_top1_cos_sim": round(float(top1_sims.mean()), 4),
            "mean_top5_cos_sim": round(float(top5_sims.mean()), 4),
            "silhouette_cosine_k5": round(sil_score, 4),
        },
        "neighbors": neighbors_dict,
    }


# ==========================================
# 4. Visualizations
# ==========================================
def plot_tsne_comparison(results: list[dict], output_dir: Path):
    """3-panel side-by-side t-SNE comparison colored by K-Means cluster."""
    fig, axes = plt.subplots(1, len(results), figsize=(19, 6.2))
    if len(results) == 1:
        axes = [axes]

    fig.suptitle(
        f"Word2Vec (Skip-gram, dim={VECTOR_SIZE}, win={WINDOW}) — t-SNE of Top {TOP_N_PLOT} Words",
        fontsize=14,
        fontweight="bold",
    )

    cmap = plt.cm.tab10

    for ax, res in zip(axes, results):
        coords = res["coords_2d"]
        labels = res["cluster_labels"]
        words = res["top_words"]
        counts = res["top_counts"]
        m = res["metrics"]

        # Scale marker size gently by log word frequency
        sizes = [25 + 18 * math.log2(max(2, c)) for c in counts]

        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=labels,
            cmap=cmap,
            s=sizes,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.5,
        )

        # Annotate top frequent words
        for i in range(min(TOP_N_ANNOTATE, len(words))):
            ax.annotate(
                words[i],
                (coords[i, 0], coords[i, 1]),
                fontsize=7.5,
                alpha=0.9,
                xytext=(3, 2),
                textcoords="offset points",
            )

        ax.set_title(
            f"{res['name']}\n"
            f"Vocab (≥{MIN_COUNT}): {m['vocab_min_count']:,} | "
            f"Top-5 Sim: {m['mean_top5_cos_sim']:.3f} | "
            f"Silhouette: {m['silhouette_cosine_k5']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "tsne_comparison_3_corpora.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved 3-corpus t-SNE comparison: {out_path}")


def classify_voynich_morphology(word: str) -> str:
    """Group Voynich EVA words by well-known morphological prefixes/suffixes."""
    if word.startswith("qo"):
        return "Prefix: qo-"
    if word.endswith("dy"):
        return "Suffix: -dy"
    if word.endswith("aiin") or word.endswith("iin") or word.endswith("in"):
        return "Suffix: -in / -aiin"
    if word.endswith(("ol", "or", "al", "ar")):
        return "Suffix: -ol/-or/-al/-ar"
    if word.startswith(("ch", "sh")):
        return "Prefix: ch-/sh-"
    return "Other"


def plot_voynich_morphology(voynich_res: dict, output_dir: Path):
    """Dedicated Voynich t-SNE colored by morphological family."""
    coords = voynich_res["coords_2d"]
    words = voynich_res["top_words"]
    counts = voynich_res["top_counts"]

    groups = [classify_voynich_morphology(w) for w in words]
    group_colors = {
        "Prefix: qo-": "#D62728",
        "Suffix: -dy": "#1F77B4",
        "Suffix: -in / -aiin": "#2CA02C",
        "Suffix: -ol/-or/-al/-ar": "#FF7F0E",
        "Prefix: ch-/sh-": "#9467BD",
        "Other": "#7F7F7F",
    }

    fig, ax = plt.subplots(figsize=(11, 8))
    for grp, color in group_colors.items():
        idxs = [i for i, g in enumerate(groups) if g == grp]
        if not idxs:
            continue
        sizes = [30 + 20 * math.log2(max(2, counts[i])) for i in idxs]
        ax.scatter(
            coords[idxs, 0],
            coords[idxs, 1],
            c=color,
            s=sizes,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.6,
            label=f"{grp} ({len(idxs)})",
        )

    # Label top 80 Voynich words for rich inspection
    for i in range(min(80, len(words))):
        ax.annotate(
            words[i],
            (coords[i, 0], coords[i, 1]),
            fontsize=8,
            alpha=0.92,
            xytext=(3, 2),
            textcoords="offset points",
        )

    ax.set_title(
        f"Voynich Word2Vec t-SNE (Top {len(words)} Words) Colored by Morphological Family",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Morphological Group", fontsize=9.5, loc="best")

    plt.tight_layout()
    out_path = output_dir / "voynich_morphology_tsne.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved Voynich morphology t-SNE: {out_path}")


def plot_metrics_comparison(results: list[dict], output_dir: Path):
    """Compare nearest-neighbor cosine similarity distributions & Silhouette scores."""
    palette = {
        "Voynich": "#D62728",
        "Latin (De Bello Gallico)": "#1F77B4",
        "Baseline: Cardan Grille": "#E377C2",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Distributional Space Geometry: Voynich vs. Latin vs. Cardan Grille",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Boxplot of Top-5 Neighbor Cosine Similarities
    ax1 = axes[0]
    data_top5 = [r["top5_sims"] for r in results]
    short_names = [r["name"].split(" (")[0].replace("Baseline: ", "Base:\n") for r in results]
    bp = ax1.boxplot(data_top5, tick_labels=short_names, patch_artist=True, widths=0.5)
    for patch, r in zip(bp["boxes"], results):
        patch.set_facecolor(palette.get(r["name"], "#4C72B0"))
        patch.set_alpha(0.8)

    ax1.set_title(f"Top-5 Nearest-Neighbor Cosine Similarity (Top {TOP_N_PLOT} Words)")
    ax1.set_ylabel("Mean Cosine Similarity to Top-5 Neighbors")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Bar chart of Global Mean Sim vs. Silhouette Score
    ax2 = axes[1]
    x = np.arange(len(results))
    width = 0.34
    global_means = [r["metrics"]["mean_global_cos_sim"] for r in results]
    silhouettes = [r["metrics"]["silhouette_cosine_k5"] for r in results]

    b1 = ax2.bar(x - width / 2, global_means, width, label="Mean Global Pairwise Sim", color="#55A868", edgecolor="black")
    b2 = ax2.bar(x + width / 2, silhouettes, width, label="K-Means Silhouette (k=5, cosine)", color="#4C72B0", edgecolor="black")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names)
    ax2.set_title("Vector Space Isotropy vs. Cluster Separation")
    ax2.set_ylabel("Score")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    out_path = output_dir / "embedding_metrics_comparison.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved embedding metrics comparison: {out_path}")


# ==========================================
# 5. Report Saving
# ==========================================
def save_reports(results: list[dict], output_dir: Path):
    summary = {
        r["name"]: {
            "metrics": r["metrics"],
            "neighbors": r["neighbors"],
        }
        for r in results
    }
    json_path = output_dir / "word2vec_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = []
    report_lines.append("WORD2VEC NEAREST NEIGHBORS & GEOMETRY REPORT")
    report_lines.append("=" * 65)
    report_lines.append(
        f"Config: Skip-gram (sg={SG}), dim={VECTOR_SIZE}, window={WINDOW}, "
        f"min_count={MIN_COUNT}, epochs={EPOCHS}, seed={SEED}\n"
    )

    for r in results:
        m = r["metrics"]
        report_lines.append("=" * 65)
        report_lines.append(f"CORPUS: {r['name']}")
        report_lines.append(
            f"Tokens: {m['total_tokens']:,} | Unique: {m['unique_words']:,} | "
            f"Vocab (≥{MIN_COUNT}): {m['vocab_min_count']:,}"
        )
        report_lines.append(
            f"Mean Global Sim: {m['mean_global_cos_sim']:.4f} (±{m['std_global_cos_sim']:.4f}) | "
            f"Mean Top-1 Sim: {m['mean_top1_cos_sim']:.4f} | "
            f"Mean Top-5 Sim: {m['mean_top5_cos_sim']:.4f} | "
            f"Silhouette (k=5): {m['silhouette_cosine_k5']:.4f}"
        )
        report_lines.append("-" * 65)
        report_lines.append("Nearest Neighbors (Top Frequent / Spotlight Words):")
        for word, nbrs in r["neighbors"].items():
            nbr_str = ", ".join(f"{w} ({s:.2f})" for w, s in nbrs)
            report_lines.append(f"  {word:<12} -> {nbr_str}")
        report_lines.append("")

    report_text = "\n".join(report_lines)
    report_path = output_dir / "word2vec_neighbors_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"[Report] Saved neighbors report: {report_path}")
    print(f"[Report] Saved JSON summary:     {json_path}")


# ==========================================
# 6. Main
# ==========================================
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for name, filename in CORPORA.items():
        file_path = DATA_DIR / filename
        if not file_path.exists():
            print(f"[WARNING] Missing file, skipping: {file_path}")
            continue

        print("\n" + "=" * 60)
        print(f"Training Word2Vec on: {name} ({file_path.name})")
        print("=" * 60)

        sentences = load_sentences(file_path)
        model = train_word2vec(sentences)
        res = analyze_corpus(name, sentences, model)
        results.append(res)

        m = res["metrics"]
        print(
            f"Vocab (≥{MIN_COUNT}): {m['vocab_min_count']:,} | "
            f"Top-5 Sim: {m['mean_top5_cos_sim']:.3f} | "
            f"Global Sim: {m['mean_global_cos_sim']:.3f} | "
            f"Silhouette: {m['silhouette_cosine_k5']:.3f}"
        )
        print("Sample nearest neighbors:")
        for word in list(res["neighbors"].keys())[:5]:
            nbrs = ", ".join(f"{w}({s:.2f})" for w, s in res["neighbors"][word][:5])
            print(f"  {word:<10} -> {nbrs}")

    if not results:
        raise FileNotFoundError(f"No corpus files found in {DATA_DIR}")

    print("\nGenerating comparative visualizations...")
    plot_tsne_comparison(results, RESULTS_DIR)
    plot_metrics_comparison(results, RESULTS_DIR)

    for r in results:
        if r["name"] == "Voynich":
            plot_voynich_morphology(r, RESULTS_DIR)

    save_reports(results, RESULTS_DIR)
    print(f"\nAll Word2Vec analyses completed! Outputs in: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()