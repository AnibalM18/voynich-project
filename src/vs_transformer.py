import csv
import gc
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures cleanly without blocking execution
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==========================================
# 1. Experiment Configuration
# ==========================================
DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

BOOKS = {
    "Voynich": "voynich_clean.txt",
    "Latin (De Bello Gallico)": "de_bello_gallico_clean.txt",
    "Spanish (El Quijote)": "el_quijote_clean.txt",
    "English (Frankenstein)": "frankenstein_clean.txt",
    "Esperanto (Krestomatio)": "fundamenta_krestomatio_clean.txt",
}

BLOCK_SIZES = [16, 32, 64, 128, 256]
MAX_ITERS = 2500
EVAL_INTERVAL = 250
EVAL_ITERS = 50

# Uniform batch size keeps gradient variance identical across all block sizes
# and keeps RTX 4060 temperatures and VRAM usage comfortable.
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
N_EMBD = 128
N_HEAD = 4
N_LAYER = 3
DROPOUT = 0.2
SEED = 42

COOLDOWN_BLOCK_SEC = 5
COOLDOWN_BOOK_SEC = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. Mini-Transformer Architecture
# ==========================================
class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(
            n_embd, n_head, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm, attn_mask=causal_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniCharGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(block_size, N_EMBD)
        self.blocks = nn.ModuleList(
            [TransformerBlock(N_EMBD, N_HEAD, DROPOUT) for _ in range(N_LAYER)]
        )
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)

        causal_mask = torch.triu(
            torch.ones(T, T, device=idx.device), diagonal=1
        ).bool()

        for block in self.blocks:
            x = block(x, causal_mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(B * T, -1), targets.view(B * T)
            )
        return logits, loss


# ==========================================
# 3. Training & Evaluation Utilities
# ==========================================
def load_corpus(file_path: Path):
    text = file_path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data, len(chars), len(text)


def get_batch(split_data: torch.Tensor, block_size: int):
    ix = torch.randint(len(split_data) - block_size, (BATCH_SIZE,))
    x = torch.stack([split_data[i : i + block_size] for i in ix])
    y = torch.stack([split_data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor, block_size: int):
    out = {}
    model.eval()
    for name, split_data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split_data, block_size)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def cooldown_gpu(seconds: int, reason: str):
    """Free GPU memory and pause execution to let the RTX 4060 cool down."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print(f"  [Cooldown] {reason}: resting GPU for {seconds}s...")
    time.sleep(seconds)


def train_single_run(
    book_name: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    block_size: int,
):
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = MiniCharGPT(vocab_size=vocab_size, block_size=block_size).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    history = {
        "steps": [],
        "train_loss": [],
        "val_loss": [],
        "val_bpc": [],
    }

    start_time = time.time()
    print(f"\n--- {book_name} | BLOCK_SIZE={block_size} | Vocab={vocab_size} ---")

    for step in range(MAX_ITERS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, train_data, val_data, block_size)
            val_bpc = losses["val"] / math.log(2)

            history["steps"].append(step)
            history["train_loss"].append(round(losses["train"], 5))
            history["val_loss"].append(round(losses["val"], 5))
            history["val_bpc"].append(round(val_bpc, 5))

            print(
                f"Step {step:4d} | Train Loss: {losses['train']:.4f} | "
                f"Val Loss: {losses['val']:.4f} | Val BPC: {val_bpc:.3f}"
            )

        if step == MAX_ITERS:
            break

        xb, yb = get_batch(train_data, block_size)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.time() - start_time
    best_val_bpc = min(history["val_bpc"])
    final_val_bpc = history["val_bpc"][-1]

    print(
        f"  -> Done in {elapsed:.1f}s | Best Val BPC: {best_val_bpc:.3f} | "
        f"Final Val BPC: {final_val_bpc:.3f}"
    )

    # Explicitly release model & optimizer references
    del model
    del optimizer

    return {
        "block_size": block_size,
        "vocab_size": vocab_size,
        "elapsed_sec": round(elapsed, 2),
        "best_val_bpc": best_val_bpc,
        "final_val_bpc": final_val_bpc,
        "history": history,
    }


# ==========================================
# 4. Visualization (Individual & Comparative)
# ==========================================
def slugify(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


def plot_individual_book(book_name: str, book_results: dict, output_dir: Path):
    """Generate a 2-panel figure for a single book."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"{book_name} — Mini-Transformer Context Scaling ({MAX_ITERS} iters)",
        fontsize=14,
        fontweight="bold",
    )

    colors = plt.cm.viridis([i / (len(BLOCK_SIZES) - 1) for i in range(len(BLOCK_SIZES))])

    # Left panel: Validation BPC learning curves
    ax1 = axes[0]
    best_bpcs = []
    for idx, bs in enumerate(BLOCK_SIZES):
        run = book_results[str(bs)]
        steps = run["history"]["steps"]
        val_bpc = run["history"]["val_bpc"]
        best_bpcs.append(run["best_val_bpc"])
        ax1.plot(
            steps,
            val_bpc,
            marker="o",
            markersize=4,
            linewidth=2,
            color=colors[idx],
            label=f"BLOCK_SIZE={bs} (best: {run['best_val_bpc']:.3f})",
        )

    ax1.set_title("Validation BPC over Training Steps")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation BPC (lower = more predictable)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    # Right panel: Best Val BPC vs Block Size
    ax2 = axes[1]
    x_pos = range(len(BLOCK_SIZES))
    bars = ax2.bar(x_pos, best_bpcs, color=colors, alpha=0.85, edgecolor="black")
    ax2.plot(x_pos, best_bpcs, color="#222222", marker="o", linewidth=1.8)
    ax2.set_xticks(list(x_pos))
    ax2.set_xticklabels([str(bs) for bs in BLOCK_SIZES])
    ax2.set_title("Best Validation BPC by Context Window")
    ax2.set_xlabel("BLOCK_SIZE (characters)")
    ax2.set_ylabel("Best Validation BPC")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    y_min = min(best_bpcs) - 0.12
    y_max = max(best_bpcs) + 0.12
    ax2.set_ylim(max(0, y_min), y_max)

    for bar, val in zip(bars, best_bpcs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    out_path = output_dir / f"individual_{slugify(book_name)}.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved individual chart: {out_path}")


def plot_comparative_results(all_results: dict, output_dir: Path):
    """Generate comparative figures across all processed books."""
    book_names = list(all_results.keys())
    palette = {
        "Voynich": "#D62728",
        "Latin (De Bello Gallico)": "#1F77B4",
        "Spanish (El Quijote)": "#FF7F0E",
        "English (Frankenstein)": "#2CA02C",
        "Esperanto (Krestomatio)": "#9467BD",
    }

    # --- Figure 1: Best Val BPC Scaling + Long-Range Context Gain ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        f"Voynich Manuscript vs. Control Languages ({MAX_ITERS} iterations)",
        fontsize=15,
        fontweight="bold",
    )

    # Panel A: Best Val BPC vs BLOCK_SIZE
    ax1 = axes[0]
    deltas = []
    for name in book_names:
        best_bpcs = [all_results[name][str(bs)]["best_val_bpc"] for bs in BLOCK_SIZES]
        delta = best_bpcs[0] - best_bpcs[-1]  # BPC(16) - BPC(256)
        deltas.append(delta)

        is_voynich = name == "Voynich"
        ax1.plot(
            BLOCK_SIZES,
            best_bpcs,
            marker="D" if is_voynich else "o",
            markersize=7 if is_voynich else 5.5,
            linewidth=3.0 if is_voynich else 2.0,
            color=palette.get(name, None),
            label=f"{name} (256: {best_bpcs[-1]:.3f})",
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BLOCK_SIZES)
    ax1.set_xticklabels([str(bs) for bs in BLOCK_SIZES])
    ax1.set_title("Best Validation BPC vs. Context Window")
    ax1.set_xlabel("BLOCK_SIZE (characters, log2 scale)")
    ax1.set_ylabel("Best Validation BPC (lower = more predictable)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    # Panel B: Context Gain (BPC at 16 minus BPC at 256)
    ax2 = axes[1]
    short_labels = [n.split(" (")[0] for n in book_names]
    bar_colors = [palette.get(n, "#4C72B0") for n in book_names]
    bars = ax2.bar(short_labels, deltas, color=bar_colors, alpha=0.88, edgecolor="black")
    ax2.set_title("Long-Range Context Gain (BPC@16 − BPC@256)")
    ax2.set_ylabel("Entropy Reduction (Bits per Character)")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, deltas):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.004 if val >= 0 else -0.012),
            f"{val:+.3f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    comp_path = output_dir / "comparison_all_books.png"
    plt.savefig(comp_path, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved comparative chart: {comp_path}")

    # --- Figure 2: Learning Curves Comparison at BLOCK_SIZE = 256 ---
    fig2, ax = plt.subplots(figsize=(9, 5.5))
    for name in book_names:
        run_256 = all_results[name]["256"]
        is_voynich = name == "Voynich"
        ax.plot(
            run_256["history"]["steps"],
            run_256["history"]["val_bpc"],
            marker="D" if is_voynich else "o",
            markersize=5 if is_voynich else 4,
            linewidth=3.0 if is_voynich else 2.0,
            color=palette.get(name, None),
            label=f"{name} (best: {run_256['best_val_bpc']:.3f})",
        )

    ax.set_title(f"Validation BPC Convergence at BLOCK_SIZE = 256 ({MAX_ITERS} iters)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation BPC")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9.5)
    plt.tight_layout()

    curve_path = output_dir / "comparison_curves_256.png"
    plt.savefig(curve_path, dpi=180)
    plt.close(fig2)
    print(f"[Plot] Saved BLOCK_SIZE=256 curves chart: {curve_path}")


def save_outputs(all_results: dict, output_dir: Path):
    json_path = output_dir / "experiment_results.json"
    json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Book", "Vocab_Size", "BLOCK_SIZE",
            "Best_Val_BPC", "Final_Val_BPC", "Elapsed_Sec"
        ])
        for book_name, runs in all_results.items():
            for bs in BLOCK_SIZES:
                if str(bs) not in runs:
                    continue
                r = runs[str(bs)]
                writer.writerow([
                    book_name,
                    r["vocab_size"],
                    bs,
                    round(r["best_val_bpc"], 4),
                    round(r["final_val_bpc"], 4),
                    r["elapsed_sec"],
                ])


# ==========================================
# 5. Main Orchestrator
# ==========================================
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting comparative experiment on device: {DEVICE.upper()}")
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")

    # Verify available corpora before starting
    available_books = []
    for name, filename in BOOKS.items():
        path = DATA_DIR / filename
        if path.exists():
            available_books.append((name, path))
        else:
            print(f"[WARNING] Missing file, skipping: {path}")

    if not available_books:
        raise FileNotFoundError(f"No cleaned corpus files found in {DATA_DIR}")

    all_results = {}
    total_start = time.time()

    for book_idx, (book_name, file_path) in enumerate(available_books):
        print("\n" + "=" * 65)
        print(f"BOOK {book_idx + 1}/{len(available_books)}: {book_name} ({file_path.name})")
        print("=" * 65)

        train_data, val_data, vocab_size, char_count = load_corpus(file_path)
        print(f"Loaded {char_count:,} characters | Unique vocab: {vocab_size}")

        book_results = {}
        for bs_idx, block_size in enumerate(BLOCK_SIZES):
            run_data = train_single_run(
                book_name=book_name,
                train_data=train_data,
                val_data=val_data,
                vocab_size=vocab_size,
                block_size=block_size,
            )
            book_results[str(block_size)] = run_data

            # Save progress incrementally after every run
            all_results[book_name] = book_results
            save_outputs(all_results, RESULTS_DIR)

            # 5-second cooldown between block sizes (within the same book)
            if bs_idx < len(BLOCK_SIZES) - 1:
                cooldown_gpu(
                    COOLDOWN_BLOCK_SEC,
                    f"Finished BLOCK_SIZE={block_size} for {book_name}",
                )

        # Generate this book's individual chart immediately upon finishing it
        plot_individual_book(book_name, book_results, RESULTS_DIR)

        # 10-second cooldown between books
        if book_idx < len(available_books) - 1:
            cooldown_gpu(
                COOLDOWN_BOOK_SEC,
                f"Finished book '{book_name}'",
            )

    # Generate final comparative charts across all books
    plot_comparative_results(all_results, RESULTS_DIR)

    total_min = (time.time() - total_start) / 60
    print("\n" + "=" * 65)
    print(f"ALL EXPERIMENTS COMPLETED in {total_min:.1f} minutes!")
    print(f"Results & charts saved in: {RESULTS_DIR.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()