import csv
import gc
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==========================================
# 1. Experiment Configuration
# ==========================================
DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/voynich_vs_verbose")

BOOKS = {
    "Voynich": "voynich_clean.txt",
    "Latin Verbose Cipher": "baseline_latin_verbose_clean.txt",
}

BLOCK_SIZES = [16, 32, 64, 128, 256]
MAX_ITERS = 2500
EVAL_INTERVAL = 250
EVAL_ITERS = 50

BATCH_SIZE = 32
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
N_EMBD = 128
N_HEAD = 4
N_LAYER = 3
DROPOUT = 0.30
EARLY_STOP_PATIENCE = 3
SEED = 42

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
        self.attn_drop = nn.Dropout(dropout)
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
        x = x + self.attn_drop(attn_out)
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniCharGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(block_size, N_EMBD)
        self.emb_drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(
            [TransformerBlock(N_EMBD, N_HEAD, DROPOUT) for _ in range(N_LAYER)]
        )
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.emb_drop(self.token_emb(idx) + self.pos_emb(pos))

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
    return data[:n], data[n:], len(chars), len(text)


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


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    history = {"steps": [], "train_loss": [], "val_loss": [], "val_bpc": []}
    best_val_bpc = float("inf")
    no_improve_evals = 0
    stopped_early = False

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

            if val_bpc < best_val_bpc - 1e-4:
                best_val_bpc = val_bpc
                no_improve_evals = 0
            elif step > 0:
                no_improve_evals += 1
                if no_improve_evals >= EARLY_STOP_PATIENCE:
                    print(
                        f"  [Early Stop] No Val BPC improvement for "
                        f"{EARLY_STOP_PATIENCE} evals. Stopping at step {step}."
                    )
                    stopped_early = True
                    break

        if step == MAX_ITERS:
            break

        xb, yb = get_batch(train_data, block_size)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

    elapsed = time.time() - start_time
    final_val_bpc = history["val_bpc"][-1]
    best_val_bpc = min(history["val_bpc"])

    print(
        f"  -> Done in {elapsed:.1f}s | Best Val BPC: {best_val_bpc:.3f} | "
        f"Final Val BPC: {final_val_bpc:.3f}"
    )

    del model
    del optimizer
    clear_gpu_memory()

    return {
        "block_size": block_size,
        "vocab_size": vocab_size,
        "elapsed_sec": round(elapsed, 2),
        "best_val_bpc": best_val_bpc,
        "final_val_bpc": final_val_bpc,
        "stopped_early": stopped_early,
        "history": history,
    }


# ==========================================
# 4. Visualization & Saving
# ==========================================
def plot_comparison(all_results: dict, output_dir: Path):
    palette = {
        "Voynich": "#D62728",
        "Latin Verbose Cipher": "#1F77B4",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        "Head-to-Head: Voynich Manuscript vs. Verbose Latin Cipher",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Best Val BPC vs BLOCK_SIZE
    ax1 = axes[0]
    deltas = []
    book_names = list(all_results.keys())
    for name in book_names:
        best_bpcs = [all_results[name][str(bs)]["best_val_bpc"] for bs in BLOCK_SIZES]
        deltas.append(best_bpcs[0] - best_bpcs[-1])
        ax1.plot(
            BLOCK_SIZES,
            best_bpcs,
            marker="D" if name == "Voynich" else "s",
            linestyle="-" if name == "Voynich" else "--",
            linewidth=2.8,
            markersize=7,
            color=palette[name],
            label=f"{name} (256: {best_bpcs[-1]:.3f})",
        )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BLOCK_SIZES)
    ax1.set_xticklabels([str(bs) for bs in BLOCK_SIZES])
    ax1.set_title("Best Validation BPC vs. Context Window")
    ax1.set_xlabel("BLOCK_SIZE (characters, log2 scale)")
    ax1.set_ylabel("Best Validation BPC")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9.5)

    # Panel 2: Long-Range Context Gain
    ax2 = axes[1]
    bars = ax2.bar(
        book_names,
        deltas,
        color=[palette[n] for n in book_names],
        alpha=0.88,
        edgecolor="black",
        width=0.5,
    )
    ax2.set_title("Long-Range Context Gain (BPC@16 − BPC@256)")
    ax2.set_ylabel("Entropy Reduction (BPC)")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, deltas):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.004 if val >= 0 else -0.012),
            f"{val:+.3f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=10,
            fontweight="bold",
        )

    # Panel 3: Convergence at BLOCK_SIZE = 256
    ax3 = axes[2]
    for name in book_names:
        run_256 = all_results[name]["256"]
        ax3.plot(
            run_256["history"]["steps"],
            run_256["history"]["val_bpc"],
            marker="D" if name == "Voynich" else "s",
            linestyle="-" if name == "Voynich" else "--",
            linewidth=2.5,
            markersize=5,
            color=palette[name],
            label=f"{name} (best: {run_256['best_val_bpc']:.3f})",
        )
    ax3.set_title("Validation BPC Convergence (BLOCK_SIZE = 256)")
    ax3.set_xlabel("Training Step")
    ax3.set_ylabel("Validation BPC")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(fontsize=9.5)

    plt.tight_layout()
    out_path = output_dir / "voynich_vs_verbose_latin.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\n[Plot] Saved comparison chart: {out_path}")


def save_outputs(all_results: dict, output_dir: Path):
    (output_dir / "experiment_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Book", "Vocab_Size", "BLOCK_SIZE",
            "Best_Val_BPC", "Final_Val_BPC", "Stopped_Early", "Elapsed_Sec"
        ])
        for book_name, runs in all_results.items():
            for bs in BLOCK_SIZES:
                if str(bs) not in runs:
                    continue
                r = runs[str(bs)]
                writer.writerow([
                    book_name, r["vocab_size"], bs,
                    round(r["best_val_bpc"], 4), round(r["final_val_bpc"], 4),
                    r["stopped_early"], r["elapsed_sec"],
                ])


# ==========================================
# 5. Main
# ==========================================
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting Voynich vs. Verbose Latin on device: {DEVICE.upper()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    all_results = {}
    total_start = time.time()

    for book_name, filename in BOOKS.items():
        file_path = DATA_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing {file_path}. Run generate_verbose_latin.py first."
            )

        print("\n" + "=" * 60)
        print(f"CORPUS: {book_name} ({file_path.name})")
        print("=" * 60)

        train_data, val_data, vocab_size, char_count = load_corpus(file_path)
        print(f"Loaded {char_count:,} characters | Unique vocab: {vocab_size}")

        book_results = {}
        for block_size in BLOCK_SIZES:
            run_data = train_single_run(
                book_name=book_name,
                train_data=train_data,
                val_data=val_data,
                vocab_size=vocab_size,
                block_size=block_size,
            )
            book_results[str(block_size)] = run_data
            all_results[book_name] = book_results
            save_outputs(all_results, RESULTS_DIR)

    plot_comparison(all_results, RESULTS_DIR)

    total_min = (time.time() - total_start) / 60
    print("\n" + "=" * 60)
    print(f"COMPLETED in {total_min:.1f} minutes! Results in: {RESULTS_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()