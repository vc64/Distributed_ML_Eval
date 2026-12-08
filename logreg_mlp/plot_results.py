import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "logreg": "Logistic Regression (15 ep)",
    "mlp": "MLP (20 ep)",
}

MODEL_COLORS = {
    "logreg": "#1f77b4",
    "mlp": "#d95f02",
}

MODEL_MARKERS = {
    "logreg": "o",
    "mlp": "s",
}


def load_and_aggregate(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    agg = (
        df.groupby(["model", "world_size"], as_index=False)
        .agg(
            trials=("trial", "count"),
            time_mean=("train_sec", "mean"),
            time_std=("train_sec", "std"),
            rss_mean=("max_peak_rss_mb", "mean"),
            rss_std=("max_peak_rss_mb", "std"),
            acc_mean=("test_acc", "mean"),
            acc_std=("test_acc", "std"),
            f1_mean=("test_macro_f1", "mean"),
            f1_std=("test_macro_f1", "std"),
        )
        .fillna(0.0)
        .sort_values(["model", "world_size"])
    )

    # Compute Speedup (T_1 / T_K) and Scaling Efficiency (S / K * 100) per model
    t1_map = agg[agg["world_size"] == 1].set_index("model")["time_mean"].to_dict()
    agg["speedup"] = agg.apply(lambda r: t1_map[r["model"]] / r["time_mean"], axis=1)
    agg["efficiency_pct"] = (agg["speedup"] / agg["world_size"]) * 100.0
    return agg


def style_axes(ax, workers, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(workers)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_time(ax, agg, workers):
    for model, sub in agg.groupby("model"):
        ax.errorbar(
            sub["world_size"],
            sub["time_mean"],
            yerr=sub["time_std"],
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model),
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2,
            capsize=4,
        )
    style_axes(ax, workers, "Workers (K)", "Training Time (s)", "Training Time vs. Workers")
    ax.legend()


def plot_speedup(ax, agg, workers):
    for model, sub in agg.groupby("model"):
        ax.plot(
            sub["world_size"],
            sub["speedup"],
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model),
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2,
        )
    ax.plot(workers, workers, linestyle=":", color="gray", linewidth=1.5, label="Ideal Linear (S = K)")
    ax.axhline(1.0, linestyle="--", color="black", alpha=0.35, linewidth=1)
    style_axes(ax, workers, "Workers (K)", "Speedup (T₁ / Tₖ)", "Strong Scaling Speedup")
    ax.legend()


def plot_efficiency(ax, agg, workers):
    for model, sub in agg.groupby("model"):
        ax.plot(
            sub["world_size"],
            sub["efficiency_pct"],
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model),
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2,
        )
    ax.axhline(100.0, linestyle=":", color="gray", linewidth=1.5, label="Ideal (100%)")
    style_axes(ax, workers, "Workers (K)", "Scaling Efficiency (%)", "Scaling Efficiency")
    ax.set_ylim(0, 110)
    ax.legend()


def plot_accuracy_f1(ax, agg, workers):
    short_names = {"logreg": "LogReg", "mlp": "MLP"}
    acc_markers = {"logreg": "o", "mlp": "s"}
    f1_markers = {"logreg": "^", "mlp": "D"}

    for model, sub in agg.groupby("model"):
        color = MODEL_COLORS.get(model)
        name = short_names.get(model, model)

        # Accuracy: solid line + filled marker
        ax.plot(
            sub["world_size"],
            sub["acc_mean"],
            label=f"{name} — Accuracy",
            color=color,
            marker=acc_markers.get(model, "o"),
            markersize=6.5,
            linestyle="-",
            linewidth=2.2,
        )

        # Macro-F1: dashed line + hollow marker with colored outline
        ax.plot(
            sub["world_size"],
            sub["f1_mean"],
            label=f"{name} — Macro-F1",
            color=color,
            marker=f1_markers.get(model, "^"),
            markersize=6.5,
            markerfacecolor="white",
            markeredgewidth=1.8,
            linestyle=(0, (3, 2)),
            linewidth=2.0,
        )

    style_axes(ax, workers, "Workers (K)", "Score", "Test Accuracy & Macro-F1 vs. Workers")
    ax.set_ylim(0.45, 0.95)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=3.5,
        columnspacing=1.5,
    )


def plot_peak_rss(ax, agg, workers):
    for model, sub in agg.groupby("model"):
        ax.errorbar(
            sub["world_size"],
            sub["rss_mean"],
            yerr=sub["rss_std"],
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model),
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2,
            capsize=4,
        )
    style_axes(ax, workers, "Workers (K)", "Max Peak RSS per Worker (MB)", "Peak Memory Usage vs. Workers")
    ax.set_ylim(500, 600)
    ax.legend()


def save_single(plot_fn, agg, workers, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=200)
    plot_fn(ax, agg, workers)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot PyTorch DDP scaling results.")
    parser.add_argument("--csv", type=Path, default=Path("results/scaling_results_multi_trial.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    agg = load_and_aggregate(args.csv)
    workers = sorted(agg["world_size"].unique())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(agg.to_string(index=False))

    # 1. Save individual figures
    save_single(plot_training_time, agg, workers, args.out_dir / "training_time.png")
    save_single(plot_speedup, agg, workers, args.out_dir / "speedup.png")
    save_single(plot_efficiency, agg, workers, args.out_dir / "efficiency.png")
    save_single(plot_accuracy_f1, agg, workers, args.out_dir / "accuracy_f1.png")
    save_single(plot_peak_rss, agg, workers, args.out_dir / "peak_rss.png")

    # 2. Save combined 2x2 overview figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=200)
    plot_training_time(axes[0, 0], agg, workers)
    plot_speedup(axes[0, 1], agg, workers)
    plot_efficiency(axes[1, 0], agg, workers)
    plot_accuracy_f1(axes[1, 1], agg, workers)
    fig.suptitle("PyTorch DDP Strong Scaling (UCI Covertype, Global Batch Size = 2048)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.out_dir / "scaling_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved plots to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()