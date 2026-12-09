import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "logreg": "Logistic Regression (15 ep)",
    "mlp": "MLP (20 ep)",
}

SHORT_LABELS = {
    "logreg": "LogReg",
    "mlp": "MLP",
}

MODEL_COLORS = {
    "logreg": "#1f77b4",
    "mlp": "#d95f02",
}

MODEL_MARKERS = {
    "logreg": "o",
    "mlp": "s",
}


def load_and_merge(ddp_csv, no_sync_csv):
    # load and merge data across trials and no-sync experiments
    ddp_df = pd.read_csv(ddp_csv)
    ddp_agg = (
        ddp_df.groupby(["model", "world_size"], as_index=False)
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

    t1_ddp = ddp_agg[ddp_agg["world_size"] == 1].set_index("model")["time_mean"].to_dict()
    ddp_agg["speedup"] = ddp_agg.apply(lambda r: t1_ddp[r["model"]] / r["time_mean"], axis=1)
    ddp_agg["efficiency_pct"] = (ddp_agg["speedup"] / ddp_agg["world_size"]) * 100.0

    if no_sync_csv is not None and no_sync_csv.exists():
        ns_df = pd.read_csv(no_sync_csv)
        ns_agg = (
            ns_df.groupby(["model", "world_size"], as_index=False)
            .agg(
                ns_time_mean=("train_sec", "mean"),
                ns_acc_mean=("test_acc", "mean"),
                ns_f1_mean=("test_macro_f1", "mean"),
            )
            .sort_values(["model", "world_size"])
        )
        t1_ns = ns_agg[ns_agg["world_size"] == 1].set_index("model")["ns_time_mean"].to_dict()
        ns_agg["ns_speedup"] = ns_agg.apply(lambda r: t1_ns[r["model"]] / r["ns_time_mean"], axis=1)

        merged = pd.merge(ddp_agg, ns_agg, on=["model", "world_size"], how="left")

        # At K=1 there is no DDP sync. for K>1, split into local compute vs. communication
        merged["local_sec"] = np.where(
            merged["world_size"] == 1,
            merged["time_mean"],
            merged["ns_time_mean"],
        )
        merged["comm_sec"] = np.where(
            merged["world_size"] == 1,
            0.0,
            np.maximum(0.0, merged["time_mean"] - merged["ns_time_mean"]),
        )
        merged["comm_pct"] = (merged["comm_sec"] / merged["time_mean"]) * 100.0
        return merged

    return ddp_agg


def style_axes(ax, workers, xlabel, ylabel, title):
    # set up plot style
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(workers)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_time(ax, df, workers):
    # plots training time against number of workers, with std dev. shown across trials
    for model, sub in df.groupby("model"):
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
    style_axes(ax, workers, "Workers (K)", "Training Time (s)", "DDP Training Time vs. Workers")
    ax.legend()


def plot_speedup(ax, df, workers):
    # plots speedup across number of workers
    has_ns = "ns_speedup" in df.columns and df["ns_speedup"].notna().any()

    for model, sub in df.groupby("model"):
        color = MODEL_COLORS.get(model)
        name = SHORT_LABELS.get(model, model)
        ax.plot(
            sub["world_size"],
            sub["speedup"],
            label=f"{name} — DDP",
            color=color,
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2.2,
        )
        if has_ns:
            ax.plot(
                sub["world_size"],
                sub["ns_speedup"],
                label=f"{name} — No-Sync",
                color=color,
                marker=MODEL_MARKERS.get(model, "o"),
                markerfacecolor="white",
                markeredgewidth=1.6,
                linestyle="--",
                linewidth=1.8,
                alpha=0.85,
            )

    ax.axhline(1.0, linestyle=":", color="black", alpha=0.45, linewidth=1.2, label="1.0× Baseline")
    style_axes(ax, workers, "Workers (K)", "Speedup (T₁ / Tₖ)", "Strong Scaling Speedup: DDP vs. No-Sync")
    ax.legend(fontsize=8.5, handlelength=2.8)


def plot_efficiency(ax, df, workers):
    # plots percentage of ideal scaling (100%) against number of workers
    # for 4x workers, we expect 4x scaling ideally, but this visualizes actual scaling
    for model, sub in df.groupby("model"):
        ax.plot(
            sub["world_size"],
            sub["efficiency_pct"],
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model),
            marker=MODEL_MARKERS.get(model, "o"),
            linewidth=2,
        )
    ax.axhline(100.0, linestyle=":", color="gray", linewidth=1.5, label="Ideal (100%)")
    style_axes(ax, workers, "Workers (K)", "Scaling Efficiency (%)", "DDP Scaling Efficiency")
    ax.set_ylim(0, 110)
    ax.legend()


def plot_accuracy_f1(ax, df, workers):
    # plots performance metrics (accuracy and macro F1) across worker counts
    acc_markers = {"logreg": "o", "mlp": "s"}
    f1_markers = {"logreg": "^", "mlp": "D"}

    for model, sub in df.groupby("model"):
        color = MODEL_COLORS.get(model)
        name = SHORT_LABELS.get(model, model)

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

    style_axes(ax, workers, "Workers (K)", "Score", "DDP Test Accuracy & Macro-F1 vs. Workers")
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


def plot_peak_rss(ax, df, workers):
    # plots peak memory usage across number of workers
    for model, sub in df.groupby("model"):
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


def plot_comm_breakdown(df: pd.DataFrame, out_path: Path):
    # creates communication overhead breakdown plots, visualizing roughly how much of training time is taken by communication
    models = [m for m in ["logreg", "mlp"] if m in df["model"].unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.8), dpi=200)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = df[df["model"] == model].sort_values("world_size")
        x = np.arange(len(sub))
        labels = [str(k) for k in sub["world_size"]]

        local_vals = sub["local_sec"].to_numpy()
        comm_vals = sub["comm_sec"].to_numpy()
        totals = local_vals + comm_vals
        comm_pcts = sub["comm_pct"].to_numpy()

        ax.bar(x, local_vals, width=0.62, label="Local Compute + DataLoader (No-Sync)", color="#2b8cbe")
        ax.bar(x, comm_vals, bottom=local_vals, width=0.62, label="DDP Communication / Sync", color="#e34a33")

        y_pad = max(totals) * 0.025
        for xi, tot, pct, k in zip(x, totals, comm_pcts, sub["world_size"]):
            if k > 1:
                ax.text(
                    xi,
                    tot + y_pad,
                    f"{pct:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#b30000",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Workers (K)")
        ax.set_ylabel("Training Time (s)")
        ax.set_title(f"{MODEL_LABELS.get(model, model)}", fontweight="bold")
        ax.set_ylim(0, max(totals) * 1.16)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(
        "Training Time Breakdown: Local Compute vs. DDP Communication (% = Comm Share)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mlp_acc_degradation(df: pd.DataFrame, workers, out_path: Path):
    # visualizes how performance degrades when no-sync is enabled (communication disabled between nodes)
    sub = df[df["model"] == "mlp"].sort_values("world_size")
    if sub.empty or "ns_acc_mean" not in sub.columns or sub["ns_acc_mean"].isna().all():
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=200)
    color = MODEL_COLORS["mlp"]

    ax.plot(sub["world_size"], sub["acc_mean"], label="DDP — Accuracy", color=color, marker="s", linewidth=2.2)
    ax.plot(
        sub["world_size"],
        sub["f1_mean"],
        label="DDP — Macro-F1",
        color=color,
        marker="D",
        markerfacecolor="white",
        markeredgewidth=1.8,
        linestyle=(0, (3, 2)),
        linewidth=2.0,
    )
    ax.plot(
        sub["world_size"],
        sub["ns_acc_mean"],
        label="No-Sync — Accuracy",
        color="#636363",
        marker="s",
        linewidth=2.0,
        alpha=0.9,
    )
    ax.plot(
        sub["world_size"],
        sub["ns_f1_mean"],
        label="No-Sync — Macro-F1",
        color="#636363",
        marker="D",
        markerfacecolor="white",
        markeredgewidth=1.8,
        linestyle=(0, (3, 2)),
        linewidth=1.8,
        alpha=0.9,
    )

    style_axes(ax, workers, "Workers (K)", "Score", "MLP Quality Trade-off: Synchronized DDP vs. No-Sync")
    ax.set_ylim(0.70, 0.92)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9, handlelength=3.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_single(plot_fn, df, workers, out_path: Path):
    # helper to save a single plot
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=200)
    plot_fn(ax, df, workers)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot extended PyTorch DDP and No-Sync scaling results.")
    parser.add_argument("--ddp-csv", type=Path, default=Path("results/scaling_results_extended.csv"))
    parser.add_argument("--no-sync-csv", type=Path, default=Path("results/scaling_results_no_sync.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    df = load_and_merge(args.ddp_csv, args.no_sync_csv)
    workers = sorted(df["world_size"].unique())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(df.to_string(index=False))

    # save individual plots
    save_single(plot_training_time, df, workers, args.out_dir / "training_time.png")
    save_single(plot_speedup, df, workers, args.out_dir / "speedup.png")
    save_single(plot_efficiency, df, workers, args.out_dir / "efficiency.png")
    save_single(plot_accuracy_f1, df, workers, args.out_dir / "accuracy_f1.png")
    save_single(plot_peak_rss, df, workers, args.out_dir / "peak_rss.png")

    if "comm_sec" in df.columns:
        plot_comm_breakdown(df, args.out_dir / "comm_breakdown.png")
        plot_mlp_acc_degradation(df, workers, args.out_dir / "mlp_ddp_vs_nosync_quality.png")

    # combined plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=200)
    plot_training_time(axes[0, 0], df, workers)
    plot_speedup(axes[0, 1], df, workers)
    plot_efficiency(axes[1, 0], df, workers)
    plot_accuracy_f1(axes[1, 1], df, workers)
    fig.suptitle("PyTorch DDP Strong Scaling (UCI Covertype, Global Batch Size = 2048)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.out_dir / "scaling_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved plots to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()