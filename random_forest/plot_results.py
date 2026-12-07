"""Plot the random forest experiment results.

Reads the run CSVs in results/ and writes PNG figures plus a Markdown table
to results/plots/. Only runs from --since onward are plotted, so results
from other hosts or setups are not mixed in.

Each run is labeled by what the GPU was doing during its fit, from
results/gpu_usage.csv: on the GB10 the GPU shares memory with the CPU, and
GPU inference slows CPU tree fitting. Runs whose fit window the GPU log covers
less than 90% of are labeled "not logged".

Usage, from the repository root:
    .venv/bin/python random_forest/plot_results.py
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TREES = 50
WORKERS = [1, 2, 4, 8]
# Results are written after evaluation; allow for it when finding the fit window.
EVAL_PAD_SECONDS = 15
GPU_BUSY_PCT = 20
# A run is labeled from the GPU log if the log covers this much of its fit.
GPU_MIN_COVERAGE = 0.9

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
STATUS_COLOR = {"idle": "#2a78d6", "busy": "#eb6834", "not logged": MUTED}
STATUS_LABEL = {
    "idle": "GPU idle",
    "busy": "GPU busy (llama-server)",
    "not logged": "GPU not logged",
}
METRIC_COLOR = "#4a3aa7"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "grid.linestyle": "-",
        "legend.frameon": False,
    }
)


def load_runs(results_dir, since):
    def read(name):
        frame = pd.read_csv(results_dir / name)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
        return frame[frame["timestamp"] >= since].copy()

    sk = read("random_forest_runs.csv")
    sk["node_count"] = 1
    mllib = read("spark_random_forest_runs.csv")
    tree = read("spark_tree_parallel_runs.csv")
    sk["model"], mllib["model"], tree["model"] = "sklearn", "Spark MLlib", "Spark tree-parallel"
    for frame in (sk, mllib, tree):
        frame["node_count"] = frame["node_count"].astype(int)
    tree["trees_per_task"] = [math.ceil(TREES / n) for n in tree["node_count"]]
    tree["seconds_per_tree"] = tree["task_fit_seconds_max"] / tree["trees_per_task"]
    sk["seconds_per_tree"] = sk["training_seconds"] / TREES
    return sk, mllib, tree


def label_gpu(frame, gpu):
    def status(row):
        end = row["timestamp"]
        start = end - pd.Timedelta(seconds=row["training_seconds"] + EVAL_PAD_SECONDS)
        if gpu.empty:
            return "not logged"
        covered = (end - max(start, gpu["timestamp"].iloc[0])) / (end - start)
        if covered < GPU_MIN_COVERAGE:
            return "not logged"
        window = gpu[(gpu["timestamp"] >= start) & (gpu["timestamp"] <= end)]
        return "busy" if (window["gpu_util_pct"] > GPU_BUSY_PCT).any() else "idle"

    frame["gpu"] = frame.apply(status, axis=1)
    return frame


def worker_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(WORKERS)
    ax.set_xticklabels([str(n) for n in WORKERS])
    ax.set_xlim(0.7, 11)
    ax.minorticks_off()
    ax.set_xlabel("Spark workers (1 core each)")
    ax.grid(axis="x", visible=False)


def scatter_status(ax, x, y, statuses, marker="o", size=60):
    for status in STATUS_COLOR:
        mask = [s == status for s in statuses]
        if any(mask):
            ax.scatter(
                [v for v, m in zip(x, mask) if m],
                [v for v, m in zip(y, mask) if m],
                s=size,
                marker=marker,
                color=STATUS_COLOR[status],
                edgecolor=SURFACE,
                linewidth=2,
                zorder=3,
            )


def clean_line(ax, frame, column):
    idle = frame[frame["gpu"] == "idle"].groupby("node_count")[column].median()
    if len(idle) > 1:
        ax.plot(idle.index, idle.values, color=STATUS_COLOR["idle"], linewidth=2,
                solid_capstyle="round", zorder=2)
    return idle


def status_legend(fig, statuses, extra=()):
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8,
               markerfacecolor=STATUS_COLOR[s], markeredgecolor=SURFACE, label=STATUS_LABEL[s])
        for s in STATUS_COLOR
        if s in statuses
    ]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.01), labelcolor=INK_2, handletextpad=0.4)


def plot_fit_time(sk, mllib, tree, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.suptitle("Random forest fit time vs. number of Spark workers",
                 x=0.06, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.06, 0.885, "50 trees, max depth 20, Covertype (464,809 training rows). "
             "Line: median of GPU-idle runs.", color=INK_2, fontsize=9)

    for ax, frame, title in ((axes[0], mllib, "Spark MLlib (row-parallel)"),
                             (axes[1], tree, "Spark tree-parallel")):
        scatter_status(ax, frame["node_count"], frame["training_seconds"], frame["gpu"])
        idle = clean_line(ax, frame, "training_seconds")
        if len(idle):
            n = idle.index.max()
            ax.annotate(f"{idle[n]:.0f} s", (n, idle[n]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_title(title, pad=10)
        ax.set_ylabel("Fit time (s)")
        ax.set_ylim(0, frame["training_seconds"].max() * 1.15)
        worker_axis(ax)

    # sklearn: one core, no Spark - shown left of the 1-worker tick.
    ax = axes[1]
    sk_x = [0.82] * len(sk)
    scatter_status(ax, sk_x, sk["training_seconds"], sk["gpu"], marker="D", size=45)
    ax.annotate("sklearn", (0.82, sk["training_seconds"].min()), xytext=(0, -14),
                textcoords="offset points", ha="center", color=INK_2, fontsize=8)
    ax.set_ylim(0, max(tree["training_seconds"].max(), sk["training_seconds"].max()) * 1.15)

    statuses = set(mllib["gpu"]) | set(tree["gpu"]) | set(sk["gpu"])
    shape = [
        Line2D([], [], marker="o", linestyle="", markersize=7, color=INK_2, label="Spark run"),
        Line2D([], [], marker="D", linestyle="", markersize=6, color=INK_2,
               label="sklearn, 1 core"),
    ]
    status_legend(fig, statuses, shape)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_tree(sk, tree, out):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.suptitle("Seconds per tree on one core, tree-parallel Spark",
                 x=0.08, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.08, 0.885, "Slowest task's fit time / its tree count. "
             "A busy GPU slows every core; GPU-idle runs stay near 0.5 s per tree.",
             color=INK_2, fontsize=9)
    scatter_status(ax, tree["node_count"], tree["seconds_per_tree"], tree["gpu"])
    scatter_status(ax, [0.82] * len(sk), sk["seconds_per_tree"], sk["gpu"], marker="D", size=45)
    ax.annotate("sklearn", (0.82, sk["seconds_per_tree"].min()), xytext=(0, -14),
                textcoords="offset points", ha="center", color=INK_2, fontsize=8)
    idle = clean_line(ax, tree, "seconds_per_tree")
    if len(idle):
        n = idle.index.max()
        ax.annotate(f"{idle[n]:.2f} s/tree idle", (n, idle[n]), xytext=(8, -2),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_ylabel("Seconds per tree")
    ax.set_ylim(0, max(tree["seconds_per_tree"].max(), sk["seconds_per_tree"].max()) * 1.2)
    worker_axis(ax)
    shape = [Line2D([], [], marker="D", linestyle="", markersize=6, color=INK_2,
                    label="sklearn, 1 core")]
    status_legend(fig, set(tree["gpu"]) | set(sk["gpu"]), shape)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_quality(sk, mllib, tree, out):
    models = [("Spark MLlib", mllib), ("Spark tree-parallel", tree), ("sklearn", sk)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    fig.suptitle("Test-set quality by model", x=0.06, ha="left",
                 fontsize=13, fontweight="bold")
    spread = max(
        frame[column].max() - frame[column].min()
        for _, frame in models
        for column in ("accuracy", "macro_f1")
    )
    fig.text(0.06, 0.82, f"Mean over all runs (largest run-to-run range: {spread:.3f}). "
             "Tree-parallel builds the same forest as sklearn.", color=INK_2, fontsize=9)
    for ax, column, title in ((axes[0], "accuracy", "Accuracy"),
                              (axes[1], "macro_f1", "Macro F1")):
        values = [frame[column].mean() for _, frame in models]
        ax.barh(range(len(models)), values, height=0.42, color=METRIC_COLOR, zorder=2)
        for i, v in enumerate(values):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([name for name, _ in models])
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, pad=8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_table(sk, mllib, tree, out):
    lines = [
        "# Random forest results",
        "",
        "Generated by `random_forest/plot_results.py`. GPU column: what the GPU",
        "was doing during the fit (busy GPU inference slows CPU tree fitting on",
        "this host). Timings from busy or unlogged runs are not comparable.",
        "",
        "| time (UTC) | model | workers | GPU | fit (s) | s/tree | accuracy | macro F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = pd.concat([sk, mllib, tree]).sort_values("timestamp")
    for _, r in rows.iterrows():
        per_tree = r.get("seconds_per_tree")
        lines.append(
            f"| {r['timestamp']:%H:%M:%S} | {r['model']} | {r['node_count']} | {r['gpu']} "
            f"| {r['training_seconds']:.1f} "
            f"| {'' if pd.isna(per_tree) else f'{per_tree:.2f}'} "
            f"| {r['accuracy']:.4f} | {r['macro_f1']:.4f} |"
        )
    out.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Plot random forest results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    parser.add_argument("--since", default="2026-12-07T21:30:00+00:00",
                        help="Only plot runs from this UTC time on")
    args = parser.parse_args()

    since = pd.Timestamp(args.since)
    sk, mllib, tree = load_runs(args.results_dir, since)
    gpu_file = args.results_dir / "gpu_usage.csv"
    gpu = pd.read_csv(gpu_file) if gpu_file.exists() else pd.DataFrame(
        columns=["timestamp", "gpu_util_pct"])
    gpu["timestamp"] = pd.to_datetime(gpu["timestamp"], utc=True, format="ISO8601")
    for frame in (sk, mllib, tree):
        label_gpu(frame, gpu)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fit_time(sk, mllib, tree, args.out_dir / "fit_time_vs_workers.png")
    plot_per_tree(sk, tree, args.out_dir / "seconds_per_tree.png")
    plot_quality(sk, mllib, tree, args.out_dir / "accuracy_f1.png")
    write_table(sk, mllib, tree, args.out_dir / "summary.md")
    print(f"wrote figures and summary.md to {args.out_dir}")


if __name__ == "__main__":
    main()
