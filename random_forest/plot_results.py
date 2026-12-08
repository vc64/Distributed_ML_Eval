"""Plot the random forest experiment results.

Reads the run CSVs in results/ and writes PNG figures plus a Markdown table
to results/plots/. Only runs from --since onward are plotted, so results
from other hosts or setups are not mixed in.

The figures show every run plus the median per worker count. summary.md
also labels each run by what the GPU was doing during its fit, from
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
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TREES = 50
WORKER_TICKS = [1, 2, 4, 8, 16]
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
MLLIB_COLOR = "#2a78d6"
TREE_COLOR = "#eb6834"
SKLEARN_COLOR = "#1baf7a"
SHADE = "#f0efec"
CONTAINER_LIMIT_MB = {"worker": 1280, "driver": 2048}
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
    # Spark does not split the seeds evenly (PySpark batches them), so use the
    # trees each worker actually fitted when worker_metrics.csv has them.
    tree["trees_per_task"] = [math.ceil(TREES / n) for n in tree["node_count"]]
    metrics_file = results_dir / "worker_metrics.csv"
    if metrics_file.exists() and "run_id" in tree:
        metrics = pd.read_csv(metrics_file)
        max_trees = metrics[metrics["role"] == "worker"].groupby("run_id")["trees"].max()
        actual = tree["run_id"].map(max_trees)
        tree["trees_per_task"] = actual.fillna(tree["trees_per_task"]).astype(int)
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


def worker_axis(ax, counts, fast_cores=None):
    top = max(counts)
    ticks = [n for n in WORKER_TICKS if n <= top]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(n) for n in ticks])
    ax.set_xlim(0.7, top * 1.4)
    ax.minorticks_off()
    ax.set_xlabel("Spark workers (1 core each)")
    ax.grid(axis="x", visible=False)
    if fast_cores and top > fast_cores:
        # Past the fast cores, workers run on slower ones: not comparable.
        ax.axvspan(fast_cores + 0.5, top * 1.4, color=SHADE, zorder=0, linewidth=0)
        ax.text(fast_cores + 0.6, 1.0, " slower cores", transform=ax.get_xaxis_transform(),
                va="top", ha="left", color=MUTED, fontsize=8)


def scatter(ax, x, y, color, marker="o", size=60):
    ax.scatter(x, y, s=size, marker=marker, color=color, edgecolor=SURFACE,
               linewidth=2, zorder=3)


def median_line(ax, frame, column, color):
    median = frame.groupby("node_count")[column].median()
    ax.plot(median.index, median.values, color=color, linewidth=2,
            solid_capstyle="round", zorder=2)
    return median


def end_label(ax, series, text):
    n = series.index.max()
    ax.annotate(text, (n, series[n]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)


def plot_sklearn(ax, sk, column):
    """sklearn: one core, no Spark - shown left of the 1-worker tick."""
    scatter(ax, [0.82] * len(sk), sk[column], SKLEARN_COLOR, marker="D", size=45)
    ax.annotate("sklearn", (0.82, sk[column].min()), xytext=(0, -14),
                textcoords="offset points", ha="center", color=INK_2, fontsize=8)


def legend(fig, models, sklearn=True):
    handles = [
        Line2D([], [], color=color, linewidth=2, marker="o", markersize=7,
               markeredgecolor=SURFACE, label=label)
        for label, color in models
    ]
    if sklearn:
        handles.append(Line2D([], [], linestyle="", marker="D", markersize=6,
                              color=SKLEARN_COLOR, markeredgecolor=SURFACE,
                              label="sklearn, 1 core"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.01), labelcolor=INK_2, handletextpad=0.5)


def header(fig, title, subtitle, x=0.06):
    fig.suptitle(title, x=x, ha="left", fontsize=13, fontweight="bold")
    fig.text(x, 0.885, subtitle, color=INK_2, fontsize=9)


def finish(fig, out, legend_row=True):
    fig.tight_layout(rect=(0, 0.07 if legend_row else 0, 1, 0.9))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fit_time(sk, mllib, tree, out, fast_cores):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    header(fig, "Random forest fit time vs. number of Spark workers",
           "50 trees, max depth 20, Covertype (464,809 training rows). "
           "Dots: individual runs; line: median.")
    for ax, frame, title, color in (
        (axes[0], mllib, "Spark MLlib (row-parallel)", MLLIB_COLOR),
        (axes[1], tree, "Spark tree-parallel", TREE_COLOR),
    ):
        scatter(ax, frame["node_count"], frame["training_seconds"], color)
        median = median_line(ax, frame, "training_seconds", color)
        end_label(ax, median, f"{median[median.index.max()]:.0f} s")
        ax.set_title(title, pad=10)
        ax.set_ylabel("Fit time (s)")
        ax.set_ylim(0, frame["training_seconds"].max() * 1.15)
        worker_axis(ax, frame["node_count"], fast_cores)
    plot_sklearn(axes[1], sk, "training_seconds")
    axes[1].set_ylim(0, max(tree["training_seconds"].max(), sk["training_seconds"].max()) * 1.15)
    legend(fig, [("Spark MLlib", MLLIB_COLOR), ("Spark tree-parallel", TREE_COLOR)])
    finish(fig, out)


def plot_per_tree(sk, tree, out, fast_cores):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    header(fig, "Seconds per tree on one core, tree-parallel Spark",
           "Slowest task's fit time / its tree count. Dots: individual runs; line: median.",
           x=0.08)
    scatter(ax, tree["node_count"], tree["seconds_per_tree"], TREE_COLOR)
    plot_sklearn(ax, sk, "seconds_per_tree")
    median = median_line(ax, tree, "seconds_per_tree", TREE_COLOR)
    end_label(ax, median, f"{median[median.index.max()]:.2f} s/tree")
    ax.set_ylabel("Seconds per tree")
    ax.set_ylim(0, max(tree["seconds_per_tree"].max(), sk["seconds_per_tree"].max()) * 1.2)
    worker_axis(ax, tree["node_count"], fast_cores)
    legend(fig, [("Spark tree-parallel", TREE_COLOR)])
    finish(fig, out)


# Per-worker metrics (results/worker_metrics.csv) ---------------------------

def load_worker_metrics(results_dir, sk, mllib, tree):
    """Worker rows for the plotted runs, labeled with the model's display name."""
    path = results_dir / "worker_metrics.csv"
    if not path.exists():
        return None
    metrics = pd.read_csv(path)
    names = {}
    for frame in (sk, mllib, tree):
        if "run_id" in frame:
            names.update({run_id: model for run_id, model
                          in zip(frame["run_id"], frame["model"]) if isinstance(run_id, str)})
    metrics = metrics[metrics["run_id"].isin(names)].copy()
    if metrics.empty:
        return None
    metrics["model"] = metrics["run_id"].map(names)
    metrics["node_count"] = metrics["node_count"].astype(int)
    return metrics


def per_run(metrics, role, column, how):
    """One value per run: `how` ("mean" or "max") over the run's containers."""
    rows = metrics[metrics["role"] == role]
    return rows.groupby(["model", "run_id", "node_count"], as_index=False)[column].agg(how)


def model_panel(ax, runs, column, fast_cores, label_fmt):
    """Dots per run and median line for each Spark model; sklearn at the left."""
    for model, color in (("Spark MLlib", MLLIB_COLOR), ("Spark tree-parallel", TREE_COLOR)):
        frame = runs[runs["model"] == model]
        if frame.empty:
            continue
        scatter(ax, frame["node_count"], frame[column], color)
        median = median_line(ax, frame, column, color)
        end_label(ax, median, label_fmt(median[median.index.max()]))
    sk = runs[runs["model"] == "sklearn"]
    if not sk.empty:
        plot_sklearn(ax, sk, column)
    worker_axis(ax, runs.loc[runs["model"] != "sklearn", "node_count"], fast_cores)


def limit_line(ax, mb):
    ax.axhline(mb, color=MUTED, linewidth=1, zorder=1)
    ax.annotate(f"container limit {mb:,} MB", (0, mb), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", color=MUTED, fontsize=8)


SPARK_MODELS = [("Spark MLlib", MLLIB_COLOR), ("Spark tree-parallel", TREE_COLOR)]


def plot_worker_cpu(metrics, out, fast_cores):
    runs = per_run(metrics, "worker", "avg_cpu_cores", "mean")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    header(fig, "CPU use per worker during the fit",
           "Mean over a run's workers of CPU time / fit time (1.0 = core always busy).",
           x=0.08)
    model_panel(ax, runs, "avg_cpu_cores", fast_cores, lambda v: f"{v:.2f}")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("CPU cores used (of 1)")
    legend(fig, SPARK_MODELS)
    finish(fig, out)


def plot_worker_memory(metrics, out, fast_cores):
    workers = per_run(metrics, "worker", "peak_anon_mb", "max")
    driver = per_run(metrics, "driver", "peak_anon_mb", "max")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    header(fig, "Peak process memory during the fit",
           "Highest sampled anonymous memory (excludes file cache), sampled every 0.25 s. "
           "Workers: the largest worker in each run.")
    model_panel(axes[0], workers, "peak_anon_mb", fast_cores, lambda v: f"{v:,.0f} MB")
    limit_line(axes[0], CONTAINER_LIMIT_MB["worker"])
    axes[0].set_title("Largest Spark worker / sklearn container", pad=10)
    if not driver.empty:
        model_panel(axes[1], driver, "peak_anon_mb", fast_cores, lambda v: f"{v:,.0f} MB")
        limit_line(axes[1], CONTAINER_LIMIT_MB["driver"])
    axes[1].set_title("Spark driver (spark-client)", pad=10)
    for ax, limit in zip(axes, CONTAINER_LIMIT_MB.values()):
        ax.set_ylim(0, limit * 1.12)
        ax.set_ylabel("Peak memory (MB)")
    legend(fig, SPARK_MODELS)
    finish(fig, out)


def plot_worker_rows(metrics, out, fast_cores):
    held = per_run(metrics, "worker", "rows_held", "mean")
    read = per_run(metrics, "worker", "rows_read", "mean")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    header(fig, "Training rows per worker",
           "Mean over a run's workers. MLlib splits the rows; tree-parallel gives every "
           "worker all of them and splits the trees.")
    model_panel(axes[0], held, "rows_held", fast_cores, lambda v: f"{v / 1e3:,.0f}k")
    axes[0].set_title("Rows held", pad=10)
    model_panel(axes[1], read, "rows_read", fast_cores, lambda v: f"{v / 1e6:.1f}M")
    axes[1].set_title("Rows read during the fit", pad=10)
    axes[1].annotate("MLlib: records read over all passes\n"
                     "tree-parallel, sklearn: bootstrap rows drawn",
                     (0.98, 0.97), xycoords="axes fraction", ha="right", va="top",
                     color=INK_2, fontsize=8)
    for ax in axes:
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v else "0"))
        ax.set_ylabel("Rows per worker")
    legend(fig, SPARK_MODELS)
    finish(fig, out)


def plot_branches(metrics, out, fast_cores):
    workers = metrics[(metrics["role"] == "worker") & (metrics["model"] == "Spark tree-parallel")]
    if workers.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    header(fig, "Branches built per worker, tree-parallel Spark",
           "Dots: each worker in each run; line: mean. MLlib has none per worker "
           "(its driver picks every split).", x=0.08)
    scatter(ax, workers["node_count"], workers["branches"], TREE_COLOR, size=40)
    mean = workers.groupby("node_count")["branches"].mean()
    ax.plot(mean.index, mean.values, color=TREE_COLOR, linewidth=2,
            solid_capstyle="round", zorder=2)
    total = int(workers["model_branches_total"].iloc[0])
    end_label(ax, mean.loc[[mean.index.min()]], f"{total:,} = whole forest")
    # Uneven seed split: label the busiest and least busy worker at the top count.
    top = workers[workers["node_count"] == workers["node_count"].max()]
    if len(top) > 1:
        for row, dy in ((top.loc[top["branches"].idxmax()], 0),
                        (top.loc[top["branches"].idxmin()], 0)):
            ax.annotate(f"{int(row['trees'])} trees", (row["node_count"], row["branches"]),
                        xytext=(8, dy), textcoords="offset points", va="center",
                        color=INK, fontsize=9)
    ax.set_ylim(0, workers["branches"].max() * 1.15)
    ax.set_ylabel("Branches (split nodes)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e3:g}k" if v else "0"))
    worker_axis(ax, workers["node_count"], fast_cores)
    finish(fig, out, legend_row=False)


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
    # Earlier runs: MLlib cached all training data on one worker, and a GPU
    # job on the same host slowed many fits. 22:45Z is the first fixed run.
    parser.add_argument("--since", default="2026-12-07T22:45:00+00:00",
                        help="Only plot runs from this UTC time on")
    parser.add_argument("--fast-cores", type=int,
                        help="Shade worker counts above this many fast cores "
                        "(those runs include slower cores)")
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
    plot_fit_time(sk, mllib, tree, args.out_dir / "fit_time_vs_workers.png", args.fast_cores)
    plot_per_tree(sk, tree, args.out_dir / "seconds_per_tree.png", args.fast_cores)
    metrics = load_worker_metrics(args.results_dir, sk, mllib, tree)
    if metrics is not None:
        plot_worker_cpu(metrics, args.out_dir / "worker_cpu.png", args.fast_cores)
        plot_worker_memory(metrics, args.out_dir / "worker_memory.png", args.fast_cores)
        plot_worker_rows(metrics, args.out_dir / "worker_rows.png", args.fast_cores)
        plot_branches(metrics, args.out_dir / "branches_per_worker.png", args.fast_cores)
    plot_quality(sk, mllib, tree, args.out_dir / "accuracy_f1.png")
    write_table(sk, mllib, tree, args.out_dir / "summary.md")
    print(f"wrote figures and summary.md to {args.out_dir}")


if __name__ == "__main__":
    main()
