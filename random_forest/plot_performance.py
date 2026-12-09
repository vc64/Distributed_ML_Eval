import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODEL_CONFIG = {
    "spark_random_forest": {
        "name": "Spark MLlib",
        "color": "#1f77b4",
        "acc_marker": "o",
        "f1_marker": "^",
    },
    "spark_tree_parallel": {
        "name": "Spark Tree-Parallel",
        "color": "#d95f02",
        "acc_marker": "s",
        "f1_marker": "D",
    },
}


def load_clean_runs(csv_path: Path, model_key: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Filter to valid benchmark sweeps (run_id populated, 50 trees, max_depth 20)
    mask = df["run_id"].notna() & (df["trees"] == 50) & (df["max_depth"] == 20)
    df = df.loc[mask].copy()
    df["workers"] = df["node_count"].astype(int)

    agg = (
        df.groupby("workers", as_index=False)
        .agg(
            trials=("accuracy", "count"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            f1_mean=("macro_f1", "mean"),
            f1_std=("macro_f1", "std"),
        )
        .fillna(0.0)
        .sort_values("workers")
    )
    agg["model"] = model_key
    return agg


def plot_rf_accuracy_f1(df: pd.DataFrame, out_path: Path):
    workers = sorted(df["workers"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)

    for model_key, cfg in MODEL_CONFIG.items():
        sub = df[df["model"] == model_key].sort_values("workers")
        if sub.empty:
            continue

        # Accuracy: solid line + filled marker
        ax.plot(
            sub["workers"],
            sub["acc_mean"],
            label=f"{cfg['name']} — Accuracy",
            color=cfg["color"],
            marker=cfg["acc_marker"],
            markersize=6.2,
            linestyle="-",
            linewidth=2.2,
        )

        # Macro-F1: dashed line + hollow marker with colored outline
        ax.plot(
            sub["workers"],
            sub["f1_mean"],
            label=f"{cfg['name']} — Macro-F1",
            color=cfg["color"],
            marker=cfg["f1_marker"],
            markersize=6.2,
            markerfacecolor="white",
            markeredgewidth=1.8,
            linestyle=(0, (3, 2)),
            linewidth=2.0,
        )

    ax.set_xlabel("Workers (K)")
    ax.set_ylabel("Score")
    ax.set_title("Random Forest Test Accuracy & Macro-F1 vs. Workers", fontweight="bold")
    ax.set_xticks(workers)
    ax.set_ylim(0.70, 0.92)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=3.5,
        columnspacing=1.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Spark Random Forest Accuracy & Macro-F1 vs. Workers.")
    parser.add_argument("--mllib-csv", type=Path, default=Path("results/spark_random_forest_runs.csv"))
    parser.add_argument("--tree-parallel-csv", type=Path, default=Path("results/spark_tree_parallel_runs.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/plots/rf_accuracy_f1.png"))
    args = parser.parse_args()

    mllib_agg = load_clean_runs(args.mllib_csv, "spark_random_forest")
    tp_agg = load_clean_runs(args.tree_parallel_csv, "spark_tree_parallel")
    combined = pd.concat([mllib_agg, tp_agg], ignore_index=True)

    print(combined.to_string(index=False))
    plot_rf_accuracy_f1(combined, args.out)
    print(f"\nSaved plot to {args.out.resolve()}")


if __name__ == "__main__":
    main()