"""Tree-parallel random forest on Spark.

Spark MLlib splits the training rows across workers and grows every tree one
level at a time, so each level needs a cluster-wide synchronization. This
script splits the *trees* across workers instead: every Spark task reads the
full training set from its own /data mount and fits its share of the trees
with scikit-learn, without talking to other workers. The driver collects the
fitted trees and averages their class probabilities.

Bootstrap samples and tree seeds are drawn the same way scikit-learn's
RandomForestClassifier draws them, so the forest matches
`RandomForestClassifier(n_estimators, max_depth, random_state)` fitted on one
machine. The trade-off: every worker must hold the whole training set.
"""

import argparse
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from pyspark.sql import SparkSession

MAX_INT = np.iinfo(np.int32).max


def tree_seeds(random_state, n_trees):
    """Per-tree seeds, drawn like scikit-learn's forest draws them."""
    rng = np.random.RandomState(random_state)
    return [int(rng.randint(MAX_INT)) for _ in range(n_trees)]


def load_features(path):
    """Read a parquet split as float32 features and labels.

    Columns are copied one at a time into a preallocated float32 array, which
    keeps peak memory near the size of the final array.
    """
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    feature_cols = [name for name in parquet.schema_arrow.names if name != "label"]
    features = np.empty((parquet.metadata.num_rows, len(feature_cols)), np.float32)
    for index, name in enumerate(feature_cols):
        features[:, index] = parquet.read(columns=[name]).column(0).to_numpy()
    labels = parquet.read(columns=["label"]).column(0).to_numpy()
    return features, labels


def make_train_partition(train_path, max_depth):
    def train_partition(seeds):
        from sklearn.tree import DecisionTreeClassifier

        seeds = list(seeds)
        if not seeds:
            return
        started_at = time.perf_counter()
        features, labels = load_features(train_path)
        load_seconds = time.perf_counter() - started_at

        started_at = time.perf_counter()
        n_rows = len(labels)
        trees = []
        for seed in seeds:
            # Same bootstrap as scikit-learn: draw row indices with the tree's
            # seed and pass the draw counts as sample weights.
            indices = np.random.RandomState(seed).randint(0, n_rows, n_rows)
            weights = np.bincount(indices, minlength=n_rows).astype(np.float64)
            tree = DecisionTreeClassifier(
                max_depth=max_depth,
                max_features="sqrt",
                random_state=seed,
            )
            trees.append(tree.fit(features, labels, sample_weight=weights))
        fit_seconds = time.perf_counter() - started_at

        yield {
            "host": socket.gethostname(),
            "load_seconds": load_seconds,
            "fit_seconds": fit_seconds,
            "trees": trees,
            "rows_held": n_rows,
            # Bootstrap draws: each tree samples n_rows rows with replacement.
            "rows_read": n_rows * len(trees),
            "branches": sum(count_branches(t) for t in trees),
        }

    return train_partition


def count_branches(tree):
    """Split (internal) nodes of a fitted scikit-learn tree."""
    return int((tree.tree_.children_left != -1).sum())


def predict(trees, features):
    """Average the trees' class probabilities, like RandomForestClassifier."""
    probabilities = sum(tree.predict_proba(features) for tree in trees) / len(trees)
    return trees[0].classes_[probabilities.argmax(axis=1)]


def wait_for_executors(spark, count, timeout_seconds=120):
    """Block until `count` executors have registered with the driver."""
    tracker = spark.sparkContext._jsc.sc().statusTracker()
    deadline = time.monotonic() + timeout_seconds
    while True:
        # getExecutorInfos includes the driver itself.
        registered = len(tracker.getExecutorInfos()) - 1
        if registered >= count:
            return registered
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"only {registered} of {count} executors registered "
                f"after {timeout_seconds}s"
            )
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(
        description="Train a tree-parallel random forest on Spark"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--master", default="local[*]")
    parser.add_argument("--driver-host")
    parser.add_argument("--trees", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--node-count",
        type=int,
        default=1,
        help="Node count (one Spark worker container per node)",
    )
    parser.add_argument(
        "--node-cores",
        type=int,
        default=1,
        help="Spark cores available on each worker; configure workers separately",
    )
    parser.add_argument("--node-memory", help="Per-node memory limit; configured in Docker")
    parser.add_argument("--executor-cores", type=int)
    parser.add_argument(
        "--executor-memory",
        help="Executor JVM heap. The JVM does little here, and the Python "
        "worker needs ~350 MB outside it, so keep it small (e.g. 512m)",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=Path("results/spark_tree_parallel_runs.csv"),
    )
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--metrics-file",
        type=Path,
        help="Write the fit window and per-worker workload here as JSON",
    )
    args = parser.parse_args()

    if args.trees < 1:
        parser.error("--trees must be positive")
    if args.max_depth < 1:
        parser.error("--max-depth must be positive")
    if args.node_count < 1:
        parser.error("--node-count must be positive")
    if args.node_cores < 1:
        parser.error("--node-cores must be positive")
    if args.executor_cores is not None and args.executor_cores < 1:
        parser.error("--executor-cores must be positive")

    builder = (
        SparkSession.builder.appName("CovertypeTreeParallelForest")
        .master(args.master)
        .config("spark.driver.maxResultSize", "1g")
    )
    if args.driver_host:
        builder = (
            builder.config("spark.driver.host", args.driver_host)
            .config("spark.driver.bindAddress", "0.0.0.0")
        )
    if args.executor_cores is not None:
        builder = builder.config("spark.executor.cores", args.executor_cores)
    if args.executor_memory is not None:
        builder = builder.config("spark.executor.memory", args.executor_memory)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        task_count = args.node_count * args.node_cores
        if not args.master.startswith("local"):
            # Otherwise the first executor to register takes several tasks.
            wait_for_executors(spark, args.node_count)

        train_path = str(args.data_dir.resolve() / "train_data.parquet")
        seeds = tree_seeds(args.random_state, args.trees)

        fit_start = time.time()
        started_at = time.perf_counter()
        parts = (
            spark.sparkContext.parallelize(seeds, numSlices=task_count)
            .mapPartitions(make_train_partition(train_path, args.max_depth))
            .collect()
        )
        training_seconds = time.perf_counter() - started_at
        fit_end = time.time()

        # Keep trees in seed order so the forest does not depend on scheduling.
        trees = [tree for part in parts for tree in part["trees"]]
        test_features, test_labels = load_features(args.data_dir / "test_data.parquet")
        predicted_labels = predict(trees, test_features)
        accuracy = accuracy_score(test_labels, predicted_labels)
        macro_f1 = f1_score(test_labels, predicted_labels, average="macro")

        load_seconds_max = max(part["load_seconds"] for part in parts)
        fit_seconds_max = max(part["fit_seconds"] for part in parts)
        hosts_used = len({part["host"] for part in parts})

        results_file = args.results_file
        results_file.parent.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": args.run_id,
                    "model": "spark_tree_parallel",
                    "spark_master": args.master,
                    "spark_version": spark.version,
                    "node_count": args.node_count,
                    "node_cores": args.node_cores,
                    "node_memory": args.node_memory,
                    "executor_cores": args.executor_cores,
                    "executor_memory": args.executor_memory,
                    "trees": args.trees,
                    "max_depth": args.max_depth,
                    "random_state": args.random_state,
                    "test_rows": len(test_labels),
                    "tasks": task_count,
                    "hosts_used": hosts_used,
                    "task_load_seconds_max": f"{load_seconds_max:.6f}",
                    "task_fit_seconds_max": f"{fit_seconds_max:.6f}",
                    "training_seconds": f"{training_seconds:.6f}",
                    "accuracy": f"{accuracy:.6f}",
                    "macro_f1": f"{macro_f1:.6f}",
                }
            ]
        )
        if results_file.exists() and results_file.stat().st_size > 0:
            results = pd.concat(
                [pd.read_csv(results_file), results],
                ignore_index=True,
            )
        results.to_csv(results_file, index=False)

        if args.metrics_file:
            workers = {}
            for part in parts:
                worker = workers.setdefault(
                    part["host"],
                    {"tasks": 0, "trees": 0, "rows_held": 0, "rows_read": 0, "branches": 0},
                )
                worker["tasks"] += 1
                worker["trees"] += len(part["trees"])
                # Each task loads its own full copy of the training set.
                worker["rows_held"] = max(worker["rows_held"], part["rows_held"])
                worker["rows_read"] += part["rows_read"]
                worker["branches"] += part["branches"]
            args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_file.write_text(
                json.dumps(
                    {
                        "run_id": args.run_id,
                        "model": "spark_tree_parallel",
                        "node_count": args.node_count,
                        "fit_start": fit_start,
                        "fit_end": fit_end,
                        "branches_total": sum(count_branches(t) for t in trees),
                        "workers": workers,
                    },
                    indent=2,
                )
            )

        print(f"trees: {args.trees}")
        print(f"max_depth: {args.max_depth}")
        print(f"node_count: {args.node_count}")
        print(f"tasks: {task_count}")
        print(f"hosts_used: {hosts_used}")
        print(f"task_load_seconds_max: {load_seconds_max:.3f}")
        print(f"task_fit_seconds_max: {fit_seconds_max:.3f}")
        print(f"training_seconds: {training_seconds:.3f}")
        print(f"accuracy: {accuracy:.4f}")
        print(f"macro_f1: {macro_f1:.4f}")
        print(f"results_file: {results_file}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
