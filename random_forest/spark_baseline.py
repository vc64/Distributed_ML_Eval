import argparse
import json
import re
import socket
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, spark_partition_id


def load_data(spark, data_dir, num_partitions):
    data_dir = Path(data_dir)
    train_data = spark.read.parquet(str(data_dir / "train_data.parquet"))
    test_data = spark.read.parquet(str(data_dir / "test_data.parquet"))
    feature_cols = [name for name in train_data.columns if name != "label"]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    train = assembler.transform(train_data).select(
        "features", col("label").cast("double").alias("label")
    ).repartition(num_partitions).cache()
    test = assembler.transform(test_data)
    return train, test, feature_cols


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


def rest(spark, path):
    """GET from the driver's monitoring REST API."""
    sc = spark.sparkContext
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    with urllib.request.urlopen(url) as response:
        return json.load(response)


def executor_hosts(spark, node_count):
    """Map executor id -> worker hostname (spark-worker-N).

    Executors register by IP, so resolve the worker service names and invert.
    """
    names = {}
    for index in range(1, node_count + 1):
        name = f"spark-worker-{index}"
        try:
            names[socket.gethostbyname(name)] = name
        except OSError:
            pass
    hosts = {}
    for executor in rest(spark, "allexecutors"):
        ip = executor["hostPort"].rsplit(":", 1)[0]
        hosts[executor["id"]] = names.get(ip, ip)
    return hosts


def rows_held_per_executor(spark, train):
    """Rows of the cached training data held by each executor.

    Partition sizes come from a JVM-only job; which executor holds each
    cached partition comes from the storage REST API.
    """
    sizes = {
        row["partition"]: row["count"]
        for row in train.groupBy(spark_partition_id().alias("partition")).count().collect()
    }
    held = {}
    for rdd in rest(spark, "storage/rdd"):
        if rdd["numCachedPartitions"] != len(sizes):
            continue
        for partition in rest(spark, f"storage/rdd/{rdd['id']}").get("partitions", []):
            index = int(re.search(r"_(\d+)$", partition["blockName"]).group(1))
            for executor in partition["executors"]:
                held[executor] = held.get(executor, 0) + sizes.get(index, 0)
        break
    return held


def fit_records_per_executor(spark, job_group):
    """Records each executor read (input + shuffle) across a job group's stages."""
    stage_ids = {
        stage_id
        for job in rest(spark, "jobs")
        if job.get("jobGroup") == job_group
        for stage_id in job["stageIds"]
    }
    records = {}
    for stage_id in stage_ids:
        try:
            attempts = rest(spark, f"stages/{stage_id}?details=true")
        except OSError:
            continue  # skipped stage: never ran, no metrics
        for attempt in attempts:
            for executor, summary in (attempt.get("executorSummary") or {}).items():
                records[executor] = (
                    records.get(executor, 0)
                    + summary.get("inputRecords", 0)
                    + summary.get("shuffleReadRecords", 0)
                )
    return records


def main():
    parser = argparse.ArgumentParser(description="Train a Spark random forest")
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
    parser.add_argument(
        "--node-memory",
        help="Per-node memory limit; configured in Docker",
    )
    parser.add_argument("--executor-cores", type=int)
    parser.add_argument("--executor-memory")
    parser.add_argument(
        "--results-file",
        type=Path,
        default=Path("results/spark_random_forest_runs.csv"),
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
    if not 1 <= args.max_depth <= 30:
        parser.error("--max-depth must be between 1 and 30")
    if args.node_count < 1:
        parser.error("--node-count must be positive")
    if args.node_cores < 1:
        parser.error("--node-cores must be positive")
    if args.executor_cores is not None and args.executor_cores < 1:
        parser.error("--executor-cores must be positive")

    builder = (
        SparkSession.builder.appName("CovertypeRandomForest")
        .master(args.master)
        # The training parquet is read as few partitions on one executor;
        # without this, every repartitioned (and then cached) partition is
        # placed next to that map output, so one worker does the whole fit.
        .config("spark.shuffle.reduceLocality.enabled", "false")
        # Keep every stage of the fit in the status store for --metrics-file.
        .config("spark.ui.retainedJobs", "100000")
        .config("spark.ui.retainedStages", "100000")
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
        if not args.master.startswith("local"):
            # Otherwise the first executor to register caches every training
            # partition, and locality keeps all fit tasks on that one worker.
            wait_for_executors(spark, args.node_count)
        preparation_started_at = time.perf_counter()
        train, test, feature_cols = load_data(
            spark,
            args.data_dir,
            args.node_count * args.node_cores,
        )
        train_rows = train.count()
        data_prep_seconds = time.perf_counter() - preparation_started_at
        if args.metrics_file:
            rows_held = rows_held_per_executor(spark, train)
        spark.sparkContext.setJobGroup("fit", "random forest fit")
        fit_start = time.time()
        started_at = time.perf_counter()
        forest = RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            numTrees=args.trees,
            maxDepth=args.max_depth,
            seed=args.random_state,
        ).fit(train)
        training_seconds = time.perf_counter() - started_at
        fit_end = time.time()
        spark.sparkContext.setJobGroup("evaluate", "test predictions")

        predictions = forest.transform(test).select("label", "prediction").collect()
        labels = [row.label for row in predictions]
        predicted_labels = [row.prediction for row in predictions]
        accuracy = accuracy_score(labels, predicted_labels)
        macro_f1 = f1_score(labels, predicted_labels, average="macro")

        results_file = args.results_file
        results_file.parent.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": args.run_id,
                    "model": "spark_random_forest",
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
                    "train_rows": train_rows,
                    "test_rows": len(predictions),
                    "features": len(feature_cols),
                    "train_partitions": args.node_count * args.node_cores,
                    "data_prep_seconds": f"{data_prep_seconds:.6f}",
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
            hosts = executor_hosts(spark, args.node_count)
            rows_read = fit_records_per_executor(spark, "fit")
            workers = {}
            for executor in set(rows_held) | set(rows_read):
                if executor == "driver":
                    continue
                worker = workers.setdefault(
                    hosts.get(executor, executor), {"rows_held": 0, "rows_read": 0}
                )
                worker["rows_held"] += rows_held.get(executor, 0)
                worker["rows_read"] += rows_read.get(executor, 0)
            # Workers only aggregate split statistics; the driver picks every
            # split, so branches exist only for the forest as a whole.
            branches_total = sum((tree.numNodes - 1) // 2 for tree in forest.trees)
            args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_file.write_text(
                json.dumps(
                    {
                        "run_id": args.run_id,
                        "model": "spark_random_forest",
                        "node_count": args.node_count,
                        "fit_start": fit_start,
                        "fit_end": fit_end,
                        "branches_total": branches_total,
                        "workers": workers,
                    },
                    indent=2,
                )
            )

        print(f"train_rows: {train_rows}")
        print(f"test_rows: {len(predictions)}")
        print(f"features: {len(feature_cols)}")
        print(f"trees: {args.trees}")
        print(f"max_depth: {args.max_depth}")
        print(f"node_count: {args.node_count}")
        print(f"node_cores: {args.node_cores}")
        print(f"node_memory: {args.node_memory}")
        print(f"executor_cores: {args.executor_cores}")
        print(f"executor_memory: {args.executor_memory}")
        print(f"train_partitions: {args.node_count * args.node_cores}")
        print(f"data_prep_seconds: {data_prep_seconds:.3f}")
        print(f"training_seconds: {training_seconds:.3f}")
        print(f"accuracy: {accuracy:.4f}")
        print(f"macro_f1: {macro_f1:.4f}")
        print(f"results_file: {results_file}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
