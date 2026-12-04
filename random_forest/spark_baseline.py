import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col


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

    builder = SparkSession.builder.appName("CovertypeRandomForest").master(args.master)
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
        preparation_started_at = time.perf_counter()
        train, test, feature_cols = load_data(
            spark,
            args.data_dir,
            args.node_count * args.node_cores,
        )
        train_rows = train.count()
        data_prep_seconds = time.perf_counter() - preparation_started_at
        started_at = time.perf_counter()
        forest = RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            numTrees=args.trees,
            maxDepth=args.max_depth,
            seed=args.random_state,
        ).fit(train)
        training_seconds = time.perf_counter() - started_at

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
