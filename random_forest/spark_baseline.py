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


def load_data(spark, data_dir):
    data_dir = Path(data_dir)
    train_data = spark.read.parquet(str(data_dir / "train_data.parquet"))
    test_data = spark.read.parquet(str(data_dir / "test_data.parquet"))
    feature_cols = [name for name in train_data.columns if name != "label"]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    train = assembler.transform(train_data).select(
        "features", col("label").cast("double").alias("label")
    ).cache()
    test = assembler.transform(test_data)
    return train, test, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Train a Spark random forest")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--master", default="local[*]")
    parser.add_argument("--trees", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--results-file",
        type=Path,
        default=Path("results/spark_random_forest_runs.csv"),
    )
    args = parser.parse_args()

    if args.trees < 1:
        parser.error("--trees must be positive")

    spark = (
        SparkSession.builder.appName("CovertypeRandomForest")
        .master(args.master)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        train, test, feature_cols = load_data(spark, args.data_dir)
        train_rows = train.count()
        started_at = time.perf_counter()
        forest = RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            numTrees=args.trees,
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
                    "trees": args.trees,
                    "random_state": args.random_state,
                    "train_rows": train_rows,
                    "test_rows": len(predictions),
                    "features": len(feature_cols),
                    "training_seconds": f"{training_seconds:.6f}",
                    "accuracy": f"{accuracy:.6f}",
                    "macro_f1": f"{macro_f1:.6f}",
                }
            ]
        )
        write_header = not results_file.exists() or results_file.stat().st_size == 0
        results.to_csv(results_file, mode="a", header=write_header, index=False)

        print(f"train_rows: {train_rows}")
        print(f"test_rows: {len(predictions)}")
        print(f"features: {len(feature_cols)}")
        print(f"trees: {args.trees}")
        print(f"training_seconds: {training_seconds:.3f}")
        print(f"accuracy: {accuracy:.4f}")
        print(f"macro_f1: {macro_f1:.4f}")
        print(f"results_file: {results_file}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
