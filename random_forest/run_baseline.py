import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

if __package__:
    from .sk_model import train_forest
else:
    from sk_model import train_forest


def load_data(data_dir):
    data_dir = Path(data_dir)
    train_data = pd.read_parquet(data_dir / "train_data.parquet")
    test_data = pd.read_parquet(data_dir / "test_data.parquet")
    return (
        train_data.drop(columns="label").to_numpy(),
        test_data.drop(columns="label").to_numpy(),
        train_data["label"].to_numpy(),
        test_data["label"].to_numpy(),
    )


def main():
    parser = argparse.ArgumentParser(description="Train a Covertype random-forest baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--trees", type=int, default=50)
    parser.add_argument(
        "--max-depth",
        type=int,
        default=20,
        help="Match Spark's maxDepth; Spark caps it at 30",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--results-file",
        type=Path,
        default=Path("results/random_forest_runs.csv"),
    )
    args = parser.parse_args()

    if args.trees < 1:
        parser.error("--trees must be positive")
    if args.max_depth < 1:
        parser.error("--max-depth must be positive")

    features_train, features_test, labels_train, labels_test = load_data(args.data_dir)

    started_at = time.perf_counter()
    forest = train_forest(
        features_train,
        labels_train,
        n_estimators=args.trees,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )
    training_seconds = time.perf_counter() - started_at

    predictions = forest.predict(features_test)
    accuracy = accuracy_score(labels_test, predictions)
    macro_f1 = f1_score(labels_test, predictions, average="macro")

    results_file = args.results_file
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(
        [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": "sklearn_random_forest",
                "trees": args.trees,
                "max_depth": args.max_depth,
                "random_state": args.random_state,
                "train_rows": len(labels_train),
                "test_rows": len(labels_test),
                "features": features_train.shape[1],
                "training_seconds": f"{training_seconds:.6f}",
                "accuracy": f"{accuracy:.6f}",
                "macro_f1": f"{macro_f1:.6f}",
            }
        ]
    )
    write_header = not results_file.exists() or results_file.stat().st_size == 0
    results.to_csv(results_file, mode="a", header=write_header, index=False)

    print(f"train_rows: {len(labels_train)}")
    print(f"test_rows: {len(labels_test)}")
    print(f"features: {features_train.shape[1]}")
    print(f"trees: {args.trees}")
    print(f"max_depth: {args.max_depth}")
    print(f"training_seconds: {training_seconds:.3f}")
    print(f"accuracy: {accuracy:.4f}")
    print(f"macro_f1: {macro_f1:.4f}")
    print(f"results_file: {results_file}")


if __name__ == "__main__":
    main()
