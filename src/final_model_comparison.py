import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    metrics_dir = Path("results/metrics")
    figures_dir = Path("results/figures")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = metrics_dir / "week3_baseline_metrics.json"
    improved_path = metrics_dir / "checkpoint5_improved_metrics.json"
    tuned_path = metrics_dir / "checkpoint6_best_config.json"

    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing file: {baseline_path}")
    if not improved_path.exists():
        raise FileNotFoundError(f"Missing file: {improved_path}")
    if not tuned_path.exists():
        raise FileNotFoundError(f"Missing file: {tuned_path}")

    baseline = load_json(baseline_path)
    improved = load_json(improved_path)
    tuned = load_json(tuned_path)

    comparison_data = [
        {
            "model": "Baseline ANN",
            "train_accuracy": baseline.get("train_accuracy"),
            "validation_accuracy": baseline.get("validation_accuracy"),
            "test_accuracy": baseline.get("test_accuracy"),
            "precision": baseline.get("precision", None),
            "recall": baseline.get("recall", None),
            "f1_score": baseline.get("f1_score", None)
        },
        {
            "model": "Improved ANN",
            "train_accuracy": improved.get("train_accuracy"),
            "validation_accuracy": improved.get("validation_accuracy"),
            "test_accuracy": improved.get("test_accuracy"),
            "precision": improved.get("precision"),
            "recall": improved.get("recall"),
            "f1_score": improved.get("f1_score")
        },
        {
            "model": "Tuned ANN",
            "train_accuracy": tuned.get("train_accuracy"),
            "validation_accuracy": tuned.get("validation_accuracy"),
            "test_accuracy": tuned.get("test_accuracy"),
            "precision": tuned.get("precision"),
            "recall": tuned.get("recall"),
            "f1_score": tuned.get("f1_score")
        }
    ]

    df = pd.DataFrame(comparison_data)
    df.to_csv(metrics_dir / "checkpoint7_final_model_comparison.csv", index=False)

    best_row = df.sort_values("test_accuracy", ascending=False).iloc[0]

    with open(metrics_dir / "checkpoint7_final_summary.txt", "w", encoding="utf-8") as f:
        f.write("CHECKPOINT 7 - FINAL MODEL COMPARISON\n")
        f.write("=" * 70 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\nBest model based on test accuracy:\n")
        for key, value in best_row.to_dict().items():
            f.write(f"{key}: {value}\n")

    # Accuracy comparison
    plt.figure(figsize=(9, 5))
    x = range(len(df))
    plt.bar([i - 0.2 for i in x], df["train_accuracy"], width=0.2, label="Train Acc")
    plt.bar(x, df["validation_accuracy"], width=0.2, label="Validation Acc")
    plt.bar([i + 0.2 for i in x], df["test_accuracy"], width=0.2, label="Test Acc")
    plt.xticks(list(x), df["model"], rotation=15)
    plt.ylabel("Score")
    plt.title("Checkpoint 7 - Final Accuracy Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "checkpoint7_final_accuracy_comparison.png")
    plt.close()

    # Precision/Recall/F1 comparison
    metric_df = df.dropna(subset=["precision", "recall", "f1_score"]).copy()

    plt.figure(figsize=(9, 5))
    x = range(len(metric_df))
    plt.bar([i - 0.25 for i in x], metric_df["precision"], width=0.25, label="Precision")
    plt.bar(x, metric_df["recall"], width=0.25, label="Recall")
    plt.bar([i + 0.25 for i in x], metric_df["f1_score"], width=0.25, label="F1-score")
    plt.xticks(list(x), metric_df["model"], rotation=15)
    plt.ylabel("Score")
    plt.title("Checkpoint 7 - Final Metric Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "checkpoint7_final_metric_comparison.png")
    plt.close()

    print("Saved files:")
    print("- results/metrics/checkpoint7_final_model_comparison.csv")
    print("- results/metrics/checkpoint7_final_summary.txt")
    print("- results/figures/checkpoint7_final_accuracy_comparison.png")
    print("- results/figures/checkpoint7_final_metric_comparison.png")


if __name__ == "__main__":
    main()