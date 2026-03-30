import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def load_processed_data():
    train_path = Path("data/processed/train_processed.csv")
    test_path = Path("data/processed/test_processed.csv")

    if not train_path.exists():
        raise FileNotFoundError(f"Missing file: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing file: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    return train_df, test_df


def split_features_labels(df: pd.DataFrame):
    X = df.drop("label", axis=1)
    y = df["label"]
    return X, y


def build_baseline_model():
    return MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False
    )


def build_improved_model():
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=5e-4,
        max_iter=250,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False
    )


def evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test):
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    metrics = {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "validation_accuracy": accuracy_score(y_val, val_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred),
        "recall": recall_score(y_test, test_pred),
        "f1_score": f1_score(y_test, test_pred),
        "iterations": model.n_iter_
    }

    report = classification_report(y_test, test_pred)

    return metrics, report


def save_json(data, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def save_text(text, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def plot_comparison(baseline_metrics, improved_metrics):
    metric_names = ["test_accuracy", "precision", "recall", "f1_score"]
    baseline_values = [baseline_metrics[m] for m in metric_names]
    improved_values = [improved_metrics[m] for m in metric_names]

    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = range(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], baseline_values, width=width, label="Baseline")
    plt.bar([i + width / 2 for i in x], improved_values, width=width, label="Improved")

    plt.xticks(list(x), labels)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Checkpoint 5 - Baseline vs Improved ANN")
    plt.legend()
    plt.tight_layout()

    output_file = Path("results/figures/checkpoint5_model_comparison.png")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file)
    plt.close()


def save_summary_txt(baseline_metrics, improved_metrics):
    output_file = Path("results/metrics/checkpoint5_model_comparison_summary.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("CHECKPOINT 5 - MODEL COMPARISON SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        f.write("Baseline model metrics:\n")
        for key, value in baseline_metrics.items():
            f.write(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")

        f.write("\nImproved model metrics:\n")
        for key, value in improved_metrics.items():
            f.write(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")

        f.write("\nDifferences (Improved - Baseline):\n")
        for key in ["test_accuracy", "precision", "recall", "f1_score"]:
            diff = improved_metrics[key] - baseline_metrics[key]
            f.write(f"{key}: {diff:.4f}\n")


def main():
    train_df, test_df = load_processed_data()

    X_full_train, y_full_train = split_features_labels(train_df)
    X_test, y_test = split_features_labels(test_df)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train,
        y_full_train,
        test_size=0.1,
        random_state=42,
        stratify=y_full_train
    )

    print("=" * 60)
    print("CHECKPOINT 5 - FIRST MODEL IMPROVEMENT")
    print("=" * 60)

    baseline_model = build_baseline_model()
    improved_model = build_improved_model()

    print("Training baseline model...")
    baseline_metrics, baseline_report = evaluate_model(
        baseline_model, X_train, y_train, X_val, y_val, X_test, y_test
    )

    print("Training improved model...")
    improved_metrics, improved_report = evaluate_model(
        improved_model, X_train, y_train, X_val, y_val, X_test, y_test
    )

    print("\nBaseline metrics:")
    for k, v in baseline_metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    print("\nImproved metrics:")
    for k, v in improved_metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    save_json(baseline_metrics, "results/metrics/checkpoint5_baseline_metrics.json")
    save_json(improved_metrics, "results/metrics/checkpoint5_improved_metrics.json")

    save_text(
        baseline_report,
        "results/metrics/checkpoint5_baseline_classification_report.txt"
    )
    save_text(
        improved_report,
        "results/metrics/checkpoint5_improved_classification_report.txt"
    )

    save_summary_txt(baseline_metrics, improved_metrics)
    plot_comparison(baseline_metrics, improved_metrics)

    print("\nSaved files:")
    print("- results/metrics/checkpoint5_baseline_metrics.json")
    print("- results/metrics/checkpoint5_improved_metrics.json")
    print("- results/metrics/checkpoint5_baseline_classification_report.txt")
    print("- results/metrics/checkpoint5_improved_classification_report.txt")
    print("- results/metrics/checkpoint5_model_comparison_summary.txt")
    print("- results/figures/checkpoint5_model_comparison.png")


if __name__ == "__main__":
    main()