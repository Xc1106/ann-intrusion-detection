import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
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
    model = MLPClassifier(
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
    return model


def save_classification_report(report_text: str):
    output_file = Path("results/metrics/week4_evaluation_classification_report.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_text)


def save_evaluation_summary(summary: dict):
    output_file = Path("results/metrics/week4_evaluation_summary.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["normal", "attack"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Week 4 Baseline ANN Confusion Matrix")
    plt.tight_layout()

    output_file = Path("results/figures/week4_confusion_matrix.png")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file)
    plt.close()


def save_prediction_distribution(y_pred):
    output_file = Path("results/metrics/week4_prediction_distribution.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    counts = pd.Series(y_pred).value_counts().sort_index()

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("WEEK 4 PREDICTION DISTRIBUTION\n")
        f.write("=" * 40 + "\n\n")
        f.write(counts.to_string())
        f.write("\n")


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
    print("WEEK 4 - BASELINE ANN EVALUATION")
    print("=" * 60)

    model = build_baseline_model()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    test_acc = accuracy_score(y_test, test_pred)

    precision = precision_score(y_test, test_pred)
    recall = recall_score(y_test, test_pred)
    f1 = f1_score(y_test, test_pred)

    report_text = classification_report(y_test, test_pred)

    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification report:\n")
    print(report_text)

    summary = {
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "test_accuracy": test_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    save_classification_report(report_text)
    save_evaluation_summary(summary)
    save_prediction_distribution(test_pred)
    plot_confusion_matrix(y_test, test_pred)

    print("\nSaved files:")
    print("- results/metrics/week4_evaluation_classification_report.txt")
    print("- results/metrics/week4_evaluation_summary.json")
    print("- results/metrics/week4_prediction_distribution.txt")
    print("- results/figures/week4_confusion_matrix.png")


if __name__ == "__main__":
    main()