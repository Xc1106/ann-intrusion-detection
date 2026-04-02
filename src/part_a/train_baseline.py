import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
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


def train_baseline_model(X_train, y_train):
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
        verbose=True
    )

    model.fit(X_train, y_train)
    return model


def save_classification_report(report_text: str):
    output_file = Path("results/metrics/week3_baseline_classification_report.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_text)


def save_metrics_summary(train_acc, val_acc, test_acc):
    output_file = Path("results/metrics/week3_baseline_metrics.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    metrics = {
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "test_accuracy": test_acc
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)


def plot_loss_curve(model):
    if not hasattr(model, "loss_curve_"):
        print("No loss curve found in model.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(model.loss_curve_, marker="o")
    plt.title("Week 3 Baseline ANN Loss Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.tight_layout()

    output_file = Path("results/figures/week3_baseline_loss_curve.png")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file)
    plt.close()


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
    print("WEEK 3 - BASELINE ANN TRAINING")
    print("=" * 60)
    print("Training set shape:", X_train.shape)
    print("Validation set shape:", X_val.shape)
    print("Test set shape:", X_test.shape)

    model = train_baseline_model(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print("\nTrain accuracy:", round(train_acc, 4))
    print("Validation accuracy:", round(val_acc, 4))
    print("Test accuracy:", round(test_acc, 4))

    report_text = classification_report(y_test, test_pred)
    print("\nClassification Report (Test):\n")
    print(report_text)

    save_classification_report(report_text)
    save_metrics_summary(train_acc, val_acc, test_acc)
    plot_loss_curve(model)

    print("\nSaved files:")
    print("- results/metrics/week3_baseline_classification_report.txt")
    print("- results/metrics/week3_baseline_metrics.json")
    print("- results/figures/week3_baseline_loss_curve.png")


if __name__ == "__main__":
    main()