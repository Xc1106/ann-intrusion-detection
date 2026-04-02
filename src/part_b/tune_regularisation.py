import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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


def evaluate_config(name, config, X_train, y_train, X_val, y_val, X_test, y_test):
    model = MLPClassifier(
        hidden_layer_sizes=config["hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        alpha=config["alpha"],
        learning_rate_init=config["learning_rate_init"],
        max_iter=config["max_iter"],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    result = {
        "config_name": name,
        "hidden_layer_sizes": str(config["hidden_layer_sizes"]),
        "alpha": config["alpha"],
        "learning_rate_init": config["learning_rate_init"],
        "max_iter": config["max_iter"],
        "iterations_used": model.n_iter_,
        "train_accuracy": accuracy_score(y_train, train_pred),
        "validation_accuracy": accuracy_score(y_val, val_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred),
        "recall": recall_score(y_test, test_pred),
        "f1_score": f1_score(y_test, test_pred)
    }

    return result


def save_results_table(results_df: pd.DataFrame):
    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(metrics_dir / "checkpoint6_tuning_results.csv", index=False)

    best_row = results_df.sort_values("f1_score", ascending=False).iloc[0].to_dict()
    with open(metrics_dir / "checkpoint6_best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=4)

    with open(metrics_dir / "checkpoint6_tuning_summary.txt", "w", encoding="utf-8") as f:
        f.write("CHECKPOINT 6 - REGULARISATION AND TUNING SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\nBest configuration based on F1-score:\n")
        for key, value in best_row.items():
            f.write(f"{key}: {value}\n")


def plot_results(results_df: pd.DataFrame):
    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Validation vs Test Accuracy
    plt.figure(figsize=(10, 6))
    x = range(len(results_df))
    labels = results_df["config_name"].tolist()

    plt.plot(x, results_df["validation_accuracy"], marker="o", label="Validation Accuracy")
    plt.plot(x, results_df["test_accuracy"], marker="s", label="Test Accuracy")
    plt.xticks(list(x), labels, rotation=20)
    plt.ylabel("Score")
    plt.title("Checkpoint 6 - Validation and Test Accuracy by Configuration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "checkpoint6_accuracy_comparison.png")
    plt.close()

    # Plot 2: Precision / Recall / F1
    plt.figure(figsize=(10, 6))
    width = 0.25
    x = list(range(len(results_df)))

    plt.bar([i - width for i in x], results_df["precision"], width=width, label="Precision")
    plt.bar(x, results_df["recall"], width=width, label="Recall")
    plt.bar([i + width for i in x], results_df["f1_score"], width=width, label="F1-score")

    plt.xticks(x, results_df["config_name"], rotation=20)
    plt.ylabel("Score")
    plt.title("Checkpoint 6 - Precision, Recall and F1 Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "checkpoint6_metric_comparison.png")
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

    configs = {
        "baseline_like": {
            "hidden_layer_sizes": (64,),
            "alpha": 1e-4,
            "learning_rate_init": 1e-3,
            "max_iter": 180
        },
        "stronger_l2": {
            "hidden_layer_sizes": (64,),
            "alpha": 1e-3,
            "learning_rate_init": 1e-3,
            "max_iter": 180
        },
        "smaller_regularised": {
            "hidden_layer_sizes": (32,),
            "alpha": 1e-3,
            "learning_rate_init": 1e-3,
            "max_iter": 180
        },
        "deeper_regularised": {
            "hidden_layer_sizes": (128, 64),
            "alpha": 1e-3,
            "learning_rate_init": 5e-4,
            "max_iter": 220
        },
        "strongest_l2": {
            "hidden_layer_sizes": (128, 64),
            "alpha": 5e-3,
            "learning_rate_init": 5e-4,
            "max_iter": 220
        }
    }

    print("=" * 70)
    print("CHECKPOINT 6 - REGULARISATION AND TUNING")
    print("=" * 70)

    all_results = []

    for name, config in configs.items():
        print(f"\nTraining config: {name}")
        result = evaluate_config(name, config, X_train, y_train, X_val, y_val, X_test, y_test)
        all_results.append(result)

        print(
            f"Val Acc: {result['validation_accuracy']:.4f} | "
            f"Test Acc: {result['test_accuracy']:.4f} | "
            f"F1: {result['f1_score']:.4f}"
        )

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values("f1_score", ascending=False).reset_index(drop=True)

    print("\nFinal ranking by F1-score:")
    print(results_df[["config_name", "validation_accuracy", "test_accuracy", "precision", "recall", "f1_score"]])

    save_results_table(results_df)
    plot_results(results_df)

    print("\nSaved files:")
    print("- results/metrics/checkpoint6_tuning_results.csv")
    print("- results/metrics/checkpoint6_best_config.json")
    print("- results/metrics/checkpoint6_tuning_summary.txt")
    print("- results/figures/checkpoint6_accuracy_comparison.png")
    print("- results/figures/checkpoint6_metric_comparison.png")


if __name__ == "__main__":
    main()