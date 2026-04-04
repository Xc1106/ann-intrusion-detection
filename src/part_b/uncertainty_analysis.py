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


def load_best_config():
    config_path = Path("results/metrics/checkpoint6_best_config.json")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing file: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    hidden_layer_sizes = config.get("hidden_layer_sizes", "(64,)")
    if isinstance(hidden_layer_sizes, str):
        hidden_layer_sizes = eval(hidden_layer_sizes)

    return {
        "hidden_layer_sizes": hidden_layer_sizes,
        "alpha": float(config.get("alpha", 1e-4)),
        "learning_rate_init": float(config.get("learning_rate_init", 1e-3)),
        "max_iter": int(config.get("max_iter", 200))
    }


def build_model(config):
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
    return model


def save_uncertainty_summary(summary_text: str):
    output_file = Path("results/metrics/checkpoint8_uncertainty_summary.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(summary_text)


def save_most_uncertain_samples(df: pd.DataFrame):
    output_file = Path("results/metrics/checkpoint8_most_uncertain_samples.csv")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)


def plot_confidence_histogram(confidence_scores):
    output_file = Path("results/figures/checkpoint8_confidence_histogram.png")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(confidence_scores, bins=30)
    plt.title("Checkpoint 8 - Prediction Confidence Distribution")
    plt.xlabel("Prediction confidence")
    plt.ylabel("Frequency")
    plt.tight_layout()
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

    config = load_best_config()
    model = build_model(config)
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    test_prob = model.predict_proba(X_test)[:, 1]

    test_acc = accuracy_score(y_test, test_pred)
    precision = precision_score(y_test, test_pred)
    recall = recall_score(y_test, test_pred)
    f1 = f1_score(y_test, test_pred)

    confidence = abs(test_prob - 0.5) * 2

    low_conf_threshold = 0.20
    low_conf_mask = confidence < low_conf_threshold

    low_conf_count = int(low_conf_mask.sum())
    low_conf_ratio = low_conf_count / len(confidence)

    uncertainty_df = pd.DataFrame({
        "true_label": y_test.reset_index(drop=True),
        "predicted_label": pd.Series(test_pred),
        "predicted_probability_attack": pd.Series(test_prob),
        "confidence": pd.Series(confidence)
    })

    uncertainty_df["correct"] = (uncertainty_df["true_label"] == uncertainty_df["predicted_label"]).astype(int)

    most_uncertain = uncertainty_df.sort_values("confidence", ascending=True).head(20)
    save_most_uncertain_samples(most_uncertain)

    plot_confidence_histogram(confidence)

    summary_text = (
        "CHECKPOINT 8 - UNCERTAINTY / AMBIGUITY ANALYSIS\n"
        + "=" * 70 + "\n\n"
        + f"Test accuracy: {test_acc:.4f}\n"
        + f"Precision: {precision:.4f}\n"
        + f"Recall: {recall:.4f}\n"
        + f"F1-score: {f1:.4f}\n\n"
        + f"Low-confidence threshold: {low_conf_threshold:.2f}\n"
        + f"Number of low-confidence predictions: {low_conf_count}\n"
        + f"Ratio of low-confidence predictions: {low_conf_ratio:.4f}\n\n"
        + "Interpretation:\n"
        + "Predictions with confidence values close to 0 indicate outputs near the decision boundary.\n"
        + "These samples can be treated as ambiguous or potentially misclassified cases.\n"
    )

    save_uncertainty_summary(summary_text)

    print(summary_text)
    print("Saved files:")
    print("- results/metrics/checkpoint8_uncertainty_summary.txt")
    print("- results/metrics/checkpoint8_most_uncertain_samples.csv")
    print("- results/figures/checkpoint8_confidence_histogram.png")


if __name__ == "__main__":
    main()