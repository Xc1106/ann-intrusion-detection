import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler


def load_nsl_kdd(train_path: str, test_path: str):
    columns = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
        'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
        'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
        'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
        'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
        'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
        'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
        'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
        'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
        'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
        'dst_host_srv_rerror_rate', 'label', 'difficulty'
    ]

    train_df = pd.read_csv(train_path, names=columns)
    test_df = pd.read_csv(test_path, names=columns)

    return train_df, test_df


def convert_label_to_binary(df: pd.DataFrame):
    df = df.copy()

    df["label"] = df["label"].astype(str).str.strip()

    # normal = 0, attack = 1
    df["label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    return df


def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_df = train_df.copy()
    test_df = test_df.copy()

    if "difficulty" in train_df.columns:
        train_df = train_df.drop(columns=["difficulty"])
    if "difficulty" in test_df.columns:
        test_df = test_df.drop(columns=["difficulty"])

    train_df = convert_label_to_binary(train_df)
    test_df = convert_label_to_binary(test_df)

    categorical_cols = ["protocol_type", "service", "flag"]

    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    for col in categorical_cols:
        combined[col] = combined[col].astype(str).str.strip()

    combined = pd.get_dummies(combined, columns=categorical_cols, dtype=int)

    train_processed = combined.iloc[:len(train_df)].copy()
    test_processed = combined.iloc[len(train_df):].copy()

    X_train = train_processed.drop("label", axis=1)
    y_train = train_processed["label"]

    X_test = test_processed.drop("label", axis=1)
    y_test = test_processed["label"]

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.apply(pd.to_numeric, errors="coerce")

    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns
    )

    train_final = X_train_scaled.copy()
    train_final["label"] = y_train.values

    test_final = X_test_scaled.copy()
    test_final["label"] = y_test.values

    return train_final, test_final


def save_processed_data(train_final: pd.DataFrame, test_final: pd.DataFrame):
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_final.to_csv(output_dir / "train_processed.csv", index=False)
    test_final.to_csv(output_dir / "test_processed.csv", index=False)


def save_preprocessing_summary(train_final: pd.DataFrame, test_final: pd.DataFrame):
    output_file = Path("results/metrics/week2_preprocessing_summary.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("WEEK 2 PREPROCESSING SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Processed train shape: {train_final.shape}\n")
        f.write(f"Processed test shape: {test_final.shape}\n\n")
        f.write("Train label distribution:\n")
        f.write(train_final["label"].value_counts().to_string())
        f.write("\n\n")
        f.write("Test label distribution:\n")
        f.write(test_final["label"].value_counts().to_string())
        f.write("\n")


def main():
    train_path = Path("data/raw/KDDTrain+.txt")
    test_path = Path("data/raw/KDDTest+.txt")

    train_df, test_df = load_nsl_kdd(train_path, test_path)
    train_final, test_final = preprocess_data(train_df, test_df)

    save_processed_data(train_final, test_final)
    save_preprocessing_summary(train_final, test_final)

    print("Processed training shape:", train_final.shape)
    print("Processed testing shape:", test_final.shape)
    print("Saved processed files to data/processed/")
    print("Saved summary to results/metrics/week2_preprocessing_summary.txt")


if __name__ == "__main__":
    main()