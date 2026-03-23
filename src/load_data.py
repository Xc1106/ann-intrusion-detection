import pandas as pd
from pathlib import Path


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
        'dst_host_srv_rerror_rate', 'label'
    ]

    train_df = pd.read_csv(train_path, names=columns)
    test_df = pd.read_csv(test_path, names=columns)

    return train_df, test_df


def basic_inspection(df: pd.DataFrame, name: str):
    print("=" * 60)
    print(f"{name} DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}\n")

    print("First 5 rows:")
    print(df.head(), "\n")

    print("Column types:")
    print(df.dtypes, "\n")

    print("Missing values:")
    print(df.isnull().sum(), "\n")

    print("Label distribution:")
    print(df["label"].value_counts(), "\n")


def save_dataset_summary(train_df: pd.DataFrame, test_df: pd.DataFrame, output_path: str):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("NSL-KDD DATASET SUMMARY\n")
        f.write("=" * 40 + "\n\n")

        f.write(f"Train shape: {train_df.shape}\n")
        f.write(f"Test shape: {test_df.shape}\n\n")

        f.write("Train label distribution:\n")
        f.write(train_df["label"].value_counts().to_string())
        f.write("\n\n")

        f.write("Test label distribution:\n")
        f.write(test_df["label"].value_counts().to_string())
        f.write("\n")


def main():
    train_path = Path("data/raw/KDDTrain+.txt")
    test_path = Path("data/raw/KDDTest+.txt")

    if not train_path.exists():
        print(f"Error: {train_path} not found.")
        return

    if not test_path.exists():
        print(f"Error: {test_path} not found.")
        return

    train_df, test_df = load_nsl_kdd(train_path, test_path)

    basic_inspection(train_df, "TRAIN")
    basic_inspection(test_df, "TEST")

    save_dataset_summary(
        train_df,
        test_df,
        "results/metrics/week1_dataset_summary.txt"
    )

    print("Dataset summary saved to results/metrics/week1_dataset_summary.txt")


if __name__ == "__main__":
    main()