import pandas as pd
import matplotlib.pyplot as plt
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


def save_basic_summary(df: pd.DataFrame, output_file: str):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEEK 2 EDA SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset shape: {df.shape}\n\n")
        f.write("Missing values by column:\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n\n")
        f.write("Top 20 label counts:\n")
        f.write(df["label"].value_counts().head(20).to_string())
        f.write("\n\n")
        f.write("Protocol type counts:\n")
        f.write(df["protocol_type"].value_counts().to_string())
        f.write("\n\n")
        f.write("Top 10 service counts:\n")
        f.write(df["service"].value_counts().head(10).to_string())
        f.write("\n\n")
        f.write("Flag counts:\n")
        f.write(df["flag"].value_counts().to_string())
        f.write("\n")


def plot_bar(series, title, xlabel, ylabel, output_file, top_n=None):
    plt.figure(figsize=(10, 6))

    if top_n is not None:
        data = series.value_counts().head(top_n)
    else:
        data = series.value_counts()

    data.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def plot_histogram(series, title, xlabel, output_file, bins=30):
    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def main():
    train_path = Path("data/raw/KDDTrain+.txt")
    test_path = Path("data/raw/KDDTest+.txt")

    train_df, test_df = load_nsl_kdd(train_path, test_path)

    print("=" * 60)
    print("TRAIN DATASET EDA")
    print("=" * 60)
    print("Shape:", train_df.shape)
    print("\nMissing values:")
    print(train_df.isnull().sum().sum())
    print("\nLabel distribution:")
    print(train_df["label"].value_counts().head(10))
    print("\nProtocol type distribution:")
    print(train_df["protocol_type"].value_counts())
    print("\nTop 10 services:")
    print(train_df["service"].value_counts().head(10))
    print("\nFlag distribution:")
    print(train_df["flag"].value_counts())

    save_basic_summary(train_df, "results/metrics/week2_eda_summary.txt")

    plot_bar(
        train_df["label"],
        "Training Label Distribution (Top 20)",
        "Label",
        "Count",
        "results/figures/week2_label_distribution.png",
        top_n=20
    )

    plot_bar(
        train_df["protocol_type"],
        "Protocol Type Distribution",
        "Protocol Type",
        "Count",
        "results/figures/week2_protocol_distribution.png"
    )

    plot_bar(
        train_df["service"],
        "Top 15 Service Categories",
        "Service",
        "Count",
        "results/figures/week2_service_distribution.png",
        top_n=15
    )

    plot_bar(
        train_df["flag"],
        "Flag Distribution",
        "Flag",
        "Count",
        "results/figures/week2_flag_distribution.png"
    )

    plot_histogram(
        train_df["src_bytes"],
        "Source Bytes Distribution",
        "src_bytes",
        "results/figures/week2_src_bytes_hist.png",
        bins=40
    )

    plot_histogram(
        train_df["dst_bytes"],
        "Destination Bytes Distribution",
        "dst_bytes",
        "results/figures/week2_dst_bytes_hist.png",
        bins=40
    )

    print("\nWeek 2 EDA files saved in results/figures and results/metrics.")


if __name__ == "__main__":
    main()