from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def _setup_style() -> None:
    sns.set_theme(style="whitegrid")


def plot_length_vs_rt(df, out_path: Path) -> None:
    _setup_style()
    plt.figure(figsize=(6, 4))
    sns.regplot(data=df, x="length", y="mean_rt", scatter_kws={"alpha": 0.6})
    plt.title("Word Length vs Mean RT")
    plt.xlabel("Word Length")
    plt.ylabel("Mean RT")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_freq_vs_rt(df, out_path: Path) -> None:
    _setup_style()
    plt.figure(figsize=(6, 4))
    sns.regplot(data=df, x="log_frequency", y="mean_rt", scatter_kws={"alpha": 0.6})
    plt.title("Log Frequency vs Mean RT")
    plt.xlabel("Log Frequency")
    plt.ylabel("Mean RT")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_r2_comparison(r2_df, out_path: Path) -> None:
    _setup_style()
    plt.figure(figsize=(7, 4))
    sns.barplot(data=r2_df, x="model", y="r2", palette="deep")
    plt.title("R2 Comparison Across Models")
    plt.xlabel("Model")
    plt.ylabel("R2")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
