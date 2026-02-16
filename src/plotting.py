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


def plot_surprisal_vs_rt(df, out_path: Path) -> None:
    _setup_style()
    plt.figure(figsize=(6, 4))
    sns.regplot(data=df, x="surprisal", y="mean_rt", scatter_kws={"alpha": 0.6})
    plt.title("Surprisal vs Mean RT")
    plt.xlabel("Surprisal")
    plt.ylabel("Mean RT")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_content_function_rt(df, out_path: Path) -> None:
    _setup_style()
    plot_df = df.copy()
    plot_df["word_type"] = plot_df["is_content"].map({True: "content", False: "function"})
    plt.figure(figsize=(6, 4))
    sns.histplot(
        data=plot_df,
        x="mean_rt",
        hue="word_type",
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.5,
    )
    plt.title("Content vs Function Mean RT Distribution")
    plt.xlabel("Mean RT")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_fobs_affixes(summary_df, out_path: Path) -> None:
    _setup_style()
    plt.figure(figsize=(5, 4))
    sns.barplot(data=summary_df, x="affix_type", y="mean_rt", palette="deep")
    plt.title("Pseudo-Affix vs Real-Affix Mean RT")
    plt.xlabel("Affix Type")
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
