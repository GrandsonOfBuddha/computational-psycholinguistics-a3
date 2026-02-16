import pandas as pd
from scipy.stats import pearsonr

from .plotting import plot_freq_vs_rt, plot_length_vs_rt
from .utils import PLOTS_DIR, TABLES_DIR, save_df


def run(df: pd.DataFrame) -> None:
    plot_length_vs_rt(df, PLOTS_DIR / "length_vs_rt.png")
    plot_freq_vs_rt(df, PLOTS_DIR / "freq_vs_rt.png")

    corr_rows = []
    pairs = [
        ("length", "mean_rt"),
        ("length", "log_frequency"),
        ("log_frequency", "mean_rt"),
        ("surprisal", "mean_rt"),
    ]
    for x, y in pairs:
        r, p = pearsonr(df[x], df[y])
        corr_rows.append({"x": x, "y": y, "r": r, "p_value": p})

    corr_df = pd.DataFrame(corr_rows)
    save_df(corr_df, TABLES_DIR / "part1_correlations.csv")
