import pandas as pd

from .utils import (
    TABLES_DIR,
    compute_mean_rt,
    load_frequency_tables,
    load_gpt_probs,
    load_rt_data,
    merge_data,
    save_df,
)


def run() -> pd.DataFrame:
    rt_df = load_rt_data()
    mean_df = compute_mean_rt(rt_df)
    freq_df = load_frequency_tables()
    gpt_df = load_gpt_probs()

    save_df(mean_df, TABLES_DIR / "mean_rt_per_word.csv")

    merged_df = merge_data(mean_df, freq_df, gpt_df)
    return merged_df
