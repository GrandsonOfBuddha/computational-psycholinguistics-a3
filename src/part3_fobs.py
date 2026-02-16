from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_rel
from wordfreq import zipf_frequency

from .plotting import plot_fobs_affixes
from .utils import MODELS_DIR, PLOTS_DIR, TABLES_DIR, download_resources, save_df, save_model_summary

SUFFIXES = ["er", "ness", "ment", "tion", "ly", "able", "less", "ful"]


def _fit_model(df: pd.DataFrame, formula: str):
    return smf.ols(formula=formula, data=df).fit()


def _assign_lemma(df: pd.DataFrame) -> pd.DataFrame:
    nlp = download_resources()
    lemmas = []
    for token in nlp.pipe(df["word"].tolist(), disable=["ner", "parser"]):
        if token:
            lemmas.append(token[0].lemma_.lower())
        else:
            lemmas.append("")
    df = df.copy()
    df["lemma"] = lemmas
    df["lemma_length"] = df["lemma"].str.len()
    lemma_freq = df.groupby("lemma", as_index=False)["frequency"].sum().rename(columns={"frequency": "lemma_frequency"})
    df = df.merge(lemma_freq, on="lemma", how="left")
    return df


def _is_real_affix(base: str) -> bool:
    return zipf_frequency(base, "en") >= 3.5


def _get_word_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats = (
        df.groupby("word", as_index=False)
        .agg(length=("length", "mean"), log_frequency=("log_frequency", "mean"))
        .set_index("word")
    )
    return stats.to_dict(orient="index")


def _find_pairs(df: pd.DataFrame, target_pairs: int = 5) -> List[Tuple[str, str, str]]:
    pairs = []
    used_real = set()
    word_stats = _get_word_stats(df)
    words = list(word_stats.keys())
    for suffix in SUFFIXES:
        real = []
        pseudo = []
        for word in words:
            if not word.endswith(suffix):
                continue
            base = word[: -len(suffix)]
            if len(base) < 3:
                continue
            if _is_real_affix(base):
                real.append(word)
            else:
                pseudo.append(word)

        pseudo.sort(key=lambda w: (word_stats[w]["length"], word_stats[w]["log_frequency"]))
        real.sort(key=lambda w: (word_stats[w]["length"], word_stats[w]["log_frequency"]))
        for p in pseudo:
            best_real = None
            best_score = None
            for r in real:
                if r in used_real:
                    continue
                len_diff = abs(word_stats[p]["length"] - word_stats[r]["length"])
                log_freq_diff = abs(word_stats[p]["log_frequency"] - word_stats[r]["log_frequency"])
                if len_diff > 2 or log_freq_diff > 0.5:
                    continue
                score = len_diff + log_freq_diff
                if best_score is None or score < best_score:
                    best_real = r
                    best_score = score
            if best_real is not None:
                used_real.add(best_real)
                pairs.append((suffix, p, best_real))
                if len(pairs) >= target_pairs:
                    return pairs

    if len(pairs) < target_pairs:
        raise ValueError("Not enough pseudo/real affix pairs found. Add more words or adjust suffix list.")
    return pairs


def run(df: pd.DataFrame) -> None:
    df = _assign_lemma(df)

    surface_model = _fit_model(df, "mean_rt ~ frequency + length")
    lemma_model = _fit_model(df, "mean_rt ~ lemma_frequency + lemma_length")

    save_model_summary(surface_model.summary().as_text(), MODELS_DIR / "fobs_surface_model.txt")
    save_model_summary(lemma_model.summary().as_text(), MODELS_DIR / "fobs_lemma_model.txt")

    pairs = _find_pairs(df)
    rows = []
    pseudo_rts = []
    real_rts = []
    for suffix, pseudo_word, real_word in pairs:
        pseudo_rt = df.loc[df["word"] == pseudo_word, "mean_rt"].mean()
        real_rt = df.loc[df["word"] == real_word, "mean_rt"].mean()
        rows.append(
            {
                "suffix": suffix,
                "pseudo_word": pseudo_word,
                "real_word": real_word,
                "pseudo_mean_rt": pseudo_rt,
                "real_mean_rt": real_rt,
            }
        )
        pseudo_rts.append(pseudo_rt)
        real_rts.append(real_rt)

    t_stat, p_value = ttest_rel(pseudo_rts, real_rts)
    result_df = pd.DataFrame(rows)
    result_df["t_stat"] = t_stat
    result_df["p_value"] = p_value

    save_df(result_df, TABLES_DIR / "pseudo_affix_test.csv")

    summary_df = pd.DataFrame(
        [
            {"affix_type": "pseudo", "mean_rt": float(pd.Series(pseudo_rts).mean())},
            {"affix_type": "real", "mean_rt": float(pd.Series(real_rts).mean())},
        ]
    )
    plot_fobs_affixes(summary_df, PLOTS_DIR / "plot_fobs_affixes.png")
