from __future__ import annotations

import random
from typing import List, Tuple

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_rel
from wordfreq import zipf_frequency

from .utils import MODELS_DIR, TABLES_DIR, download_resources, save_df, save_model_summary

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


def _find_pairs(df: pd.DataFrame, target_pairs: int = 5) -> List[Tuple[str, str, str]]:
    pairs = []
    words = df["word"].tolist()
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

        random.shuffle(real)
        random.shuffle(pseudo)
        for p in pseudo:
            for r in real:
                if abs(len(p) - len(r)) <= 2:
                    pairs.append((suffix, p, r))
                    break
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
