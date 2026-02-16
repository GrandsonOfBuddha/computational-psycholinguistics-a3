from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable, Tuple

import nltk
import numpy as np
import pandas as pd
import spacy
from spacy.cli import download as spacy_download

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"
REPORT_DIR = BASE_DIR / "report"


def ensure_dirs() -> None:
    for path in [DATA_DIR, RESULTS_DIR, PLOTS_DIR, TABLES_DIR, MODELS_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def validate_input_files() -> None:
    rt_path = DATA_DIR / "processed_RTs.tsv"
    freqs_dir = DATA_DIR / "freqs"
    gpt_path = DATA_DIR / "all_stories_gpt3.csv"

    missing = []
    if not rt_path.exists():
        missing.append(str(rt_path))
    if not freqs_dir.exists():
        missing.append(str(freqs_dir))
    else:
        freq_files = [p for p in freqs_dir.iterdir() if p.suffix.lower() in [".csv", ".tsv", ".txt"]]
        if not freq_files:
            missing.append(str(freqs_dir))
    if not gpt_path.exists():
        missing.append(str(gpt_path))

    if missing:
        raise FileNotFoundError("Missing required input paths: " + ", ".join(missing))


def download_resources() -> spacy.language.Language:
    nltk.download("wordnet", quiet=True)
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        spacy_download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    return nlp


def _find_column(columns: Iterable[str], options: Iterable[str]) -> str:
    lower = {c.lower(): c for c in columns}
    for opt in options:
        if opt in lower:
            return lower[opt]
    raise ValueError("Required column not found. Options: " + ", ".join(options))


def load_rt_data() -> pd.DataFrame:
    path = DATA_DIR / "processed_RTs.tsv"
    df = pd.read_csv(path, sep="\t")

    word_col = _find_column(df.columns, ["word", "item", "token", "stimulus"])
    rt_col = _find_column(df.columns, ["rt", "reaction_time", "response_time", "rtime"])

    df = df[[word_col, rt_col]].rename(columns={word_col: "word", rt_col: "rt"})
    df["word"] = df["word"].astype(str).str.strip().str.lower()
    df["rt"] = pd.to_numeric(df["rt"], errors="coerce")
    df = df.dropna(subset=["word", "rt"])
    df = df[df["rt"] > 0]
    return df


def compute_mean_rt(df: pd.DataFrame) -> pd.DataFrame:
    mean_df = df.groupby("word", as_index=False)["rt"].mean().rename(columns={"rt": "mean_rt"})
    mean_df["length"] = mean_df["word"].str.len()
    return mean_df


def _read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in [".tsv", ".txt"]:
        df = pd.read_csv(path, sep="\t")
    else:
        df = pd.read_csv(path)
    return df


def load_frequency_tables() -> pd.DataFrame:
    freqs_dir = DATA_DIR / "freqs"
    files = [p for p in freqs_dir.iterdir() if p.suffix.lower() in [".csv", ".tsv", ".txt"]]
    if not files:
        raise FileNotFoundError(f"No frequency tables found in {freqs_dir}")

    frames = []
    for path in files:
        df = _read_table(path)
        try:
            word_col = _find_column(df.columns, ["word", "token", "form"])
            freq_col = _find_column(df.columns, ["freq", "frequency", "count", "counts"])
            df = df[[word_col, freq_col]].rename(columns={word_col: "word", freq_col: "frequency"})
        except ValueError:
            # Handle headerless frequency tables with fixed column positions.
            if df.shape[1] >= 4:
                df = df.iloc[:, [2, 3]].copy()
                df.columns = ["word", "frequency"]
            elif df.shape[1] >= 2:
                df = df.iloc[:, [0, 1]].copy()
                df.columns = ["word", "frequency"]
            else:
                raise ValueError(f"Frequency table {path} has insufficient columns.")
        df["word"] = df["word"].astype(str).str.strip().str.lower()
        df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce").fillna(0)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.groupby("word", as_index=False)["frequency"].sum()
    return combined


def load_gpt_probs() -> pd.DataFrame:
    path = DATA_DIR / "all_stories_gpt3.csv"
    df = pd.read_csv(path)
    cols = {c.lower() for c in df.columns}

    if {"token", "logprob"}.issubset(cols):
        token_col = _find_column(df.columns, ["token"])
        logprob_col = _find_column(df.columns, ["logprob"])
        df = df[[token_col, logprob_col]].rename(columns={token_col: "word", logprob_col: "logprob"})
        df["word"] = df["word"].astype(str).str.strip().str.lower()
        df["logprob"] = pd.to_numeric(df["logprob"], errors="coerce")
        df = df.dropna(subset=["logprob"])
        df["probability"] = np.exp(df["logprob"])
        df = df.groupby("word", as_index=False)["probability"].mean()
        df = df[df["probability"] > 0]
        return df

    word_col = _find_column(df.columns, ["word", "token", "form"])
    prob_col = _find_column(df.columns, ["prob", "probability", "gpt_prob", "gpt3_prob"])
    df = df[[word_col, prob_col]].rename(columns={word_col: "word", prob_col: "probability"})
    df["word"] = df["word"].astype(str).str.strip().str.lower()
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
    df = df.dropna(subset=["probability"])
    df = df[df["probability"] > 0]
    return df


def merge_data(mean_df: pd.DataFrame, freq_df: pd.DataFrame, gpt_df: pd.DataFrame) -> pd.DataFrame:
    df = mean_df.merge(freq_df, on="word", how="left").merge(gpt_df, on="word", how="left")
    df = df.dropna(subset=["frequency", "probability"])
    df["log_frequency"] = np.log(df["frequency"] + 1)
    df["surprisal"] = -np.log(df["probability"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def save_df(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_model_summary(summary_text: str, path: Path) -> None:
    path.write_text(summary_text)


def latex_table(df: pd.DataFrame, float_fmt: str = "%.4f") -> str:
    return df.to_latex(index=False, float_format=float_fmt, na_rep="", escape=True)
