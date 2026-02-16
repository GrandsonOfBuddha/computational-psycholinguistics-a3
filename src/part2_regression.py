import pandas as pd
import statsmodels.formula.api as smf

from .plotting import plot_content_function_rt, plot_r2_comparison, plot_surprisal_vs_rt
from .utils import MODELS_DIR, PLOTS_DIR, TABLES_DIR, download_resources, save_df, save_model_summary

CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}


def _fit_model(df: pd.DataFrame, formula: str):
    return smf.ols(formula=formula, data=df).fit()


def _add_pos_flags(df: pd.DataFrame) -> pd.DataFrame:
    nlp = download_resources()
    pos_tags = []
    for doc in nlp.pipe(df["word"].tolist(), disable=["ner", "parser"]):
        if doc:
            pos_tags.append(doc[0].pos_)
        else:
            pos_tags.append("X")
    df = df.copy()
    df["pos"] = pos_tags
    df["is_content"] = df["pos"].isin(CONTENT_POS)
    return df


def run(df: pd.DataFrame) -> None:
    df = _add_pos_flags(df)

    plot_surprisal_vs_rt(df, PLOTS_DIR / "surprisal_vs_rt.png")
    plot_content_function_rt(df, PLOTS_DIR / "plot_content_function_rt.png")

    model1 = _fit_model(df, "mean_rt ~ frequency + length")
    model2 = _fit_model(df, "mean_rt ~ surprisal + length")

    save_model_summary(model1.summary().as_text(), MODELS_DIR / "h1_model1.txt")
    save_model_summary(model2.summary().as_text(), MODELS_DIR / "h1_model2.txt")

    comparison = pd.DataFrame(
        [
            {
                "model": "frequency+length",
                "r2": model1.rsquared,
                "adj_r2": model1.rsquared_adj,
                "aic": model1.aic,
                "bic": model1.bic,
            },
            {
                "model": "surprisal+length",
                "r2": model2.rsquared,
                "adj_r2": model2.rsquared_adj,
                "aic": model2.aic,
                "bic": model2.bic,
            },
        ]
    )
    save_df(comparison, TABLES_DIR / "h1_comparison.csv")

    content_df = df[df["is_content"]].copy()
    function_df = df[~df["is_content"]].copy()

    content_m1 = _fit_model(content_df, "mean_rt ~ frequency + length")
    content_m2 = _fit_model(content_df, "mean_rt ~ surprisal + length")
    func_m1 = _fit_model(function_df, "mean_rt ~ frequency + length")
    func_m2 = _fit_model(function_df, "mean_rt ~ surprisal + length")

    save_model_summary(content_m1.summary().as_text(), MODELS_DIR / "h2_content_model1.txt")
    save_model_summary(content_m2.summary().as_text(), MODELS_DIR / "h2_content_model2.txt")
    save_model_summary(func_m1.summary().as_text(), MODELS_DIR / "h2_function_model1.txt")
    save_model_summary(func_m2.summary().as_text(), MODELS_DIR / "h2_function_model2.txt")

    r2_df = pd.DataFrame(
        [
            {"model": "content_freq", "r2": content_m1.rsquared},
            {"model": "content_surprisal", "r2": content_m2.rsquared},
            {"model": "function_freq", "r2": func_m1.rsquared},
            {"model": "function_surprisal", "r2": func_m2.rsquared},
        ]
    )
    plot_r2_comparison(r2_df, PLOTS_DIR / "h2_r2.png")
