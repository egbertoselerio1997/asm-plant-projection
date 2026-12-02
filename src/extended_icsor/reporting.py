"""Descriptive tables and publication-quality figures from retained predictions."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def descriptive_summary(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    numeric = [name for name in frame.select_dtypes(include="number").columns if name not in groups + ["fold"]]
    return frame.groupby(groups, dropna=False)[numeric].agg(["mean", "std", "count"]).reset_index()


def export_summary(frame: pd.DataFrame, groups: list[str], destination: Path) -> None:
    summary = descriptive_summary(frame, groups)
    summary.columns = ["_".join(str(part) for part in col if part) if isinstance(col, tuple) else col
                       for col in summary.columns]
    summary.to_csv(destination.with_suffix(".csv"), index=False)
    summary.to_latex(destination.with_suffix(".tex"), index=False, float_format="%.5g", escape=True)


def save_figure(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_reports(folder: Path, metrics: pd.DataFrame, physics: pd.DataFrame,
                 timing: pd.DataFrame, effects: pd.DataFrame) -> None:
    tables, figures = folder / "tables", folder / "figures"
    for frame, name in [(metrics, "metrics"), (physics, "physics"), (timing, "timing"), (effects, "projection_effects")]:
        frame.to_csv(tables / f"{name}.csv", index=False)
        if not frame.empty:
            keys = [key for key in ["regime", "sample_size", "model", "prediction"] if key in frame.columns]
            export_summary(frame, keys, tables / f"{name}_summary")
    if metrics.empty:
        return
    id_frame = metrics.loc[metrics.regime == "id"]
    curve_rows = []
    for (model, prediction, fold), rows in id_frame.groupby(["model", "prediction", "fold"]):
        rows = rows.sort_values("sample_size")
        sizes, scores = rows.sample_size.to_numpy(), rows.nrmse.to_numpy()
        span = sizes[-1] - sizes[0]
        curve_rows.append({"model": model, "prediction": prediction, "fold": fold,
                           "normalized_learning_curve_auc": float(np.trapezoid(scores, sizes) / span) if span else np.nan})
    curve_frame = pd.DataFrame(curve_rows)
    curve_frame.to_csv(tables / "learning_curve_auc.csv", index=False)
    if not curve_frame.empty:
        export_summary(curve_frame, ["model", "prediction"], tables / "learning_curve_auc_summary")
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, rows in id_frame.loc[id_frame.prediction == "projected"].groupby("model"):
        grouped = rows.groupby("sample_size").nrmse.agg(["mean", "std"])
        ax.plot(grouped.index, grouped["mean"], marker=".", label=model.replace("_regressor", ""))
    ax.set(xlabel="Accepted in-distribution observations", ylabel="Plant-response nRMSE")
    ax.legend(fontsize=7, ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=.2)
    save_figure(fig, figures / "learning_curves")
    largest = id_frame.loc[id_frame.sample_size == id_frame.sample_size.max()]
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped = largest.groupby(["model", "prediction"]).nrmse.mean().unstack()
    grouped.plot.bar(ax=ax)
    ax.set(ylabel="Plant-response nRMSE", xlabel="")
    ax.tick_params(axis="x", labelsize=7)
    save_figure(fig, figures / "id_accuracy")
    ood = metrics.loc[metrics.regime != "id"]
    if not ood.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ood.loc[ood.prediction == "projected"].pivot_table(index="model", columns="regime", values="nrmse").plot.bar(ax=ax)
        ax.set(ylabel="Extrapolation nRMSE (ID training scales)", xlabel="")
        ax.tick_params(axis="x", labelsize=7)
        save_figure(fig, figures / "ood_accuracy")
    if not effects.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        effects.loc[effects.regime == "id"].groupby("model").delta_nrmse.mean().plot.bar(ax=ax)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set(ylabel="Projected minus raw nRMSE", xlabel="")
        ax.tick_params(axis="x", labelsize=7)
        save_figure(fig, figures / "projection_accuracy_effect")
