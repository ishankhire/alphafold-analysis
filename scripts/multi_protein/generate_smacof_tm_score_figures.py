#!/usr/bin/env python3
"""Plot SMACOF reconstruction TM-scores and stress for the main paper and its supplement.

Reads the observed-matrix rows of the SMACOF error decomposition
(``smacof_error_decomposition_5fold_v1/tables/decomposition_per_protein.csv.gz``):
one row per probe, layer and protein, with the TMscore-program score of the SMACOF
reconstruction against OpenFold's final prediction and the SMACOF normalized stress.

Outputs, under ``delta_files/publication_plots/smacof_tm_score_v1/``:
  main_figures/main_figure_03_tm_score_smacof.{pdf,png}
  main_figures/main_figure_04_smacof_stress.{pdf,png}       (standalone main-text stress figure)
  supplemental_figures/supp_figure_individual_proteins_tm_score_smacof_by_model.{pdf,png}
  supplemental_figures/supp_figure_smacof_stress.{pdf,png}   (half-width supplement panel)
  source_data/smacof_per_protein_values.csv.gz   (probe x layer x protein; tm_score, normalized_stress)
  source_data/smacof_plot_summary.csv            (probe x layer x metric; mean and 95% bootstrap CI)
  source_data/smacof_tm_score_thresholds.csv     (probe x threshold; first layer whose mean exceeds it)

Style, cohort order and bootstrap (2,000 protein resamples, fixed seed) are those of
``generate_sept_2_publication_plots.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import generate_sept_2_publication_plots as pub

INPUT = (pub.PROJECT_ROOT / "delta_files/diagnostic_experiments/smacof_error_decomposition_5fold_v1"
         / "tables/decomposition_per_protein.csv.gz")
OUTPUT_ROOT = pub.PROJECT_ROOT / "delta_files/publication_plots/smacof_tm_score_v1"
MAIN_DIR = OUTPUT_ROOT / "main_figures"
SUPPLEMENT_DIR = OUTPUT_ROOT / "supplemental_figures"
SOURCE_DIR = OUTPUT_ROOT / "source_data"
METRICS = {"tm_score": "smacof_tm_score", "normalized_stress": "smacof_normalized_stress"}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def load_values(cohort: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(INPUT, dtype={"protein_id": "string"},
                        usecols=["probe", "layer", "protein_id", "matrix_type", *METRICS.values()])
    frame = frame[frame["matrix_type"].eq("observed")].drop(columns="matrix_type")
    frame["protein_id"] = pub.normalize_protein_ids(frame["protein_id"])
    frame = frame.rename(columns={"probe": "analysis_name", **{v: k for k, v in METRICS.items()}})
    expected = len(pub.MODEL_ORDER) * len(pub.LAYERS) * pub.EXPECTED_PROTEINS
    if len(frame) != expected or frame.duplicated(["analysis_name", "layer", "protein_id"]).any():
        raise ValueError(f"Expected {expected} unique observed rows, found {len(frame)}")
    if set(frame["analysis_name"]) != set(pub.MODEL_ORDER) or set(frame["protein_id"]) != set(cohort):
        raise ValueError("Probe set or protein cohort differs from the fivefold publication cohort")
    if frame[list(METRICS)].isna().any().any():
        raise ValueError("Missing SMACOF TM-score or stress values")
    return frame.sort_values(["analysis_name", "layer", "protein_id"]).reset_index(drop=True)


def summarize(frame: pd.DataFrame, cohort: tuple[str, ...]) -> pd.DataFrame:
    counts = pub.bootstrap_counts()
    columns = pd.MultiIndex.from_product([pub.MODEL_ORDER, pub.LAYERS])
    records = []
    for metric in METRICS:
        pivot = frame.pivot(index="protein_id", columns=["analysis_name", "layer"], values=metric)
        pivot = pivot.reindex(index=list(cohort), columns=columns)
        result = pub.bootstrap_matrix_summary(pivot.to_numpy(dtype=float), counts)
        for index, (analysis, layer) in enumerate(columns):
            records.append({
                "metric": metric, "analysis_name": analysis,
                "model": pub.MODEL_SPECS[analysis]["label"], "layer": int(layer),
                "mean": float(result["mean"][index]),
                "bootstrap_ci_low": float(result["bootstrap_ci_low"][index]),
                "bootstrap_ci_high": float(result["bootstrap_ci_high"][index]),
                "n_proteins": int(result["n_proteins_finite"][index]),
            })
    return pd.DataFrame(records)


def thresholds(summary: pd.DataFrame) -> pd.DataFrame:
    tm = summary[summary["metric"].eq("tm_score")]
    rows = []
    for analysis in pub.MODEL_ORDER:
        curve = tm[tm["analysis_name"].eq(analysis)].sort_values("layer")
        for threshold in THRESHOLDS:
            above = curve[curve["mean"] > threshold]
            rows.append({"analysis_name": analysis, "model": pub.MODEL_SPECS[analysis]["label"],
                         "threshold": threshold,
                         "first_layer_mean_above": int(above["layer"].min()) if len(above) else None,
                         "stays_above_after": bool(len(above)) and bool(
                             (curve[curve["layer"] >= above["layer"].min()]["mean"] > threshold).all())})
    return pd.DataFrame(rows)


def individual_figure(frame: pd.DataFrame, summary: pd.DataFrame, stem: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True, sharey=True)
    for axis, analysis in zip(axes.ravel(), pub.MODEL_ORDER):
        spec = pub.MODEL_SPECS[analysis]
        for _, trajectory in frame[frame["analysis_name"].eq(analysis)].groupby("protein_id", sort=False):
            axis.plot(trajectory["layer"], trajectory["tm_score"], color=spec["color"],
                      alpha=0.025, linewidth=0.28)
        curve = summary[summary["analysis_name"].eq(analysis)].sort_values("layer")
        low, high = pub.clip_interval(curve["bootstrap_ci_low"], curve["bootstrap_ci_high"], "unit")
        axis.fill_between(curve["layer"], low, high, color=spec["color"], alpha=0.18, linewidth=0)
        axis.plot(curve["layer"], curve["mean"], color=spec["color"], linestyle=spec["linestyle"],
                  linewidth=2.3)
        pub.style_layer_axis(axis, "", "unit")
        axis.set(xlabel="", ylabel="", ylim=(0, 1), yticks=(0, 0.25, 0.5, 0.75, 1.0))
        axis.set_title(str(spec["label"]))
    figure.supxlabel("Evoformer layer", y=0.015)
    figure.supylabel("Reconstruction TM-score", x=0.015)
    figure.tight_layout(rect=(0.04, 0.04, 1, 1))
    pub.save_figure(figure, SUPPLEMENT_DIR, stem)


def main() -> None:
    for directory in (MAIN_DIR, SUPPLEMENT_DIR, SOURCE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    cohort = pub.load_cohort()
    frame = load_values(cohort)
    summary = summarize(frame, cohort)
    frame.to_csv(SOURCE_DIR / "smacof_per_protein_values.csv.gz", index=False, compression="gzip")
    summary.to_csv(SOURCE_DIR / "smacof_plot_summary.csv", index=False)
    crossing = thresholds(summary)
    crossing.to_csv(SOURCE_DIR / "smacof_tm_score_thresholds.csv", index=False)

    tm_summary = summary[summary["metric"].eq("tm_score")]
    pub.configure_style(font_scale=pub.MAIN_FIGURE_FONT_SCALE)
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    pub.plot_model_lines(axis, tm_summary, "unit")
    pub.style_layer_axis(axis, "Mean reconstruction TM-score", "unit")
    axis.set_ylim(0, 1)
    axis.set_yticks((0, 0.25, 0.5, 0.75, 1.0))
    figure.tight_layout()
    pub.save_figure(figure, MAIN_DIR, "main_figure_03_tm_score_smacof")

    pub.configure_style(font_scale=pub.SUPPLEMENTAL_FIGURE_FONT_SCALE)
    individual_figure(frame, tm_summary, "supp_figure_individual_proteins_tm_score_smacof_by_model")

    stress_summary = summary[summary["metric"].eq("normalized_stress")]
    pub.configure_style(font_scale=pub.MAIN_FIGURE_FONT_SCALE)
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    pub.plot_model_lines(axis, stress_summary, "nonnegative")
    pub.style_layer_axis(axis, "Mean normalized SMACOF stress", "nonnegative")
    axis.set_ylim(0, 0.2)
    axis.set_yticks((0, 0.05, 0.10, 0.15, 0.20))
    axis.legend(frameon=True)
    figure.tight_layout()
    pub.save_figure(figure, MAIN_DIR, "main_figure_04_smacof_stress")

    # Half-width supplement panel, kept for older drafts that place it beside the eigenvalue panel.
    pub.configure_style(font_scale=pub.DENSE_SUPPLEMENTAL_FONT_SCALE)
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    pub.plot_model_lines(axis, summary[summary["metric"].eq("normalized_stress")], "nonnegative")
    pub.style_layer_axis(axis, "Mean normalized SMACOF stress", "nonnegative")
    axis.set_ylim(0, 0.2)
    axis.set_yticks((0, 0.05, 0.10, 0.15, 0.20))
    axis.legend(frameon=True)
    figure.tight_layout()
    pub.save_figure(figure, SUPPLEMENT_DIR, "supp_figure_smacof_stress")

    print(crossing.to_string(index=False))
    pivot = summary.pivot_table(index="layer", columns=["metric", "model"], values="mean")
    print(pivot.loc[[0, 9, 10, 11, 15, 18, 20, 22, 30, 33, 34, 40, 47]].round(3).to_string())


if __name__ == "__main__":
    main()
