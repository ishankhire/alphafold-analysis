#!/usr/bin/env python3
"""Draw the paper's probe figures with the shared linear probe alone, plus all-probe supplement copies.

The main text reports only the shared linear probe; the other three probes move to the
supplement. Main figures draw one thin line per protein plus the equal-weight protein mean,
with no bootstrap band, from the committed per-protein tables. Supplement figures draw the
four probes' means with bootstrap bands from the committed summaries. Inputs are written by
``generate_sept_2_publication_plots.py`` (R2, spatial MAE) and
``generate_smacof_tm_score_figures.py`` (SMACOF TM-score and normalized stress).

Outputs, under ``delta_files/publication_plots/shared_probe_paper_v1/``:
  main_figures/main_figure_01_mean_per_protein_r2_shared.{pdf,png}
  main_figures/main_figure_03_tm_score_smacof_shared.{pdf,png}
  main_figures/main_figure_04_smacof_stress_shared.{pdf,png}
  main_figures/main_figure_15_spatial_distance_mae_combined_shared.{pdf,png}
  supplemental_figures/supp_figure_all_probes_mean_per_protein_r2.{pdf,png}
  supplemental_figures/supp_figure_all_probes_tm_score_smacof.{pdf,png}
  supplemental_figures/supp_figure_all_probes_smacof_stress.{pdf,png}
  supplemental_figures/supp_figure_all_probes_spatial_distance_mae_combined.{pdf,png}
  supplemental_figures/supp_figure_smacof_stress_controls_shared.{pdf,png}

The stress-controls figure adds the two matched-error controls of the SMACOF error
decomposition (``smacof_error_decomposition_5fold_v1``): per protein and layer, the probe's
errors are either replaced by Gaussian errors with each true-distance bin's mean and SD, or
shuffled within the bin (ten bins, three draws averaged), then fitted with the same SMACOF.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

import generate_sept_2_publication_plots as pub

SEPT_2_SOURCE = pub.PROJECT_ROOT / "delta_files/publication_plots/sept_2_plots/source_data"
SMACOF_SOURCE = pub.PROJECT_ROOT / "delta_files/publication_plots/smacof_tm_score_v1/source_data"
OUTPUT_ROOT = pub.PROJECT_ROOT / "delta_files/publication_plots/shared_probe_paper_v1"
MAIN_DIR = OUTPUT_ROOT / "main_figures"
SUPPLEMENT_DIR = OUTPUT_ROOT / "supplemental_figures"
DECOMPOSITION = (pub.PROJECT_ROOT / "delta_files/diagnostic_experiments/smacof_error_decomposition_5fold_v1"
                 / "tables/decomposition_per_protein.csv.gz")
SHARED = "shared_ols_base256"
ALL_PROBES = pub.MODEL_ORDER


def load_summaries() -> dict[str, pd.DataFrame]:
    smacof = pd.read_csv(SMACOF_SOURCE / "smacof_plot_summary.csv")
    tables = {
        "r2": pd.read_csv(SEPT_2_SOURCE / "r2_plot_summary.csv"),
        "spatial": pd.read_csv(SEPT_2_SOURCE / "spatial_distance_mae_plot_summary.csv",
                               dtype={"category_label": "string"}),
        "tm": smacof[smacof["metric"].eq("tm_score")],
        "stress": smacof[smacof["metric"].eq("normalized_stress")],
    }
    for name, table in tables.items():
        if set(table["analysis_name"]) != set(ALL_PROBES):
            raise ValueError(f"{name}: probe set differs from {ALL_PROBES}")
    return tables


# Main-figure y-limits. Values outside them are clipped by the axes; main() prints how many.
R2_LIMITS = (-1.0, 1.0)
SPATIAL_LIMITS = {"0-5": (0, 15), "5-10": (0, 15), "10-40": (0, 15), "40+": (0, 40)}
SPATIAL_TICKS = {"0-5": (0, 5, 10, 15), "5-10": (0, 5, 10, 15), "10-40": (0, 5, 10, 15),
                 "40+": (0, 10, 20, 30, 40)}
PROTEIN_LINE = {"alpha": 0.05, "linewidth": 0.3}
MEAN_COLOR = "#16314F"  # darker than the protein lines so the mean stays visible


def load_shared_values() -> dict[str, pd.DataFrame]:
    """Per-protein shared-probe values: columns layer, protein_id, value (and category_label)."""
    r2 = pd.read_csv(SEPT_2_SOURCE / "r2_per_protein_values.csv", dtype={"protein_id": "string"})
    smacof = pd.read_csv(SMACOF_SOURCE / "smacof_per_protein_values.csv.gz",
                         dtype={"protein_id": "string"})
    spatial = pd.read_csv(SEPT_2_SOURCE / "spatial_distance_mae_per_protein_values.csv.gz",
                          dtype={"protein_id": "string", "category_label": "string"})
    smacof = smacof[smacof["analysis_name"].eq(SHARED)]
    values = {
        "r2": r2[r2["analysis_name"].eq(SHARED)][["layer", "protein_id", "value"]],
        "tm": smacof.rename(columns={"tm_score": "value"})[["layer", "protein_id", "value"]],
        "stress": smacof.rename(columns={"normalized_stress": "value"})[["layer", "protein_id", "value"]],
        "spatial": spatial[spatial["analysis_name"].eq(SHARED)][
            ["category_label", "layer", "protein_id", "value"]],
    }
    for name in ("r2", "tm", "stress"):
        frame = values[name]
        if frame["protein_id"].nunique() != pub.EXPECTED_PROTEINS or len(frame) != (
                pub.EXPECTED_PROTEINS * len(pub.LAYERS)):
            raise ValueError(f"{name}: expected {pub.EXPECTED_PROTEINS} proteins x 48 layers")
    return values


def check_means(values: pd.DataFrame, summary: pd.DataFrame, keys: list[str]) -> None:
    """The plotted protein mean must equal the committed summary mean."""
    mean = values.dropna(subset=["value"]).groupby(keys)["value"].mean().rename("plotted")
    merged = summary[summary["analysis_name"].eq(SHARED)].set_index(keys)["mean"].to_frame().join(mean)
    if not (merged["mean"] - merged["plotted"]).abs().max() < 1e-9:
        raise ValueError("Per-protein mean differs from the summary mean")


def draw_proteins(axis: plt.Axes, values: pd.DataFrame) -> None:
    color = pub.MODEL_SPECS[SHARED]["color"]
    for _, trajectory in values.sort_values("layer").groupby("protein_id", sort=False):
        axis.plot(trajectory["layer"], trajectory["value"], color=color, **PROTEIN_LINE)
    mean = values.dropna(subset=["value"]).groupby("layer")["value"].mean()
    axis.plot(mean.index, mean.to_numpy(), color=MEAN_COLOR, linewidth=2.4)


def report_clipped(name: str, values: pd.DataFrame, low: float, high: float) -> None:
    outside = values[(values["value"] < low) | (values["value"] > high)]
    print(f"{name}: {len(outside)} protein-layer values from {outside['protein_id'].nunique()} "
          f"proteins lie outside the y-axis ({low}, {high})")


def shared_individual_panel(values: pd.DataFrame, ylabel: str, domain: str, stem: str,
                            *, ylim: tuple[float, float], yticks: tuple[float, ...] | None) -> None:
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    draw_proteins(axis, values)
    pub.style_layer_axis(axis, ylabel, domain)
    axis.set_ylim(*ylim)
    if yticks is not None:
        axis.set_yticks(yticks)
    figure.tight_layout()
    pub.save_figure(figure, MAIN_DIR, stem)


def shared_spatial_panel(values: pd.DataFrame, stem: str) -> None:
    figure, axes = plt.subplots(1, len(pub.SPATIAL_BINS), figsize=(12.5, 3.3), sharex=True)
    for axis, category in zip(axes, pub.SPATIAL_BINS):
        draw_proteins(axis, values[values["category_label"].eq(category)])
        pub.style_layer_axis(axis, "", "nonnegative")
        axis.set_ylim(*SPATIAL_LIMITS[category])
        axis.set_yticks(SPATIAL_TICKS[category])
        axis.tick_params(axis="both", labelsize=pub.MAIN_FACET_TICK_LABEL_SIZE)
        axis.set(xlabel="", ylabel="")
        axis.set_title(category, pad=14)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.2, top=0.84, wspace=0.32)
    figure.supylabel("Per-protein\nMAE (Å)", x=0.012, multialignment="center",
                     fontsize=pub.MAIN_FACET_AXIS_LABEL_SIZE)
    figure.supxlabel("Evoformer layer", y=0.01, fontsize=pub.MAIN_FACET_AXIS_LABEL_SIZE)
    pub.save_figure(figure, MAIN_DIR, stem)


def render_shared(values: dict[str, pd.DataFrame], tables: dict[str, pd.DataFrame]) -> None:
    check_means(values["r2"], tables["r2"], ["layer"])
    check_means(values["tm"], tables["tm"], ["layer"])
    check_means(values["stress"], tables["stress"], ["layer"])
    check_means(values["spatial"], tables["spatial"], ["category_label", "layer"])
    pub.configure_style(font_scale=pub.MAIN_FIGURE_FONT_SCALE)
    shared_individual_panel(values["r2"], "Per-protein $R^2$", "unbounded",
                            "main_figure_01_mean_per_protein_r2_shared",
                            ylim=R2_LIMITS, yticks=(-1.0, -0.5, 0, 0.5, 1.0))
    shared_individual_panel(values["tm"], "Reconstruction TM-score", "unit",
                            "main_figure_03_tm_score_smacof_shared",
                            ylim=(0, 1), yticks=(0, 0.25, 0.5, 0.75, 1.0))
    shared_individual_panel(values["stress"], "Normalized SMACOF stress", "nonnegative",
                            "main_figure_04_smacof_stress_shared",
                            ylim=(0, 0.3), yticks=(0, 0.1, 0.2, 0.3))
    shared_spatial_panel(values["spatial"], "main_figure_15_spatial_distance_mae_combined_shared")
    report_clipped("R2", values["r2"], *R2_LIMITS)
    report_clipped("TM-score", values["tm"], 0, 1)
    report_clipped("stress", values["stress"], 0, 0.3)
    for category, (low, high) in SPATIAL_LIMITS.items():
        report_clipped(f"MAE {category}", values["spatial"][values["spatial"]["category_label"].eq(category)],
                       low, high)


# Shuffled is drawn solid and wide, Gaussian dashed on top: the two curves nearly coincide.
CONTROL_STYLES = {
    "control_shuffled": {"label": "Shuffled-error control", "color": "#C2410C", "linestyle": "-",
                         "linewidth": 2.8},
    "control_gaussian": {"label": "Gaussian-error control", "color": "#F0B341", "linestyle": "--",
                         "linewidth": 1.8},
}


def stress_controls_panel(observed: pd.DataFrame) -> None:
    """Observed shared-probe stress (per protein plus mean) against the two controls' means."""
    frame = pd.read_csv(DECOMPOSITION, dtype={"protein_id": "string"},
                        usecols=["probe", "layer", "protein_id", "matrix_type", "smacof_normalized_stress"])
    frame = frame[frame["probe"].eq(SHARED)].rename(columns={"smacof_normalized_stress": "value"})
    frame["protein_id"] = pub.normalize_protein_ids(frame["protein_id"])
    expected = pub.EXPECTED_PROTEINS * len(pub.LAYERS)
    for matrix_type in ("observed", *CONTROL_STYLES):
        part = frame[frame["matrix_type"].eq(matrix_type)]
        if len(part) != expected or part["protein_id"].nunique() != pub.EXPECTED_PROTEINS:
            raise ValueError(f"{matrix_type}: expected {pub.EXPECTED_PROTEINS} proteins x 48 layers")
    merged = observed.merge(frame[frame["matrix_type"].eq("observed")], on=["layer", "protein_id"],
                            suffixes=("", "_decomposition"), validate="one_to_one")
    if len(merged) != expected or (merged["value"] - merged["value_decomposition"]).abs().max() > 1e-9:
        raise ValueError("Observed stress differs between the SMACOF table and the decomposition")

    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    draw_proteins(axis, observed)
    handles = [Line2D([], [], color=MEAN_COLOR, linewidth=2.4, label="Observed, mean")]
    means = {"observed": observed.groupby("layer")["value"].mean()}
    for matrix_type, style in CONTROL_STYLES.items():
        mean = frame[frame["matrix_type"].eq(matrix_type)].groupby("layer")["value"].mean()
        means[matrix_type] = mean
        axis.plot(mean.index, mean.to_numpy(), **{k: v for k, v in style.items() if k != "label"})
        handles.append(Line2D([], [], **style))
    pub.style_layer_axis(axis, "Normalized SMACOF stress", "nonnegative")
    axis.set_ylim(0, 0.3)
    axis.set_yticks((0, 0.1, 0.2, 0.3))
    axis.legend(handles=handles, frameon=True, loc="upper right")
    figure.tight_layout()
    pub.save_figure(figure, SUPPLEMENT_DIR, "supp_figure_smacof_stress_controls_shared")

    wide = frame.pivot_table(index=["protein_id", "layer"], columns="matrix_type", values="value")
    for matrix_type in CONTROL_STYLES:
        below = (wide["observed"] < wide[matrix_type]).mean()
        print(f"stress: observed below {matrix_type} at {below:.2%} of protein-layers")
    table = pd.DataFrame(means)
    print(table.loc[[0, 7, 10, 18, 22, 24, 25, 28, 30, 32, 34, 40, 47]].round(3).to_string())


def single_panel(summary: pd.DataFrame, ylabel: str, domain: str, stem: str, directory: Path,
                 *, ylim: tuple[float, float] | None, yticks: tuple[float, ...] | None,
                 legend: bool) -> None:
    figure, axis = plt.subplots(figsize=(8.4, 5.3))
    pub.plot_model_lines(axis, summary, domain)
    pub.style_layer_axis(axis, ylabel, domain)
    if ylim is not None:
        axis.set_ylim(*ylim)
    if yticks is not None:
        axis.set_yticks(yticks)
    if legend:
        axis.legend(frameon=True)
    figure.tight_layout()
    pub.save_figure(figure, directory, stem)


def spatial_panel(summary: pd.DataFrame, stem: str, directory: Path, *, legend: bool) -> None:
    if not legend:
        # One probe: same facets and limits as the all-probe figure, without the one-entry legend.
        figure, axes = plt.subplots(1, len(pub.SPATIAL_BINS), figsize=(12.5, 3.3), sharex=True)
        for axis, category in zip(axes, pub.SPATIAL_BINS):
            pub.plot_model_lines(axis, summary[summary["category_label"].eq(category)], "nonnegative")
            pub.style_layer_axis(axis, "", "nonnegative")
            last = category == pub.SPATIAL_BINS[-1]
            axis.set_ylim(0, 15 if last else 5)
            axis.set_yticks((0, 5, 10, 15) if last else tuple(range(6)))
            axis.tick_params(axis="both", labelsize=pub.MAIN_FACET_TICK_LABEL_SIZE)
            axis.set(xlabel="", ylabel="")
            axis.set_title(category, pad=14)
        figure.subplots_adjust(left=0.085, right=0.99, bottom=0.2, top=0.84, wspace=0.32)
        figure.supylabel("Mean per-protein\nMAE (Å)", x=0.012, multialignment="center",
                         fontsize=pub.MAIN_FACET_AXIS_LABEL_SIZE)
        figure.supxlabel("Evoformer layer", y=0.01, fontsize=pub.MAIN_FACET_AXIS_LABEL_SIZE)
        pub.save_figure(figure, directory, stem)
        return
    pub.faceted_subgroup_figure(
        summary, pub.SPATIAL_BINS, "Mean per-protein\nMAE (Å)", stem, directory,
        ncols=len(pub.SPATIAL_BINS), figsize=(12.5, 3.9),
        ylimits={c: (0, 5) for c in pub.SPATIAL_BINS[:-1]} | {pub.SPATIAL_BINS[-1]: (0, 15)},
        yticks={c: tuple(range(6)) for c in pub.SPATIAL_BINS[:-1]}
        | {pub.SPATIAL_BINS[-1]: (0, 5, 10, 15)},
        shared_axis_labels=True, title_pad=14,
        axis_label_fontsize=pub.MAIN_FACET_AXIS_LABEL_SIZE,
        tick_label_fontsize=pub.MAIN_FACET_TICK_LABEL_SIZE,
    )


def render(tables: dict[str, pd.DataFrame], probes: tuple[str, ...], directory: Path,
           stems: dict[str, str], legend: bool) -> None:
    # plot_model_lines iterates pub.MODEL_ORDER, so restricting it selects the probes drawn.
    pub.MODEL_ORDER = probes
    pub.configure_style(font_scale=pub.MAIN_FIGURE_FONT_SCALE)
    single_panel(tables["r2"], "Mean per-protein $R^2$", "unbounded", stems["r2"], directory,
                 ylim=None, yticks=None, legend=legend)
    single_panel(tables["tm"], "Mean reconstruction TM-score", "unit", stems["tm"], directory,
                 ylim=(0, 1), yticks=(0, 0.25, 0.5, 0.75, 1.0), legend=legend)
    single_panel(tables["stress"], "Mean normalized SMACOF stress", "nonnegative", stems["stress"],
                 directory, ylim=(0, 0.2), yticks=(0, 0.05, 0.10, 0.15, 0.20), legend=legend)
    spatial_panel(tables["spatial"], stems["spatial"], directory, legend=legend)


def main() -> None:
    for directory in (MAIN_DIR, SUPPLEMENT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    tables = load_summaries()
    values = load_shared_values()
    render_shared(values, tables)
    pub.configure_style(font_scale=pub.MAIN_FIGURE_FONT_SCALE)
    stress_controls_panel(values["stress"])
    render(tables, ALL_PROBES, SUPPLEMENT_DIR, {
        "r2": "supp_figure_all_probes_mean_per_protein_r2",
        "tm": "supp_figure_all_probes_tm_score_smacof",
        "stress": "supp_figure_all_probes_smacof_stress",
        "spatial": "supp_figure_all_probes_spatial_distance_mae_combined",
    }, legend=True)
    print(f"Wrote figures under {OUTPUT_ROOT.relative_to(pub.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
