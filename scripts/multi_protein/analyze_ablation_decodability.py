#!/usr/bin/env python3
"""Compare cumulative ablation TM-score gaps with fivefold OOF decodability."""

from pathlib import Path

from plot_layerwise_ablation_tm_scores import (
    ABLATIONS,
    INPUT_DIR,
    LAYERS,
    MODEL_SPECS,
    PROJECT_ROOT,
    R2_SUMMARY_PATH,
    configure_style,
    load_cohort,
    load_tm_score_matrix,
    normalize_protein_ids,
    validate_probe_summary,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


OUTPUT_DIR = PROJECT_ROOT / "delta_files/diagnostic_experiments/ablation_decodability_v1"
R2_PER_PROTEIN_PATH = R2_SUMMARY_PATH.with_name("r2_per_protein_values.csv")
ABLATION_LABELS = {
    str(spec["source_stem"]): str(spec["label"]) for spec in ABLATIONS
} | {
    "ablate_msa_col_layerwise": "MSA column attention",
    "ablate_msa_row_layerwise": "MSA row attention",
    "ablate_tmu_layerwise": "TMU",
    "ablate_tri_start_ablate_tri_end_layerwise": "Triangle attention",
}
ABLATION_PLOT_STEMS = {
    "ablate_pair_transition_layerwise": "pair_transition",
    "ablate_msa_transition_layerwise": "msa_transition",
    "ablate_tri_start_ablate_tri_end_ablate_tmu_layerwise": "tmu_triangle_attention",
    "ablate_msa_col_layerwise": "msa_column_attention",
    "ablate_msa_row_layerwise": "msa_row_attention",
    "ablate_tmu_layerwise": "tmu",
    "ablate_tri_start_ablate_tri_end_layerwise": "triangle_attention",
}
SHARED_LINEAR = "shared_ols_base256"
WINDOW_START, WINDOW_END = 10, 20
LAGS = range(-8, 9)
GAP_COLOR = "#212121"


def load_ablation_gaps(cohort: pd.MultiIndex) -> dict[str, np.ndarray]:
    gaps = {}
    for stem in ABLATION_LABELS:
        _, fwd = load_tm_score_matrix(INPUT_DIR / f"{stem}_fwd.csv", cohort)
        _, rev = load_tm_score_matrix(INPUT_DIR / f"{stem}_rev.csv", cohort)
        gaps[stem] = rev - fwd
    return gaps


def load_shared_linear_r2(cohort: pd.MultiIndex) -> np.ndarray:
    scores = pd.read_csv(R2_PER_PROTEIN_PATH, dtype={"protein_id": "string"})
    shared = scores.loc[scores["analysis_name"].eq(SHARED_LINEAR)].copy()
    if not shared["oof_prediction_scope"].eq("heldout_proteins_all_pairs").all():
        raise ValueError("Shared linear R² requires held-out protein predictions")
    shared["protein_id"] = normalize_protein_ids(shared["protein_id"])
    curves = shared.pivot(index=["source", "protein_id"], columns="layer", values="value")
    if set(curves.index) != set(cohort) or set(curves.columns) != set(LAYERS):
        raise ValueError("Shared linear R² must cover the frozen cohort and all layers")
    matrix = curves.reindex(index=cohort, columns=LAYERS).to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Shared linear R² contains missing or nonfinite values")
    return matrix


def lag_slices(n_layers: int, lag: int) -> tuple[slice, slice]:
    start = max(0, -lag)
    stop = min(n_layers, n_layers - lag)
    return slice(start, stop), slice(start + lag, stop + lag)


def lagged_pearson(gap: np.ndarray, r2: np.ndarray, lag: int) -> tuple[int, float]:
    """Pair the gap at layer k with R² at k + lag, using the observed overlap."""
    gap_slice, r2_slice = lag_slices(len(gap), lag)
    r = pearsonr(gap[gap_slice], r2[r2_slice]).statistic
    return gap_slice.stop - gap_slice.start, float(r)


def protein_pearson(gaps: np.ndarray, r2: np.ndarray, lag: int) -> np.ndarray:
    """Within-protein Pearson r; NaN where either paired curve is constant."""
    gap_slice, r2_slice = lag_slices(gaps.shape[1], lag)
    x, y = gaps[:, gap_slice], r2[:, r2_slice]
    valid = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    coefficients = np.full(len(gaps), np.nan)
    if valid.any():
        coefficients[valid] = pearsonr(x[valid], y[valid], axis=1).statistic
    return coefficients


def protein_lag_matrix(gaps: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Per-protein Pearson r with shape (proteins, lags)."""
    return np.column_stack([protein_pearson(gaps, r2, lag) for lag in LAGS])


def mean_protein_pearson(gaps: np.ndarray, r2: np.ndarray, lag: int) -> tuple[int, float]:
    """Average within-protein Pearson r over proteins with variable paired curves."""
    coefficients = protein_pearson(gaps, r2, lag)
    valid = np.isfinite(coefficients)
    if not valid.any():
        return 0, np.nan
    return int(valid.sum()), float(coefficients[valid].mean())


def mean_protein_lag_table(gaps: dict[str, np.ndarray], r2: np.ndarray) -> pd.DataFrame:
    rows = []
    r2_changes = np.diff(r2, axis=1)
    for ablation, gap in gaps.items():
        gap_changes = np.diff(gap, axis=1)
        for lag in LAGS:
            n_levels, level_r = mean_protein_pearson(gap, r2, lag)
            n_changes, change_r = mean_protein_pearson(gap_changes, r2_changes, lag)
            rows.append({
                "ablation_stem": ablation,
                "ablation_label": ABLATION_LABELS[ablation],
                "analysis_name": SHARED_LINEAR,
                "r2_lag_layers": lag,
                "n_layers": len(LAYERS) - abs(lag),
                "n_changes": len(LAYERS) - 1 - abs(lag),
                "n_proteins_total": len(gap),
                "n_proteins_level": n_levels,
                "n_proteins_change": n_changes,
                "level_pearson_r": level_r,
                "change_pearson_r": change_r,
            })
    return pd.DataFrame(rows)


def correlations(
    gaps: dict[str, np.ndarray], probes: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, lag_rows = [], []
    window = slice(WINDOW_START, WINDOW_END)
    for stem, gap in gaps.items():
        gap_changes = np.diff(gap)
        for model, r2 in probes.items():
            r2_changes = np.diff(r2)
            identity = {
                "ablation_stem": stem,
                "ablation_label": ABLATION_LABELS[stem],
                "analysis_name": model,
                "probe_label": MODEL_SPECS[model]["label"],
            }
            levels = {lag: lagged_pearson(gap, r2, lag) for lag in LAGS}
            changes = {lag: lagged_pearson(gap_changes, r2_changes, lag) for lag in LAGS}
            best_level_lag = max(levels, key=lambda lag: levels[lag][1])
            best_change_lag = max(changes, key=lambda lag: changes[lag][1])
            summaries.append(
                dict(
                    identity,
                    n_layers=levels[0][0],
                    level_pearson_r=levels[0][1],
                    n_changes=changes[0][0],
                    change_pearson_r=changes[0][1],
                    gap_gain_layers_10_to_20=gap[WINDOW_END] - gap[WINDOW_START],
                    r2_gain_layers_10_to_20=r2[WINDOW_END] - r2[WINDOW_START],
                    change_pearson_r_layers_10_to_20=pearsonr(
                        gap_changes[window], r2_changes[window]
                    ).statistic,
                    best_level_lag=best_level_lag,
                    best_level_pearson_r=levels[best_level_lag][1],
                    best_change_lag=best_change_lag,
                    best_change_pearson_r=changes[best_change_lag][1],
                )
            )
            lag_rows.extend(
                dict(
                    identity,
                    r2_lag_layers=lag,
                    n_layers=levels[lag][0],
                    level_pearson_r=levels[lag][1],
                    n_changes=changes[lag][0],
                    change_pearson_r=changes[lag][1],
                )
                for lag in LAGS
            )
    return pd.DataFrame(summaries), pd.DataFrame(lag_rows)


def plot_ablation_decodability(
    ablation: str,
    gap: np.ndarray,
    r2: np.ndarray,
    lag_table: pd.DataFrame,
    output_dir: Path,
    correlation_label: str = "Pearson r",
    protein_lags: dict[str, np.ndarray] | None = None,
) -> None:
    """Plot curves and lags; protein_lags adds one thin line per protein."""
    figure, (levels, changes, level_lags, change_lags) = plt.subplots(
        4, 1, figsize=(9.5, 13.2), layout="constrained"
    )
    level_r2 = levels.twinx()
    change_r2 = changes.twinx()
    gap_style = dict(color=GAP_COLOR, linewidth=2.5)
    probe = MODEL_SPECS[SHARED_LINEAR]
    probe_style = dict(color=probe["color"], linestyle=probe["linestyle"], linewidth=2)
    gap_line, = levels.plot(LAYERS, gap, label="Ablation gap", **gap_style)
    probe_line, = level_r2.plot(LAYERS, r2, label=probe["label"], **probe_style)
    changes.plot(LAYERS[1:], np.diff(gap), **gap_style)
    change_r2.plot(LAYERS[1:], np.diff(r2), **probe_style)
    for axis in (levels, changes):
        axis.set(xlim=(0, 47), xticks=(0, 10, 20, 30, 40, 47))
    for axis in (level_r2, change_r2):
        axis.grid(False)
        axis.spines["right"].set_visible(True)
        axis.spines["right"].set_color("#888888")
    correlation_ticks = (-1, -0.5, 0, 0.5, 1)
    levels.set(
        title=f"{ABLATION_LABELS[ablation]} ablation gap and distance decodability",
        ylabel="REV − FWD TM-score", ylim=(-1, 1), yticks=correlation_ticks,
    )
    level_r2.set(
        ylabel=r"Mean per-protein $R^2$", ylim=(0, 1), yticks=(0, 0.25, 0.5, 0.75, 1),
    )
    level_r2.legend(
        handles=[gap_line, probe_line], loc="lower right", ncols=2,
        fontsize=10, framealpha=0.95,
    )
    changes.set(
        title="Change from the previous layer or boundary",
        xlabel="Layer", ylabel="Change in TM-score gap",
        ylim=(-0.8, 0.8), yticks=(-0.8, -0.4, 0, 0.4, 0.8),
    )
    change_r2.set(
        ylabel=r"Change in mean $R^2$",
        ylim=(-0.08, 0.08), yticks=(-0.08, -0.04, 0, 0.04, 0.08),
    )
    changes.axhline(0, color="#888888", linewidth=0.9, zorder=1)

    for axis, column, title in (
        (level_lags, "level_pearson_r", "Cross-correlation of the raw curves"),
        (change_lags, "change_pearson_r", "Cross-correlation of layer-to-layer changes"),
    ):
        if protein_lags is not None:
            per_protein = protein_lags[column]
            axis.plot(
                list(LAGS), per_protein.T, color=probe["color"],
                linewidth=0.4, alpha=0.06, zorder=1,
            )
            n_shown = int(np.isfinite(per_protein).any(axis=1).sum())
            axis.text(
                0.01, 0.03, f"Thin lines: {n_shown} proteins; bold: mean",
                transform=axis.transAxes, fontsize=9, color="#555555",
            )
        axis.plot(
            lag_table["r2_lag_layers"], lag_table[column],
            marker="o", markersize=4,
            **(probe_style | ({"color": "#0b2545", "zorder": 3} if protein_lags is not None else {})),
        )
        axis.axhline(0, color="#888888", linewidth=0.9)
        axis.axvline(0, color="#888888", linewidth=0.9)
        axis.set(
            title=title,
            xlabel=r"$R^2$ lag in layers (positive pairs with later $R^2$ layers)",
            ylabel=correlation_label, ylim=(-1, 1), yticks=correlation_ticks,
            xticks=range(-8, 9, 2),
        )
    filename = f"{ABLATION_PLOT_STEMS[ablation]}_decodability"
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"{filename}.{extension}")
    plt.close(figure)


def main() -> None:
    cohort = load_cohort()
    protein_gaps = load_ablation_gaps(cohort)
    gaps = {ablation: gap.mean(axis=0) for ablation, gap in protein_gaps.items()}
    probes = validate_probe_summary(pd.read_csv(R2_SUMMARY_PATH))
    protein_r2 = load_shared_linear_r2(cohort)
    if not np.allclose(protein_r2.mean(axis=0), probes[SHARED_LINEAR], rtol=0, atol=1e-12):
        raise ValueError("Per-protein shared linear R² does not match the published mean")
    summary, lags = correlations(gaps, probes)
    protein_lags = mean_protein_lag_table(protein_gaps, protein_r2)
    cohort_dir = OUTPUT_DIR / "cohort_mean"
    protein_dir = OUTPUT_DIR / "mean_per_protein"
    cohort_dir.mkdir(parents=True, exist_ok=True)
    protein_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "correlations.csv", index=False, float_format="%.9g")
    lags.to_csv(OUTPUT_DIR / "lagged_correlations.csv", index=False, float_format="%.9g")
    protein_lags.to_csv(protein_dir / "lagged_correlations.csv", index=False, float_format="%.9g")
    configure_style()
    shared_lags = lags[lags["analysis_name"].eq(SHARED_LINEAR)]
    for ablation, gap in gaps.items():
        plot_ablation_decodability(
            ablation, gap, probes[SHARED_LINEAR],
            shared_lags[shared_lags["ablation_stem"].eq(ablation)], cohort_dir,
        )
        plot_ablation_decodability(
            ablation, gap, probes[SHARED_LINEAR],
            protein_lags[protein_lags["ablation_stem"].eq(ablation)], protein_dir,
            correlation_label="Per-protein Pearson r",
            protein_lags={
                "level_pearson_r": protein_lag_matrix(protein_gaps[ablation], protein_r2),
                "change_pearson_r": protein_lag_matrix(
                    np.diff(protein_gaps[ablation], axis=1), np.diff(protein_r2, axis=1)
                ),
            },
        )


if __name__ == "__main__":
    main()
