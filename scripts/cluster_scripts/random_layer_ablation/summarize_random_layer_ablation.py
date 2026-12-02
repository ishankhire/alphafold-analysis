"""Check the replay and summarize matched TM-score comparisons."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from random_layer_ablation_common import (
    CATEGORIES, COMPONENTS, DRAWS, LAYERS, REPLAY, SKIP_COUNTS, TRIANGLE, comparison_protocol, digest,
    historical_boundary, historical_curves, load_json, parent_chains, read_csv, seed_for,
    write_csv, write_json,
)

EXPERIMENTAL = "tm_experimental_length"
PREDICTED = "tm_predicted_length"
DISPLAY = {
    "ablate_pair_transition": "Pair Transition",
    "ablate_msa_transition": "MSA Transition",
    TRIANGLE: "TMU + Triangle Attention",
    "ablate_msa_row": "MSA Row Attention",
    "ablate_msa_col": "MSA Column Attention",
}
DIRECTION_COLORS = {"random": "black", "fwd": "#1f77b4", "rev": "#c55320"}
CATEGORY_LABELS = {"alpha": "α", "beta": "β", "alpha_beta": "α/β", "alpha_plus_beta": "α+β"}


def complete(root):
    metadata = root / "metadata"
    manifest = load_json(metadata / "run_manifest.json")
    cohort = {r["protein_id"]: r for r in read_csv(metadata / "cohort.csv")}
    mask_file = metadata / "layer_masks.csv"
    if manifest["mask_sha256"] != digest(mask_file):
        raise ValueError("Layer manifest differs from preparation")
    expected = {r["run_id"]: r for r in read_csv(mask_file)}
    scores = {r["run_id"]: r for r in read_csv(root / "tables" / "tm_scores.csv")}
    if (scores.keys() != expected.keys() or len(expected) != manifest["n_predictions"]
            or any(r["status"] != "ok" for r in scores.values())):
        raise ValueError("Expected a successful score for every manifest prediction")
    return manifest, cohort, list(scores.values())


def replay_score_errors(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["protein_id"], row["direction"])].append(abs(row[metric] - row["historical_tm"]))
    return [{"protein_id": pid, "direction": direction, "mae": mean(errors),
             "max_absolute_delta": max(errors)} for (pid, direction), errors in sorted(groups.items())]


def replay_exceeds(errors):
    return any(r["mae"] > 0.03 or r["max_absolute_delta"] > 0.10 for r in errors)


def save_figure(root, name, fig):
    path = root / "figures"
    path.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for fmt in ("pdf", "png"):
        fig.savefig(path / f"{name}.{fmt}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def draw_replay(root, rows, proteins, metric):
    fig, axes = plt.subplots(len(proteins), 2, figsize=(12, 3.3 * len(proteins)),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    for ax_row, pid in zip(axes, sorted(proteins)):
        for ax, direction in zip(ax_row, ("fwd", "rev")):
            data = sorted((r for r in rows if r["protein_id"] == pid and r["direction"] == direction),
                          key=lambda r: r["skip_count"])
            x = [r["skip_count"] for r in data]
            ax.plot(x, [r["historical_tm"] for r in data], label="Saved", color="#1f77b4")
            ax.plot(x, [r[metric] for r in data], "--", label="Replay", color="#c55320")
            ax.set_title(f"{pid} · {direction.upper()}")
    axes[0, 0].legend()
    fig.supxlabel("Layers skipped")
    fig.supylabel("TM-score")
    save_figure(root, "replay_curves", fig)


def checked_scoring(root, manifest):
    protocol = comparison_protocol(Path(manifest["historical"]))
    scoring = load_json(root / "metadata" / "scoring_manifest.json")
    if (protocol != manifest.get("comparison_protocol")
            or protocol != scoring.get("comparison_protocol")
            or protocol["ter"] != scoring.get("ter")
            or protocol["executable_sha256"] != scoring["executable_sha256"]):
        raise ValueError("Scores differ from the prepared comparison release")
    return scoring, protocol["primary_tm_score"]


def replay(root, manifest, proteins, scores, corrected):
    scoring, primary = checked_scoring(root, manifest)
    curves = historical_curves(Path(manifest["historical"]), [TRIANGLE])
    runtime = None
    comparisons = []
    parent_checks = []
    for score in scores:
        pid = score["protein_id"]
        status = load_json(root / "predictions" / score["run_id"] / "run_status.json")
        if runtime is None:
            runtime = status["runtime"]
        if runtime != status["runtime"]:
            raise ValueError("Replay used multiple inference runtimes")

        observed = status["parent_chains"]
        historical_baseline = Path(proteins[pid]["archived_baseline_pdb"])
        count = int(score["skip_count"])
        phase = score["condition"]
        directions = ("fwd", "rev") if phase == "both" else (phase,)
        for direction in directions:
            historical_pdb = historical_baseline
            if corrected is not None and count:
                start, end = (0, count - 1) if direction == "fwd" else (LAYERS - count, LAYERS - 1)
                candidate = (corrected / pid /
                             f"{pid}_{TRIANGLE}_layerwise_{direction}_layers_{start}_to_{end}_run1" /
                             "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb")
                if candidate.is_file():
                    historical_pdb = candidate
            expected = parent_chains(historical_pdb)
            parent_checks.append({"run_id": score["run_id"], "direction": direction,
                                  "historical_pdb": str(historical_pdb), "expected": expected,
                                  "observed": observed, "match": observed == expected})
            if not count:
                continue
            boundary = historical_boundary(direction, count)
            comparisons.append({
                "protein_id": pid, "run_id": score["run_id"], "direction": direction,
                "boundary": boundary, "skip_count": count,
                "historical_tm": curves[(pid, TRIANGLE, direction)][boundary],
                **{key: float(score[key]) for key in (EXPERIMENTAL, PREDICTED)},
            })

    errors = {key: replay_score_errors(comparisons, key) for key in (EXPERIMENTAL, PREDICTED)}
    failed = {
        "template_parents": any(not check["match"] for check in parent_checks),
        "curve_threshold": replay_exceeds(errors[primary]),
    }
    write_csv(root / "tables" / "replay_comparison.csv", list(comparisons[0]), comparisons)
    draw_replay(root, comparisons, proteins, primary)
    report = {"status": "hold" if any(failed.values()) else "pass", "criteria_failed": failed,
              "primary_tm_score": primary, "curve_errors": errors,
              "template_checks": parent_checks, "runtime": runtime,
              "scoring": scoring}
    write_json(root / "replay_report.json", report)
    return report["status"] == "hold"


def paired_rows(proteins, scores, curves, metric):
    baseline = {r["protein_id"]: float(r[metric]) for r in scores if r["condition"] == "unablated"}
    by_cell = defaultdict(list)
    for score in scores:
        if score["condition"] == "random":
            key = (score["protein_id"], score["component"], int(score["skip_count"]))
            by_cell[key].append(float(score[metric]))

    rows = []
    for pid, component, count in product(sorted(proteins), COMPONENTS, SKIP_COUNTS):
        values = by_cell[(pid, component, count)]
        if len(values) != DRAWS:
            raise ValueError(f"Expected {DRAWS} random draws for {(pid, component, count)}")
        fwd = curves[(pid, component, "fwd")][historical_boundary("fwd", count)]
        rev = curves[(pid, component, "rev")][historical_boundary("rev", count)]
        random = mean(values)
        rows.append({"protein_id": pid, "category": proteins[pid]["category"],
                     "component": component, "skip_count": count, "n_draws": DRAWS,
                     "random_tm": random, "random_draw_sd": stdev(values), "fwd_tm": fwd,
                     "rev_tm": rev, "unablated_tm": baseline[pid],
                     "random_minus_fwd": random - fwd, "random_minus_rev": random - rev,
                     "random_loss": baseline[pid] - random, "fwd_loss": baseline[pid] - fwd,
                     "rev_loss": baseline[pid] - rev})
    return rows


def cohort_summary(rows):
    metrics = ("random_tm", "fwd_tm", "rev_tm", "unablated_tm", "random_loss", "fwd_loss", "rev_loss",
               "random_minus_fwd", "random_minus_rev")
    rng = np.random.default_rng(seed_for("ecod-ablation-v1-uncertainty"))
    indices = {cat: rng.integers(0, 8, size=(10_000, 8)) for cat in CATEGORIES}
    summaries = []
    for component, skip in product(COMPONENTS, SKIP_COUNTS):
        by_cat = defaultdict(list)
        for row in rows:
            if row["component"] == component and row["skip_count"] == skip:
                by_cat[row["category"]].append(row)
        means, draws = [], []
        for cat in CATEGORIES:
            data = np.array([[r[metric] for metric in metrics] for r in by_cat[cat]])
            if data.shape != (8, len(metrics)):
                raise ValueError(f"Expected eight complete domains for {cat}, {component}, k={skip}")
            means.append(data.mean(axis=0))
            draws.append(data[indices[cat]].mean(axis=1))
        weights = list(CATEGORIES.values())
        means.append(np.average(means, axis=0, weights=weights))
        draws.append(np.average(draws, axis=0, weights=weights))
        for group, avg, sample in zip((*CATEGORIES, "cohort"), means, draws):
            lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
            for metric, estimate, lower, upper in zip(metrics, avg, lo, hi):
                summaries.append({"component": component, "skip_count": skip, "group": group,
                                  "metric": metric, "mean": estimate, "ci_lower": lower,
                                  "ci_upper": upper, "n_domains": 32 if group == "cohort" else 8})
    return summaries


def draw_comparisons(root, summary):
    specs = (
        ("tm_score_by_skipped_layers", "TM-score", ("random_tm", "fwd_tm", "rev_tm", "unablated_tm")),
        ("tm_score_loss_by_skipped_layers", "TM-score loss from unablated", ("random_loss", "fwd_loss", "rev_loss")),
        ("paired_differences", "Random minus historical TM-score", ("random_minus_fwd", "random_minus_rev")),
    )
    for filename, ylabel, metrics in specs:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True, layout="constrained")
        for ax, (component, label) in zip(axes.flat, DISPLAY.items()):
            for metric in metrics:
                data = [r for r in summary if r["component"] == component
                        and r["metric"] == metric and r["group"] == "cohort"]
                direction = (metric.rsplit("_", 1)[1] if "minus" in metric else metric.split("_")[0])
                color = DIRECTION_COLORS.get(direction, "#777777")
                label_text = {"random": "Random", "fwd": "FWD", "rev": "REV",
                              "unablated": "Unablated"}[direction]
                if "minus" in metric:
                    label_text = f"Random − {label_text}"
                ax.plot(SKIP_COUNTS, [r["mean"] for r in data], marker="o",
                        label=label_text, color=color)
                ax.fill_between(SKIP_COUNTS, [r["ci_lower"] for r in data], [r["ci_upper"] for r in data],
                                color=color, alpha=0.12)
            ax.set_title(label)
            ax.set_xticks(SKIP_COUNTS)
        axes.flat[-1].axis("off")
        axes[0, 0].legend()
        fig.supxlabel("Layers skipped")
        fig.supylabel(ylabel)
        save_figure(root, filename, fig)

    fig, axes = plt.subplots(4, len(COMPONENTS), figsize=(23, 14),
                             sharex=True, sharey=True, layout="constrained")
    for group, ax_row in zip(CATEGORIES, axes):
        for (component, label), ax in zip(DISPLAY.items(), ax_row):
            for direction in ("random", "fwd", "rev"):
                data = [r for r in summary if r["component"] == component and r["group"] == group
                        and r["metric"] == f"{direction}_tm"]
                ax.plot(SKIP_COUNTS, [r["mean"] for r in data], color=DIRECTION_COLORS[direction],
                        label=direction.capitalize() if direction == "random" else direction.upper())
            ax.set_title(f"{CATEGORY_LABELS[group]} · {label}")
            ax.set_xticks(SKIP_COUNTS)
    axes[0, 0].legend()
    fig.supxlabel("Layers skipped")
    fig.supylabel("TM-score")
    save_figure(root, "tm_score_by_category", fig)


def production(root, manifest, proteins, scores, replay_root):
    curves = historical_curves(Path(manifest["historical"]), COMPONENTS)
    report = load_json(replay_root / "replay_report.json")
    scoring, primary = checked_scoring(root, manifest)
    if report["status"] != "pass" or scoring != report["scoring"]:
        raise ValueError("Production summary requires a passing replay with the same TM-align binary")
    rows = paired_rows(proteins, scores, curves, primary)
    summary = cohort_summary(rows)

    write_csv(root / "tables" / "paired_comparisons.csv", list(rows[0]), rows)
    write_csv(root / "tables" / "curve_summary.csv", list(summary[0]), summary)
    write_json(root / "comparison_report.json",
               {"primary_tm_score": primary, "status": "pass"})
    draw_comparisons(root, summary)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, default=REPLAY)
    parser.add_argument("--corrected-predictions", type=Path,
                        help="Optional root containing corrected historical ECOD outputs")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 17.5, "axes.titlesize": 21, "axes.labelsize": 19.25,
                         "legend.fontsize": 15.75, "xtick.labelsize": 17.5, "ytick.labelsize": 17.5})
    manifest, proteins, scores = complete(args.root)
    if manifest["phase"] == "replay":
        return replay(args.root, manifest, proteins, scores, args.corrected_predictions)
    if manifest["phase"] == "main":
        return production(args.root, manifest, proteins, scores, args.replay_root)
    print("Smoke manifest has a successful TM-align score for each prediction")
    return False


if __name__ == "__main__":
    raise SystemExit(main())
