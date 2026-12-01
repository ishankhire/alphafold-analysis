"""Score manifest predictions against ECOD experimental domains with TM-align."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import subprocess

from random_layer_ablation_common import (
    SCORE_FIELDS, digest, has_content, historical_curves, load_json, read_csv, write_csv, write_json,
)

SCORE = re.compile(r"^\s*TM-score\s*=\s*([\d.]+)\s*\((.*)\)", re.MULTILINE)
CHAIN = re.compile(r"(?:chain|structure)[ _-]*([12])\b", re.IGNORECASE)


def parse_scores(stdout):
    scores = {}
    for score, label in SCORE.findall(stdout):
        chain = CHAIN.search(label)
        if not chain or "normaliz" not in label.lower():
            continue
        key = chain[1]
        value = float(score)
        if key in scores or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid or duplicate TM-align score for structure {key}")
        scores[key] = value
    if set(scores) != {"1", "2"}:
        raise ValueError("TM-align output must identify one length-normalized score per input")
    return scores["1"], scores["2"]


def score_one(executable, prediction, reference):
    result = subprocess.run([str(executable), str(prediction), str(reference)],
                            capture_output=True, text=True, check=True)
    return parse_scores(result.stdout)


def historical_parity(executable, manifest, proteins):
    component = "ablate_msa_row"
    curves = historical_curves(Path(manifest["historical"]), [component])
    comparisons = []
    for pid, protein in proteins.items():
        reference = Path(protein["reference_path"])
        experiments = Path(protein["archived_baseline_pdb"]).parents[2]
        for layer in (0, 7, 24, 47):
            prediction = (experiments / f"{pid}_{component}_layerwise_fwd_layers_0_to_{layer}_run1"
                          / "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb")
            if not has_content(prediction):
                continue
            predicted, experimental = score_one(executable, prediction, reference)
            comparisons.append({
                "protein_id": pid, "component": component, "boundary": layer,
                "prediction": str(prediction), "reference": str(reference),
                "historical_tm": curves[(pid, component, "fwd")][layer],
                "tm_predicted_length": predicted, "tm_experimental_length": experimental,
            })

    tolerance = 0.00005
    informative = [row for row in comparisons if abs(
        row["tm_experimental_length"] - row["tm_predicted_length"]) > 2 * tolerance]
    matching = [key for key in ("tm_experimental_length", "tm_predicted_length")
                if len(informative) >= 2 and all(
                    abs(row[key] - row["historical_tm"]) <= tolerance for row in comparisons)]
    return {"verified_metric": matching[0] if len(matching) == 1 else None,
            "tolerance": tolerance, "informative_pairs": len(informative), "comparisons": comparisons}


def score(root, executable):
    if not has_content(executable):
        raise ValueError(f"Missing TM-align executable: {executable}")
    write_json(root / "metadata" / "scoring_manifest.json",
               {"algorithm": "TM-align", "executable": str(executable.resolve()),
                "executable_sha256": digest(executable), "argument_order": ["prediction", "experimental"]},
               freeze=True)
    proteins = {row["protein_id"]: row for row in read_csv(root / "metadata" / "cohort.csv")}
    rows = []
    for task in read_csv(root / "metadata" / "layer_masks.csv"):
        pid = task["protein_id"]
        directory = root / "predictions" / task["run_id"]
        prediction = directory / "prediction.pdb"
        reference = Path(proteins[pid]["reference_path"])
        row = dict(task, reference_id=pid, tm_predicted_length="", tm_experimental_length="",
                   status="ok", error="")
        try:
            status_path = directory / "run_status.json"
            if not status_path.is_file() or not has_content(prediction):
                raise ValueError("No completed prediction")
            status = load_json(status_path)
            if status["row"] != task or status["pdb_sha256"] != digest(prediction):
                raise ValueError("Prediction differs from the completed run")
            row["tm_predicted_length"], row["tm_experimental_length"] = score_one(
                executable, prediction, reference)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            row.update(status="failed", error=str(error))
        rows.append(row)
    write_csv(root / "tables" / "tm_scores.csv", SCORE_FIELDS, rows)
    failures = sum(row["status"] != "ok" for row in rows)
    manifest = load_json(root / "metadata" / "run_manifest.json")
    if not failures and manifest["phase"] == "replay":
        write_json(root / "metadata" / "historical_scoring_parity.json",
                   historical_parity(executable, manifest, proteins))
    print(f"{datetime.now(timezone.utc).isoformat()} scored {len(rows) - failures}/{len(rows)} predictions",
          flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tmalign", type=Path, required=True)
    args = parser.parse_args()
    return bool(score(args.root, args.tmalign.resolve()))


if __name__ == "__main__":
    raise SystemExit(main())
