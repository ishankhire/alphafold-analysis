"""Inventory and re-score the saved structural ablations, then validate a release."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import subprocess

from random_layer_ablation_common import (
    ECOD, FASTA_ROOT, HISTORICAL, digest, has_content, load_json, read_csv, write_csv, write_json,
)
from prepare_random_layer_ablation import stage_references
from score_random_layer_ablation import parse_scores

ROOT = ECOD.parents[1]
WORK = ROOT / "diagnostic_experiments/ablation_full_domain_v1"
RELEASE = ROOT / "ablations"
BINARY = (ROOT / "diagnostic_experiments/ecod_random_layer_ablation_smoke_v1"
          / "runtime/openfold/bin/TMalign")
BINARY_SHA = "a24036f3f0c5ee010287150b2f70c886b2da5f0f1da3b276fde9d628197e8fdf"
CAMEO = ECOD.parent / "cameo"
LAYERS = tuple(f"L{i}" for i in range(48))
WIDE = ("dataset", "protein", "length", "class", "experiment", *LAYERS)
GLOBAL = ("dataset", "protein", "length", "class", "experiment", "tm_mean", "n_runs", "tm_std")
LAYER_COMPONENTS = (
    "ablate_msa_col", "ablate_msa_row", "ablate_msa_transition", "ablate_pair_transition",
    "ablate_tmu", "ablate_tri_start_ablate_tri_end", "ablate_tri_start_ablate_tri_end_ablate_tmu",
)
SM = "structure_module_tm_scores"
WIDE_NAMES = tuple(f"{c}_layerwise_{d}" for c in LAYER_COMPONENTS for d in ("fwd", "rev")) + (SM,)
WIDE_MASTER = "MASTER_all_experiments_wide.csv"
GLOBAL_MASTER = "global/MASTER_global_all_experiments.csv"
AFFECTED = tuple(sorted("""
    001349406 000000464 000002735 001291870 000004796
    000007068 000008710 000008876 000009122 001843702
""".split()))
EXCLUDED = {"000196893": 88, "001681437": 1}
CONTROL = "000002873"
QC_FIELDS = (
    "dataset", "protein", "reference", "reference_sha256", "legacy_ca", "full_ca",
    "internal_ter", "regression_exclusion", "expected_missing_prediction_position",
)
TASK_FIELDS = ("dataset", "protein", "table", "condition", "layer", "run", "purpose",
               "archive_relative", "prediction", "reference", "historical_score")
SCORE_FIELDS = TASK_FIELDS + (
    "prediction_sha256", "reference_sha256", "expected_prediction_ca", "legacy_prediction_ca",
    "full_prediction_ca", "legacy_reference_ca", "full_reference_ca", "legacy_predicted",
    "legacy_reference", "full_predicted", "full_reference",
)
LENGTH = re.compile(r"^Length of (?:Structure|Chain)[ _]([12]):\s+(\d+) residues", re.MULTILINE)


def row_key(row):
    source, protein = row["dataset"].upper(), row["protein"]
    return source, protein.zfill(9) if source == "ECOD" else protein


def unique(rows, key):
    indexed = {}
    for row in rows:
        k = key(row)
        if k in indexed:
            raise ValueError(f"Duplicate key {k}")
        indexed[k] = row
    return indexed


def checked_score(value):
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"Score out of range: {value!r}")
    return result


def source_tables(root, *, flat=False):
    paths = [f"{name}.csv" for name in WIDE_NAMES]
    global_root = root if flat else root / "global"
    paths += sorted(f"global/{p.name}" for p in global_root.glob("global__*.csv"))
    if len(paths) != 30:
        raise ValueError(f"Expected 30 split tables, found {len(paths)}")
    tables = {}
    cohort = None
    for path in paths:
        rows = read_csv(root / (Path(path).name if flat else path))
        global_table = path.startswith("global/")
        expected_fields = GLOBAL if global_table else WIDE
        if not rows or tuple(rows[0]) != expected_fields:
            raise ValueError(f"Wrong header for {path}")
        experiment = Path(path).stem.removeprefix("global__")
        indexed = unique(rows, row_key)
        if cohort is None:
            cohort = set(indexed)
            if Counter(source for source, _ in cohort) != {"ECOD": 400, "CAMEO": 154}:
                raise ValueError("Unexpected cohort")
        expected_cohort = {k for k in cohort if k[0] == "ECOD"} if experiment == "baseline_numrec3" else cohort
        if set(indexed) != expected_cohort:
            raise ValueError(f"Wrong cohort for {path}")
        for row in rows:
            if row["experiment"] != experiment:
                raise ValueError(f"Wrong experiment in {path}")
            if global_table:
                checked_score(row["tm_mean"])
                if int(row["n_runs"]) < 1:
                    raise ValueError(f"Invalid run count in {path}: {row}")
                if row["tm_std"]:
                    checked_score(row["tm_std"])
            else:
                for layer in LAYERS:
                    checked_score(row[layer])
        tables[path] = indexed
    return tables, cohort


def reference_path(work, source, protein):
    if source == "ECOD":
        return work / "references" / f"{protein}.pdbnum.pdb"
    return CAMEO / "projects_bekh/cameo_dset/rcsb_pdb" / f"{protein}.pdb"


def layer_path(protein, condition, layer):
    if condition == SM:
        return Path("experiments/openfold_reps_outputs_sm") / (
            f"my_outputs_align_{protein}_representations_load_from_saved_layer_{layer}")
    direction = condition.rsplit("_", 1)[1]
    start, end = (0, layer) if direction == "fwd" else (layer, 47)
    archive = "experiments_TRI_END_FIX" if "ablate_tri_end" in condition else "experiments"
    return Path(archive) / protein / f"{protein}_{condition}_layers_{start}_to_{end}_run1"


def global_path(protein, condition, run):
    archive = "experiments_TRI_END_FIX" if "ablate_tri_end" in condition else "experiments"
    prefix = "my_outputs_align_" if condition in {"zero_m_before_sm", "zero_z_before_sm"} else ""
    return Path(archive) / protein / f"{prefix}{protein}_{condition}_run{run}"


def make_task(work, protein, path, row, layer, run, purpose):
    condition = row["experiment"]
    run_dir = global_path(protein, condition, run) if layer is None else layer_path(protein, condition, layer)
    relative = run_dir / "predictions" / f"{protein}_model_1_ptm_unrelaxed.pdb"
    return dict(zip(TASK_FIELDS, (
        "ECOD", protein, path, condition, "" if layer is None else layer, run, purpose,
        str(relative), "", str(reference_path(work, "ECOD", protein)),
        row["tm_mean"] if layer is None else row[f"L{layer}"],
    )))


def tasks(work, tables):
    for protein in (*AFFECTED, *EXCLUDED, CONTROL):
        for path, table in tables.items():
            row = table["ECOD", protein]
            if path.startswith("global/"):
                n_runs = int(row["n_runs"])
                if n_runs != (1 if row["experiment"] == "baseline_numrec3" else 3):
                    raise ValueError(f"Unexpected ECOD global replicates for {protein}: {path}")
                for run in range(1, n_runs + 1):
                    yield make_task(work, protein, path, row, None, run,
                                    "patch" if protein in AFFECTED else "control")
            else:
                layers = range(48) if protein != CONTROL else (0, 1, 24, 46, 47)
                for layer in layers:
                    yield make_task(work, protein, path, row, layer, 1,
                                    "patch" if protein in AFFECTED else "control")


def task_key(row):
    return tuple(str(row[k]) for k in ("dataset", "protein", "condition", "layer", "run"))


def inventory(work):
    tables, _ = source_tables(HISTORICAL)
    @lru_cache
    def available_parent(path):
        return path.is_dir()

    def resolve(row):
        relative = Path(row["archive_relative"])
        original = ECOD / relative
        archive = ECOD / relative.parts[0]
        if (available_parent(archive) and available_parent(archive / relative.parts[1])
                and has_content(original)):
            return dict(row, prediction=str(original))
        return dict(row, prediction=str(work / "pace_predictions" / relative))

    with ThreadPoolExecutor(max_workers=8) as pool:
        planned = list(pool.map(resolve, tasks(work, tables)))
    unique(planned, task_key)
    write_csv(work / "predictions.csv", TASK_FIELDS, planned, freeze=True)
    missing = [row["archive_relative"] for row in planned
               if Path(row["prediction"]).is_relative_to(work / "pace_predictions")]
    with (work / "pace_predictions.batch").open("w") as stream:
        for path in sorted(set(missing)):
            stream.write(f"{path} {path}\n")
    print(f"{len(planned)} planned predictions; {len(missing)} require PACE", flush=True)


def ca_coordinates(path):
    """Count unique C-alpha positions in the first model and first coordinate chain."""
    legacy, full = {}, {}
    chain = None
    closed = False
    for line in path.read_text().splitlines():
        if line.startswith(("ENDMDL", "END   ")) or line == "END":
            break
        if line.startswith("TER") and chain is not None:
            closed = True
        if not (line.startswith("ATOM  ") or line.startswith("HETATM") and line[17:20] == "MSE"):
            continue
        if line[12:16].strip() != "CA" or line[16] not in " A":
            continue
        if chain is None:
            chain = line[21]
        if line[21] != chain:
            break
        position, residue = line[22:27], line[17:20]
        full.setdefault(position, residue)
        if not closed:
            legacy.setdefault(position, residue)
    if not full or not legacy:
        raise ValueError(f"No C-alpha coordinates in {path}")
    return legacy, full


def geometry(work):
    _, cohort = source_tables(HISTORICAL)
    root = work / "references"
    if not all(has_content(reference_path(work, s, p)) for s, p in cohort if s == "ECOD"):
        stage_references([p for s, p in cohort if s == "ECOD"],
                         ECOD / "pdbs/ecod.latest.pdb.tar.gz", root)
    rows = []
    for source, pid in sorted(cohort):
        path = reference_path(work, source, pid)
        legacy, full = ca_coordinates(path)
        rows.append(dict(zip(QC_FIELDS, (
            source, pid, str(path), digest(path), len(legacy), len(full), len(legacy) != len(full),
            "layer_0_pair_tensor_vs_coordinate_count" if pid in EXCLUDED else "",
            EXCLUDED.get(pid, ""),
        ))))
    observed = {row["protein"] for row in rows if row["internal_ter"]}
    if observed != set(AFFECTED):
        raise ValueError(f"Unexpected internal TER cohort: extra={observed - set(AFFECTED)}, "
                         f"missing={set(AFFECTED) - observed}")
    if sum(row["full_ca"] - row["legacy_ca"] for row in rows) != 586:
        raise ValueError("Expected exactly 586 C-alpha coordinates omitted by legacy parsing")
    write_csv(work / "protein_qc.csv", QC_FIELDS, rows, freeze=True)
    validate_example(work)
    print("554 reference structures audited; regression control passed", flush=True)


def run_align(prediction, reference, ter):
    result = subprocess.run([str(BINARY), str(prediction), str(reference), "-ter", str(ter)],
                            capture_output=True, text=True, check=True, timeout=180)
    lengths = LENGTH.findall(result.stdout)
    if [n for n, _ in lengths] != ["1", "2"]:
        raise ValueError(f"TM-align structure lengths could not be parsed: {prediction}")
    return (*(int(residues) for _, residues in lengths), *parse_scores(result.stdout))


def validate_example(work):
    if digest(BINARY) != BINARY_SHA:
        raise ValueError("The TM-align binary differs from the audited executable")
    pid = "000009122"
    pred = ECOD / layer_path(pid, SM, 47) / "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb"
    ref = reference_path(work, "ECOD", pid)
    if (run_align(pred, ref, 3)[:3] != (410, 314, .76412)
            or run_align(pred, ref, 2)[:3] != (410, 410, .99331)):
        raise ValueError("Known 000009122 score/length check failed")


def validate_prediction(path, pid, coordinates):
    if pid not in EXCLUDED:
        return
    from Bio.SeqUtils import seq1

    expected = "".join(line.strip() for line in (FASTA_ROOT / f"{pid}.fasta").read_text().splitlines()
                       if not line.startswith(">"))
    gap = EXCLUDED[pid]
    positions = [int(p[:4]) for p in coordinates]
    if (expected[gap - 1] != "X"
            or positions != [i for i in range(1, len(expected) + 1) if i != gap]
            or "".join(seq1(aa) for aa in coordinates.values()) != expected[:gap - 1] + expected[gap:]):
        raise ValueError(f"Unexpected coordinate coverage or sequence for {path}")


def score_task(row, reference_qc):
    path, ref = Path(row["prediction"]), Path(row["reference"])
    legacy_pdb, full_pdb = ca_coordinates(path)
    validate_prediction(path, row["protein"], full_pdb)
    if len(legacy_pdb) != len(full_pdb):
        raise ValueError(f"Unexpected internal TER in prediction: {path}")
    old = run_align(path, ref, 3)
    new = run_align(path, ref, 2)
    if old[:2] != (len(full_pdb), int(reference_qc["legacy_ca"])):
        raise ValueError(f"Legacy TM-align lengths disagree with inspected coordinates: {path}: {old[:2]}")
    if new[:2] != (len(full_pdb), int(reference_qc["full_ca"])):
        raise ValueError(f"Full TM-align lengths disagree with inspected coordinates: {path}: {new[:2]}")
    if row["purpose"] == "control" and old != new:
        raise ValueError(f"Full-mode score changed in an unaffected control: {path}")
    return dict(row, prediction_sha256=digest(path),
                reference_sha256=reference_qc["reference_sha256"],
                expected_prediction_ca=len(full_pdb), legacy_prediction_ca=old[0],
                full_prediction_ca=new[0], legacy_reference_ca=old[1], full_reference_ca=new[1],
                legacy_predicted=old[2], legacy_reference=old[3],
                full_predicted=new[2], full_reference=new[3])


def score_shard(work, protein, workers, *, available_only=False, staged_only=False):
    if digest(BINARY) != BINARY_SHA:
        raise ValueError("The TM-align binary differs from the audited executable")
    qc = unique(read_csv(work / "protein_qc.csv"), row_key)
    selected = [row for row in read_csv(work / "predictions.csv") if row["protein"] == protein]
    if not selected:
        raise ValueError(f"No planned predictions for {protein}")
    reference_qc = qc["ECOD", protein]
    if digest(Path(reference_qc["reference"])) != reference_qc["reference_sha256"]:
        raise ValueError(f"Reference changed for {protein}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = defaultdict(list)
        for row in selected:
            groups[row["table"]].append(row)
        for condition, rows in sorted(groups.items()):
            needs_staging = any(Path(row["prediction"]).is_relative_to(work / "pace_predictions")
                                for row in rows)
            if (available_only and needs_staging) or (staged_only and not needs_staging):
                continue
            filename = work / "shards" / protein / Path(condition).name
            if filename.is_file():
                done = read_csv(filename)
                if [task_key(row) for row in rows] != [task_key(row) for row in done]:
                    raise ValueError(f"Unexpected existing checkpoint: {filename}")
                continue
            results = list(pool.map(lambda row: score_task(row, reference_qc), rows))
            write_csv(filename, SCORE_FIELDS, results, freeze=True)
            print(f"{protein} {condition}: {len(results)} predictions scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "geometry", "score"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--protein")
    parser.add_argument("--workers", type=int, default=1)
    scoring_subset = parser.add_mutually_exclusive_group()
    scoring_subset.add_argument("--available-only", action="store_true")
    scoring_subset.add_argument("--staged-only", action="store_true")
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory(args.work)
    elif args.stage == "geometry":
        geometry(args.work)
    else:
        proteins = (*AFFECTED, *EXCLUDED, CONTROL)
        protein = args.protein or proteins[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        score_shard(args.work, protein, args.workers, available_only=args.available_only,
                    staged_only=args.staged_only)


if __name__ == "__main__":
    main()
