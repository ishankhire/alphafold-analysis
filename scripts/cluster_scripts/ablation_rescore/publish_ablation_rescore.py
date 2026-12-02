"""Reconcile the historical score cells and publish the validated full-domain release."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import fcntl
import os
from pathlib import Path
import statistics

from ablation_rescore import (
    AFFECTED, BINARY, BINARY_SHA, CAMEO, ECOD, EXCLUDED, GLOBAL, GLOBAL_MASTER, HISTORICAL,
    LAYERS, RELEASE, SCORE_FIELDS, SM, WIDE, WIDE_MASTER, WORK, checked_score, digest, load_json,
    read_csv, reference_path, row_key, score_task, source_tables, task_key, unique,
    write_csv, write_json,
)

CAMEO_CONTROLS = ("7ppp_A", "7poh_B")
RANGE_FIELDS = ("dataset", "protein", "condition", "layer", "selected_normalization",
                "historical", "legacy", "full_domain", "delta", "legacy_replay_delta", "ter_delta")
MEAN_FIELDS = ("condition", "layer", "cohort", "n_proteins",
               "mean_historical", "mean_full_domain", "delta")
SCORE_PRECISION = 1.0001e-5


def load_scores(work, *, complete=True):
    plan = unique(read_csv(work / "predictions.csv"), task_key)
    scored = unique((row for path in (work / "shards").glob("*/*.csv")
                     for row in read_csv(path)), task_key)
    if set(scored) - set(plan) or (complete and set(plan) != set(scored)):
        raise ValueError(f"Scoring coverage does not match plan. Missing {len(set(plan) - set(scored))}; "
                         f"unexpected {len(set(scored) - set(plan))}")
    for key, row in scored.items():
        task = plan[key]
        if any(task[field] != row[field] for field in task):
            raise ValueError(f"Scored row is inconsistent with plan: {key}")
    return scored


def cameo_control_scores(work, qc, historical):
    for pid in CAMEO_CONTROLS:
        for layer in (0, 47):
            pred = CAMEO / "work_hdd_bekh/openfold_reps_outputs_sm" / (
                f"my_outputs_align_{pid}_representations_load_from_saved_layer_{layer}")
            pred = pred / "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb"
            row = dict(dataset="CAMEO", protein=pid, table=f"{SM}.csv", condition=SM, layer=layer,
                       run=1, purpose="control", prediction=str(pred), archive_relative="",
                       reference=str(reference_path(work, "CAMEO", pid)),
                       historical_score=historical[f"{SM}.csv"]["CAMEO", pid][f"L{layer}"])
            if digest(Path(row["reference"])) != qc["CAMEO", pid]["reference_sha256"]:
                raise ValueError(f"Reference changed for {pid}")
            yield score_task(row, qc["CAMEO", pid])


def cell_groups(scored):
    groups = defaultdict(list)
    for row in scored:
        key = (row["table"], *row_key(row), row["layer"])
        groups[key].append(row)
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row["run"]))
        if [int(row["run"]) for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Run order/coverage changed for {key}")
        yield key, rows


@lru_cache
def raw_rows(path, fields):
    if not path.is_file():
        return {}
    return unique(read_csv(path), lambda row: tuple(row[field] for field in fields))


@lru_cache
def raw_source_path(work, relative):
    delta = ECOD / relative
    return delta if delta.is_file() else work / "pace_source_scores" / relative


def archived_scores(work, source_rows):
    row = source_rows[0]
    if row["condition"] == SM or row["dataset"] != "ECOD":
        return None, []
    archive, protein, *_ = Path(row["archive_relative"]).parts
    filename = f"{protein}_tm_scores.csv" if row["layer"] == "" else "tm_layerwise_matrix.csv"
    path = raw_source_path(work, Path(archive) / protein / filename)
    if row["layer"] == "":
        raw = raw_rows(path, ("experiment_name",))
        entries = []
        for run in source_rows:
            relative_prediction = run["archive_relative"]
            key = (Path(relative_prediction).parts[-3],)
            evidence = raw.get(key)
            if evidence is None or not evidence["pred_pdb"].endswith("/" + relative_prediction):
                return path, []
            entries.append(checked_score(evidence["tm_score"]))
    else:
        raw = raw_rows(path, ("experiment", "run_tag"))
        evidence = raw.get((row["condition"], "run1"))
        if evidence is None:
            return path, []
        entries = [checked_score(evidence[f"L{row['layer']}"])]
    return path, entries


def collect_parity(historical, groups, work=None):
    rows = []
    for (table, source, protein, layer), runs in groups:
        if source != "ECOD":
            continue
        old = historical[table][source, protein]["tm_mean" if layer == "" else f"L{layer}"]
        if any(run["historical_score"] != old for run in runs):
            raise ValueError(f"Historical score changed for {table}: {protein}")
        historical_score = checked_score(old)
        values = {
            name: statistics.mean(checked_score(run[f"legacy_{name}"]) for run in runs)
            for name in ("predicted", "reference")
        }
        path, raw = archived_scores(work, runs) if work is not None else (None, [])
        raw_mean = statistics.mean(raw) if raw else None
        rows.append(dict(table=table, protein=protein, layer=layer, historical=old,
                         legacy_predicted=values["predicted"], legacy_reference=values["reference"],
                         delta_predicted=values["predicted"] - historical_score,
                         delta_reference=values["reference"] - historical_score,
                         raw_archive=str(path) if path is not None else "", raw_tm_mean=raw_mean,
                         raw_minus_historical=raw_mean - historical_score if raw else None))
    return rows


def master_rows(paths, tables, archive_path, key_fields):
    archived = unique(read_csv(archive_path), lambda row: (*row_key(row), row["experiment"]))
    combined = unique((row for path in paths for row in tables[path].values()),
                      lambda row: (*row_key(row), row["experiment"]))
    if set(archived) != set(combined):
        raise ValueError(f"Master and split table key sets differ: {archive_path}")
    return [dict(archived[k], **{f: combined[k][f] for f in key_fields}) for k in archived]


def check_scored_changes(old, new, ledger):
    expected_changes = set()
    for row in ledger:
        key = row["table"], (row["dataset"], row["protein"])
        field = "tm_mean" if row["layer"] == "" else f"L{row['layer']}"
        expected_changes.add((*key, field))
        if field == "tm_mean" and old[key[0]][key[1]]["tm_std"]:
            expected_changes.add((*key, "tm_std"))
    changes = set()
    for path, table in old.items():
        for key, row in table.items():
            for field, value in row.items():
                if new[path][key][field] != value:
                    changes.add((path, key, field))
    if extra := changes - expected_changes:
        raise ValueError(f"Unexpected split table changes: {sorted(extra)[:5]}")
    return len(changes)


def impact_summary(old, new):
    for table, rows in old.items():
        fields = ("tm_mean",) if table.startswith("global/") else LAYERS
        for field in fields:
            for cohort in ("full", "ECOD", "regression"):
                keys = [
                    key for key in rows
                    if (cohort != "regression" or key[1] not in EXCLUDED)
                    and (cohort != "ECOD" or key[0] == "ECOD")
                ]
                before = statistics.mean(float(rows[key][field]) for key in keys)
                after = statistics.mean(float(new[table][key][field]) for key in keys)
                yield dict(zip(MEAN_FIELDS, (
                    rows[keys[0]]["experiment"], field if field != "tm_mean" else "", cohort,
                    len(keys), before, after, after - before,
                )))


def construct_release(staged, scored, historical, qc, normalization, parity_evidence, parity_path):
    groups = list(cell_groups(scored))
    new = {path: {key: dict(row) for key, row in table.items()} for path, table in historical.items()}
    ledger = []
    for (table, source, protein, layer), runs in groups:
        if runs[0]["purpose"] != "patch":
            continue
        metric = normalization[table]
        initial, updated = historical[table][source, protein], new[table][source, protein]
        target = "tm_mean" if layer == "" else f"L{layer}"
        old = checked_score(initial[target])
        legacy = statistics.mean(checked_score(run[f"legacy_{metric}"]) for run in runs)
        values = [checked_score(run[f"full_{metric}"]) for run in runs]
        if layer == "":
            if len(values) != int(initial["n_runs"]):
                raise ValueError(f"Global replicate count changed for {table}: {protein}")
            full = statistics.mean(values)
            if initial["tm_std"]:
                updated["tm_std"] = str(statistics.stdev(values))
        else:
            (full,) = values
        if full != old:
            updated[target] = str(full)
        ledger.append(dict(table=table, **dict(zip(RANGE_FIELDS, (
            source, protein, initial["experiment"], layer, metric, old, legacy, full,
            full - old, legacy - old, full - legacy,
        )))))
    cell_counts = Counter("global" if r["layer"] == "" else "structure_module" if r["condition"] == SM
                          else "layerwise" for r in ledger)
    if cell_counts != {"layerwise": 6720, "structure_module": 480, "global": 150}:
        raise ValueError(f"Unexpected patch coverage: {cell_counts}")
    changed_fields = check_scored_changes(historical, new, ledger)
    wide = [p for p in new if not p.startswith("global/")]
    glob = [p for p in new if p.startswith("global/")]
    for paths, master, fields, scores, n in (
        (wide, WIDE_MASTER, WIDE, LAYERS, 8310),
        (glob, GLOBAL_MASTER, GLOBAL, ("tm_mean", "tm_std", "n_runs"), 8156),
    ):
        for path in paths:
            write_csv(staged / Path(path).name, fields, new[path].values(), freeze=True)
        rows = master_rows(paths, new, HISTORICAL / master, scores)
        if len(rows) != n:
            raise ValueError(f"Bad master table length: {master}")
        write_csv(staged / Path(master).name, fields, rows, freeze=True)
    source_tables(staged, flat=True)
    write_csv(staged / "rescore_audit.csv", SCORE_FIELDS, scored, freeze=True)
    write_csv(staged / "corrected_cells.csv", ("table", *RANGE_FIELDS), ledger, freeze=True)
    write_csv(staged / "score_change_summary.csv", MEAN_FIELDS, impact_summary(historical, new),
              freeze=True)
    write_csv(staged / "protein_qc.csv", tuple(next(iter(qc.values()))), qc.values(), freeze=True)
    files = sorted(str(p.relative_to(staged)) for p in staged.rglob("*.csv"))
    historical_files = (*historical, WIDE_MASTER, GLOBAL_MASTER)
    release_manifest = {
        "release_id": "full_domain_v1",
        "status": "validated",
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_path": str(RELEASE),
        "historical_path": str(HISTORICAL),
        "historical_checksums": {p: digest(HISTORICAL / p) for p in historical_files},
        "output_checksums": {p: digest(staged / p) for p in files},
        "scoring": {
            "algorithm": "TM-align", "version": "20240303", "executable": str(BINARY),
            "executable_sha256": BINARY_SHA, "argument_order": ["prediction", "reference"],
            "ter": 2, "legacy_ter": 3, "ecod_normalization": normalization,
        },
        "validation": {
            "historical_inputs": "standalone tables, including the four patched triangle tables",
            "source_proteins": len(qc), "regression_comparison_proteins": len(qc) - len(EXCLUDED),
            "regression_exclusions": EXCLUDED, "affected_ecod": AFFECTED,
            "rescored_prediction_count": sum(row["purpose"] == "patch" for row in scored),
            "scored_controls": sum(row["purpose"] == "control" for row in scored),
            "corrected_cells_by_family": cell_counts, "changed_split_table_values": changed_fields,
            "historical_parity": parity_evidence,
            "historical_parity_path": str(parity_path),
            "historical_parity_sha256": digest(parity_path),
        },
    }
    marker = staged / "release_manifest.json"
    if marker.exists():
        release_manifest["validated_utc"] = load_json(marker)["validated_utc"]
    write_json(marker, release_manifest, freeze=True)


def historical_normalization(parity):
    """Check archive mappings and measure replay variation under historical normalization."""
    groups = defaultdict(list)
    for row in parity:
        raw_mean = row["raw_tm_mean"]
        if ((raw_mean is None and row["table"] != f"{SM}.csv")
                or (raw_mean is not None and abs(row["raw_minus_historical"]) > SCORE_PRECISION)):
            raise ValueError(f"Historical archive evidence disagrees or is unavailable: {row}")
        groups[row["table"]].append(row)
    stats = {}
    for table, rows in groups.items():
        prediction_errors = [abs(row["delta_predicted"]) for row in rows]
        reference_errors = [abs(row["delta_reference"]) for row in rows]
        prediction_wins = sum(p + SCORE_PRECISION < r for p, r in zip(prediction_errors, reference_errors))
        reference_wins = sum(r + SCORE_PRECISION < p for p, r in zip(prediction_errors, reference_errors))
        if prediction_wins <= reference_wins:
            raise ValueError(f"Historical scores do not establish prediction-length normalization: {table}")
        stats[table] = {
            "checked": len(rows),
            "raw_archive_matches": sum(row["raw_tm_mean"] is not None for row in rows),
            "prediction_length_closer": prediction_wins,
            "reference_length_closer": reference_wins,
            "replay_outside_precision": sum(error > SCORE_PRECISION for error in prediction_errors),
            "replay_mean_absolute_difference": statistics.mean(prediction_errors),
            "replay_max_absolute_difference": max(prediction_errors),
        }
    return stats


def publish(staged, work):
    marker = staged / "release_manifest.json"
    manifest = load_json(marker)
    if manifest["status"] != "validated" or manifest["canonical_path"] != str(RELEASE):
        raise ValueError("Expected the validated release manifest")
    paths = list(manifest["output_checksums"])
    if any(Path(path).name != path for path in paths):
        raise ValueError("The canonical collection uses a flat layout")
    paths.append(marker.name)
    if not RELEASE.is_dir():
        raise ValueError(f"Create the authorized release directory first: {RELEASE}")
    for name, sha in manifest["output_checksums"].items():
        if digest(staged / name) != sha:
            raise ValueError(f"Staged file changed: {name}")
    with (work / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in paths:
            destination = RELEASE / name
            if destination.exists() and digest(destination) != digest(staged / name):
                raise ValueError(f"Refusing to overwrite a different release file: {destination}")
        for name in paths:
            destination = RELEASE / name
            if not destination.exists():
                item = staged / name
                item.chmod(0o640)
                os.link(item, destination)
    print(f"Published {len(paths) - 1} checksummed CSVs directly to {RELEASE}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    historical, _ = source_tables(HISTORICAL)
    raw = load_scores(args.work, complete=not args.partial)
    qc = unique(read_csv(args.work / "protein_qc.csv"), row_key)
    scored = list(raw.values()) + list(cameo_control_scores(args.work, qc, historical))
    parity = collect_parity(historical, list(cell_groups(scored)), args.work)
    path = args.work / ("historical_parity_partial.csv" if args.partial else "historical_parity.csv")
    write_csv(path, tuple(parity[0]), parity)
    print(f"Wrote {len(parity)} parity rows to {path}", flush=True)
    if args.stage is None:
        if args.publish:
            parser.error("--publish requires --stage")
        return
    if args.partial:
        parser.error("A partial audit cannot validate a release")
    evidence = historical_normalization(parity)
    normalization = dict.fromkeys(evidence, "predicted")
    if set(normalization) != set(historical):
        raise ValueError("Missing historical normalization checks")
    construct_release(args.stage, scored, historical, qc, normalization, evidence, path)
    if args.publish:
        publish(args.stage, args.work)


if __name__ == "__main__":
    main()
