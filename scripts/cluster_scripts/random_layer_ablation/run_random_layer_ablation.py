"""Run and verify a slice of the frozen inference manifest."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from uuid import uuid4

from random_layer_ablation_common import (
    COMPONENTS, DATABASE, REPLAY, comparison_protocol, digest, has_content, load_json, parent_chains,
    read_csv, write_json,
)

ABLATION_LINE = re.compile(r"\[Layer (\d+)\] Ablating (.*?)\.")
CODE_FILES = (
    "run_pretrained_openfold.py", "openfold/config.py", "openfold/model/model.py",
    "openfold/model/evoformer.py", "openfold/data/input_pipeline.py",
)


def runtime_signature(args):
    runner = args.vizfold / CODE_FILES[0]
    evoformer = args.vizfold / "openfold/model/evoformer.py"
    if "if should_ablate_tri_end:" not in evoformer.read_text():
        raise ValueError("VizFold must have the corrected triangle-end guard")
    required = [runner, args.openfold_python, args.weights, args.kalign]
    if missing := [path for path in required if not has_content(path)]:
        raise ValueError(f"Missing OpenFold runtime inputs: {missing}")
    if not args.templates.is_dir():
        raise ValueError(f"Missing template directory: {args.templates}")
    return {
        "openfold_python": str(args.openfold_python.absolute()),
        "openfold_runtime_id": args.runtime_id,
        "weights_path": str(args.weights.resolve()), "weights_sha256": digest(args.weights),
        "kalign": str(args.kalign.resolve()), "kalign_sha256": digest(args.kalign),
        "vizfold": str(args.vizfold.resolve()),
        "vizfold_files": {name: digest(args.vizfold / name) for name in CODE_FILES},
        "templates": str(args.templates.resolve()), "max_template_date": args.template_date,
        "preset": "model_1_ptm", "passes": 1, "skip_relaxation": True, "chunk_above": 440,
    }


def checked_ablations(stdout, expected_layers, expected_names):
    events = [(int(layer), name) for layer, name in ABLATION_LINE.findall(stdout)]
    expected = {(layer, name) for layer in expected_layers for name in expected_names}
    if len(events) != len(expected) or set(events) != expected:
        raise ValueError(f"Unexpected ablation log: missing {expected - set(events)}, "
                         f"extra {set(events) - expected}, observed {len(events)} events")


def start_time():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_one(root, row, protein, runtime, reuse_root):
    run_id = row["run_id"]
    run_dir = root / "predictions" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pdb = run_dir / "prediction.pdb"
        completion = run_dir / "run_status.json"
        if completion.is_file():
            status = load_json(completion)
            if (status["row"] != row or status["runtime"] != runtime or
                    status["input"] != protein or not has_content(pdb) or status["pdb_sha256"] != digest(pdb)):
                raise ValueError(f"Existing prediction provenance mismatch: {run_id}")
            print(f"{start_time()} reuse {run_id}", flush=True)
            return
        if row["condition"] == "unablated" and reuse_root is not None:
            archived = reuse_root / "predictions" / run_id
            if (archived / "run_status.json").is_file():
                source = load_json(archived / "run_status.json")
                source_pdb = archived / "prediction.pdb"
                input_keys = ("protein_id", "sequence_length", "alignment_path", "fasta_path")
                if (source["row"] != row or source["runtime"] != runtime or
                        any(source["input"][k] != protein[k] for k in input_keys) or
                        source["pdb_sha256"] != digest(source_pdb)):
                    raise ValueError(f"Replay baseline provenance mismatch: {run_id}")
                temporary = run_dir / f"baseline_{uuid4().hex}.pdb"
                shutil.copyfile(source_pdb, temporary)
                os.replace(temporary, pdb)
                write_json(completion, dict(source, input=protein, reused_from=str(source_pdb)))
                return

        attempt = run_dir / f"attempt_{uuid4().hex}"
        attempt.mkdir()
        stdout = attempt / "inference.log"
        flags = COMPONENTS.get(row["component"], {})
        layers = tuple(map(int, row["skipped_indices"].split()))
        mask = json.dumps({str(layer): True for layer in layers})
        pid = row["protein_id"]
        base = Path(runtime["vizfold"])
        cmd = [
            runtime["openfold_python"], "-u", str(base / CODE_FILES[0]), protein["fasta_path"],
            runtime["templates"], "--use_precomputed_alignments", protein["alignment_path"],
            "--output_dir", str(attempt), "--config_preset", runtime["preset"], "--model_device",
            "cuda:0", "--num_recycles_save", str(runtime["passes"]), "--skip_relaxation",
            "--data_random_seed", row["data_seed"], "--jax_param_path", runtime["weights_path"],
            "--max_template_date", runtime["max_template_date"], "--kalign_binary_path", runtime["kalign"],
        ]
        if int(protein["sequence_length"]) > runtime["chunk_above"]:
            cmd.append("--enable_chunking")
        for flag in flags:
            cmd.extend((f"--{flag}", mask))

        started = time.monotonic()
        print(f"{start_time()} start {run_id}", flush=True)
        with stdout.open("w") as stream:
            subprocess.run(cmd, cwd=base, stdout=stream, stderr=subprocess.STDOUT, check=True)
        checked_ablations(stdout.read_text(), layers, flags.values())
        output = attempt / "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb"
        if not has_content(output):
            raise ValueError(f"OpenFold produced no PDB for {run_id}")
        parents = parent_chains(output)
        checksum = digest(output)
        os.replace(output, pdb)
        elapsed = time.monotonic() - started
        write_json(completion, {"row": row, "input": protein, "runtime": runtime, "pdb_sha256": checksum,
                   "parent_chains": parents, "inference_log": str(stdout), "seconds": elapsed})
        print(f"{start_time()} complete {run_id} in {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vizfold", type=Path, required=True)
    parser.add_argument("--openfold-python", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True, help="Version or digest of the OpenFold environment")
    parser.add_argument("--kalign", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DATABASE / "params/params_model_1_ptm.npz")
    parser.add_argument("--templates", type=Path, default=DATABASE / "pdb_mmcif/mmcif_files")
    parser.add_argument("--template-date", default="2025-12-01")
    parser.add_argument("--replay-root", type=Path, default=REPLAY)
    parser.add_argument("--task-index", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    metadata = root / "metadata"
    manifest = load_json(metadata / "run_manifest.json")
    if manifest["phase"] != "smoke":
        protocol = comparison_protocol(Path(manifest["historical"]))
        if protocol != manifest.get("comparison_protocol"):
            raise ValueError("A validated full-domain comparison release is required for this run")
    runtime = runtime_signature(args)
    if manifest["mask_sha256"] != digest(metadata / "layer_masks.csv"):
        raise ValueError("Layer manifest differs from preparation")

    if manifest["phase"] == "main":
        report_path = args.replay_root / "replay_report.json"
        report = load_json(report_path)
        replay_design = load_json(args.replay_root / "metadata" / "run_manifest.json")
        checked_keys = ("cohort_seed", "eligible_sha256", "categories_sha256", "historical", "comparison_protocol")
        accepted = report["status"] == "pass"
        override = args.replay_root / "replay_override.json"
        if not accepted and override.is_file():
            # A recorded decision to accept this exact held report
            accepted = load_json(override).get("replay_report_sha256") == digest(report_path)
        if (not accepted or report["runtime"] != runtime or
                any(manifest[k] != replay_design[k] for k in checked_keys)):
            raise ValueError("Production requires a passing replay for this cohort and runtime")

    proteins = {p["protein_id"]: p for p in read_csv(metadata / "cohort.csv")}
    tasks = read_csv(metadata / "layer_masks.csv")
    if args.task_index is not None:
        if not 0 <= args.task_index < len(proteins):
            raise ValueError("Task index is outside the cohort")
        pid = sorted(proteins)[args.task_index]
        tasks = [row for row in tasks if row["protein_id"] == pid]
    for row in tasks:
        run_one(root, row, proteins[row["protein_id"]], runtime,
                args.replay_root if manifest["phase"] == "main" else None)


if __name__ == "__main__":
    main()
