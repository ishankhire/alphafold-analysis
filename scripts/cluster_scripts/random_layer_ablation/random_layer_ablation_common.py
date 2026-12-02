"""Shared experiment definitions and on-disk interfaces."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

LAYERS = 48
SKIP_COUNTS = (2, 4, 8, 16, 24, 32)
DRAWS = 4
TRIANGLE = "ablate_tri_start_ablate_tri_end_ablate_tmu"
COMPONENTS = {
    "ablate_pair_transition": {"ablate_pair_transition": "Pair Transition"},
    "ablate_msa_transition": {"ablate_msa_transition": "MSA Transition"},
    TRIANGLE: {
        "ablate_tri_start": "Triangle Start Attention",
        "ablate_tri_end": "Triangle End Attention",
        "ablate_tmu": "Triangle Multiplicative Updates",
    },
    "ablate_msa_row": {"ablate_msa_row": "MSA Row Attention with Pair Bias"},
    "ablate_msa_col": {"ablate_msa_col": "MSA Column Attention"},
}
CATEGORIES = {"alpha": 100, "beta": 99, "alpha_beta": 99, "alpha_plus_beta": 100}
ALIGNMENT_FILES = ("bfd_uniclust_hits.a3m", "mgnify_hits.sto", "uniref90_hits.sto", "hhsearch_output.hhr")
ECOD = Path("/work/hdd/bfna/ikhire/thayes/ecod")
HISTORICAL = ECOD.parent / "FINAL_RESULT_CSVS_TRI_END_FIX_PATCHED_FROM_OLD"
CANONICAL_ABLATIONS = ECOD.parents[1] / "ablations"
EXPERIMENTS = ECOD.parent.parent / "diagnostic_experiments"
MAIN = EXPERIMENTS / "ecod_random_layer_ablation_v1"
REPLAY = EXPERIMENTS / "ecod_triangle_ablation_replay_v1"
SMOKE = EXPERIMENTS / "ecod_random_layer_ablation_smoke_v1"
FASTA_ROOT = Path("/work/hdd/bekh/thayes/ecod_dataset/fasta_files")
DATABASE = Path("/work/hdd/rhaas/SUP-5301/database")
MASK_FIELDS = ("run_id", "protein_id", "component", "condition", "draw", "skip_count",
               "skipped_indices", "mask_seed", "data_seed")
SCORE_FIELDS = MASK_FIELDS + ("reference_id", "tm_predicted_length", "tm_experimental_length",
                              "status", "error")


def seed_for(*parts):
    digest = hashlib.sha256(json.dumps(parts).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_atomic(path, writer, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if freeze and path.exists():
        buffer = io.StringIO(newline="")
        writer(buffer)
        if path.read_bytes() != buffer.getvalue().encode():
            raise ValueError(f"Frozen artifact has different contents: {path}")
        return
    with NamedTemporaryFile("w", dir=path.parent, newline="", delete=False) as stream:
        writer(stream)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def write_csv(path, fields, rows, *, freeze=False):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_atomic(path, write, freeze=freeze)


def write_json(path, data, *, freeze=False):
    write_atomic(path, lambda stream: json.dump(data, stream, indent=2, sort_keys=True), freeze=freeze)


def load_json(path):
    return json.loads(path.read_text())


def comparison_protocol(root):
    """Freeze the scoring contract for comparing new masks with released curves."""
    marker = root / "release_manifest.json"
    if not marker.is_file():
        raise ValueError(f"Missing validated ablation release: {marker}")
    manifest = load_json(marker)
    scoring = manifest["scoring"]
    if manifest.get("status") != "validated" or scoring["ter"] != 2:
        raise ValueError(f"Unsupported ablation comparison release: {marker}")
    names = [
        f"{component}_layerwise_{direction}.csv"
        for component in COMPONENTS for direction in ("fwd", "rev")
    ]
    metrics = {scoring["ecod_normalization"][name] for name in names}
    if len(metrics) != 1:
        raise ValueError("Comparison curves use different normalization metrics")
    for name in names:
        if digest(root / name) != manifest["output_checksums"][name]:
            raise ValueError(f"Comparison table differs from the published release: {name}")
    (metric,) = metrics
    return {
        "release_sha256": digest(marker),
        "executable_sha256": scoring["executable_sha256"],
        "ter": scoring["ter"],
        "primary_tm_score": {"predicted": "tm_predicted_length",
                             "reference": "tm_experimental_length"}[metric],
    }


def historical_curves(root, components):
    curves = {}
    for component in components:
        for direction in ("fwd", "rev"):
            filename = f"{component}_layerwise_{direction}.csv"
            for row in read_csv(root / filename):
                if row["dataset"] == "ECOD":
                    key = (row["protein"].zfill(9), component, direction)
                    if key in curves:
                        raise ValueError(f"Duplicate historical curve {key}")
                    curves[key] = tuple(float(row[f"L{i}"]) for i in range(LAYERS))
    return curves


def historical_boundary(direction, count):
    return count - 1 if direction == "fwd" else LAYERS - count


def parent_chains(path):
    with path.open() as stream:
        for line in stream:
            if line.startswith("PARENT "):
                names = line.split()[1:]
                return [] if names == ["N/A"] else names
            if line.startswith(("MODEL ", "ATOM ")):
                break
    raise ValueError(f"No template PARENT header in {path}")


def has_content(path):
    return path.is_file() and path.stat().st_size > 0
