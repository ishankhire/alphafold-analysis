#!/usr/bin/env python3
"""Write CA-trace PDBs of the shared-OLS SMACOF reconstructions for the ten-protein figure.

Inputs
- ``delta_files/shared_ols_smacof_pdb_exports/smacof_coordinates/smacof_coordinates_layer_LL.npz``:
  copied from Delta
  ``/work/hdd/bfna/ikhire/diagnostic_experiments/smacof_error_decomposition_5fold_v1/layer_shards/``.
  Key ``<protein_id>/shared_ols_base256`` holds the observed-matrix SMACOF coordinates, already
  Kabsch-aligned (better of the two z-reflections) to OpenFold's final CA structure.
- ``delta_files/shared_ols_mds_pdb_exports/pdb_files/<pid>/<pid>_reference_ca.pdb``: the same final
  CA structure, used for atom records and as the reference frame.

Outputs mirror the classical-MDS export so the PyMOL renderer and compositor can run unchanged
with ``SHARED_OLS_RECONSTRUCTION=smacof``. The script checks every recomputed RMSD against the
``smacof_rmsd`` column of the decomposition table.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MDS_EXPORT_ROOT = PROJECT_ROOT / "delta_files" / "shared_ols_mds_pdb_exports"
EXPORT_ROOT = PROJECT_ROOT / "delta_files" / "shared_ols_smacof_pdb_exports"
COORDINATE_ROOT = EXPORT_ROOT / "smacof_coordinates"
PDB_ROOT = EXPORT_ROOT / "pdb_files"
DECOMPOSITION_TABLE = (PROJECT_ROOT / "delta_files" / "diagnostic_experiments"
                       / "smacof_error_decomposition_5fold_v1" / "tables" / "decomposition_per_protein.csv.gz")
DELTA_SOURCE = ("/work/hdd/bfna/ikhire/diagnostic_experiments/"
                "smacof_error_decomposition_5fold_v1/layer_shards")

PROBE = "shared_ols_base256"
LAYERS = (0, 10, 20, 30, 40, 47)
RMSD_TOLERANCE = 1e-3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reference(path: Path) -> tuple[list[str], np.ndarray]:
    atom_lines = [line.rstrip("\n") for line in path.open() if line.startswith("ATOM  ")]
    if not atom_lines or any(line[12:16].strip() != "CA" for line in atom_lines):
        raise ValueError(f"Reference is not a nonempty CA-only PDB: {path}")
    coordinates = np.array([[float(line[30:38]), float(line[38:46]), float(line[46:54])]
                            for line in atom_lines])
    return atom_lines, coordinates


def load_published_metrics() -> dict[tuple[str, int], dict[str, float]]:
    with gzip.open(DECOMPOSITION_TABLE, "rt", newline="") as handle:
        return {(row["protein_id"], int(row["layer"])): {"rmsd": float(row["smacof_rmsd"]),
                                                          "tm_score": float(row["smacof_tm_score"]),
                                                          "normalized_stress": float(row["smacof_normalized_stress"])}
                for row in csv.DictReader(handle)
                if row["probe"] == PROBE and row["matrix_type"] == "observed"}


def write_pdb(path: Path, atom_lines: list[str], coordinates: np.ndarray, deviation: np.ndarray,
              protein_id: str, layer: int) -> None:
    lines = [
        "REMARK CA-only trace for shared-OLS SMACOF reconstruction",
        f"REMARK protein={protein_id} layer={layer}",
        f"REMARK source=protocol-2.0 heldout {PROBE} prediction (smacof_error_decomposition_5fold_v1)",
        "REMARK negative predicted distances clipped to zero; metric SMACOF from classical-MDS start",
        "REMARK B-factor=aligned per-residue CA deviation in angstrom",
    ]
    for line, (x, y, z), b in zip(atom_lines, coordinates, deviation):
        lines.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:60]}{b:6.2f}{line[66:]}")
    lines.append("TER")
    lines.extend(f"CONECT{i:5d}{i + 1:5d}" for i in range(1, len(atom_lines)))
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    with (MDS_EXPORT_ROOT / "run_manifest.json").open() as handle:
        protein_ids = json.load(handle)["protein_ids"]
    published = load_published_metrics()
    rows, sources = [], {}
    for layer in LAYERS:
        shard = COORDINATE_ROOT / f"smacof_coordinates_layer_{layer:02d}.npz"
        sources[f"layer_{layer:02d}"] = {"path": str(shard.relative_to(PROJECT_ROOT)),
                                         "sha256": sha256_file(shard)}
        arrays = np.load(shard)
        for protein_id in protein_ids:
            reference_path = MDS_EXPORT_ROOT / "pdb_files" / protein_id / f"{protein_id}_reference_ca.pdb"
            atom_lines, reference = read_reference(reference_path)
            coordinates = arrays[f"{protein_id}/{PROBE}"].astype(np.float64)
            if coordinates.shape != reference.shape:
                raise ValueError(f"{protein_id} layer {layer}: shape {coordinates.shape} != {reference.shape}")
            deviation = np.linalg.norm(coordinates - reference, axis=1)
            rmsd = float(np.sqrt(np.mean(deviation ** 2)))
            metrics = published[(protein_id, layer)]
            if abs(rmsd - metrics["rmsd"]) > RMSD_TOLERANCE:
                raise ValueError(f"{protein_id} layer {layer}: RMSD {rmsd:.4f} != published {metrics['rmsd']:.4f}")

            out_dir = PDB_ROOT / protein_id
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reference_path, out_dir / reference_path.name)
            out_path = out_dir / f"{protein_id}_shared_ols_smacof_layer_{layer:02d}.pdb"
            write_pdb(out_path, atom_lines, coordinates, deviation, protein_id, layer)
            rows.append({"protein_id": protein_id, "layer": layer, "n_residues": len(atom_lines),
                         "rmsd": rmsd, "tm_score": metrics["tm_score"],
                         "normalized_stress": metrics["normalized_stress"],
                         "reconstructed_pdb_path": str(out_path.relative_to(EXPORT_ROOT))})

    with (EXPORT_ROOT / "reconstruction_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "analysis_name": "shared_ols_smacof_pdb_export",
        "run_status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "probe": PROBE,
        "protein_ids": protein_ids,
        "layers": list(LAYERS),
        "reconstruction": "metric_smacof_from_classical_mds_start_rel_tol_1e-10",
        "alignment": "kabsch_to_final_openfold_ca_better_of_z_reflections",
        "tm_score": "TMscore program, fixed correspondence, best of mirror images (from decomposition table)",
        "delta_source": DELTA_SOURCE,
        "coordinate_sources": sources,
        "reference_pdb_source": str((MDS_EXPORT_ROOT / "pdb_files").relative_to(PROJECT_ROOT)),
        "reconstructed_pdb_layout": "pdb_files/<protein_id>/<protein_id>_shared_ols_smacof_layer_<layer>.pdb",
        "rmsd_checked_against": str(DECOMPOSITION_TABLE.relative_to(PROJECT_ROOT)),
    }
    (EXPORT_ROOT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(rows)} SMACOF PDBs under {PDB_ROOT}; all RMSDs match the decomposition table")


if __name__ == "__main__":
    main()
