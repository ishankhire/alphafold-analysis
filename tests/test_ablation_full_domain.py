"""Regression checks for full-domain ablation input selection and release boundaries."""
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "scripts/cluster_scripts/ablation_rescore"),
    str(ROOT / "scripts/cluster_scripts/random_layer_ablation"),
]

from ablation_rescore import ca_coordinates, global_path, layer_path, source_tables, tasks
from publish_ablation_rescore import historical_normalization
from random_layer_ablation_common import COMPONENTS, comparison_protocol, digest


def atom(number, chain):
    return f"ATOM  {number:5d}  CA  ALA {chain}{number:4d}       0.000   0.000   0.000"


def test_internal_ter_keeps_only_the_same_coordinate_chain(tmp_path):
    pdb = tmp_path / "split.pdb"
    pdb.write_text("\n".join([atom(1, "A"), "TER", atom(8, "A"), "TER", atom(9, "B"), "END"]))
    legacy, full = ca_coordinates(pdb)
    assert [int(position) for position in legacy] == [1]
    assert [int(position) for position in full] == [1, 8]


def test_archive_paths_preserve_condition_and_boundary():
    pid = "000009122"
    rev = layer_path(pid, "ablate_tri_start_ablate_tri_end_ablate_tmu_layerwise_rev", 46)
    assert rev.parts[0] == "experiments_TRI_END_FIX"
    assert rev.name.endswith("_layers_46_to_47_run1")
    fwd = layer_path(pid, "ablate_msa_row_layerwise_fwd", 1)
    assert fwd.parts[0] == "experiments"
    assert fwd.name.endswith("_layers_0_to_1_run1")
    assert global_path(pid, "zero_m_before_sm", 3).name == f"my_outputs_align_{pid}_zero_m_before_sm_run3"


def test_exact_rescore_and_control_coverage(tmp_path):
    tables, cohort = source_tables(ROOT / "delta_files/layerwise_ablation_csvs")
    rows = list(tasks(tmp_path, tables))
    assert len(cohort) == 554
    assert sum(row["purpose"] == "patch" for row in rows) == 7630
    for pid in ("000196893", "001681437"):
        rows_for_pid = [row for row in rows if row["protein"] == pid]
        assert len(rows_for_pid) == 763
        assert all(row["purpose"] == "control" for row in rows_for_pid)


def test_random_comparison_rejects_changed_release(tmp_path):
    names = [f"{component}_layerwise_{direction}.csv"
             for component in COMPONENTS for direction in ("fwd", "rev")]
    for name in names:
        (tmp_path / name).write_text("validated example")
    manifest = {
        "status": "validated",
        "scoring": {"ter": 2, "executable_sha256": "example",
                    "ecod_normalization": dict.fromkeys(names, "predicted")},
        "output_checksums": {name: digest(tmp_path / name) for name in names},
    }
    (tmp_path / "release_manifest.json").write_text(json.dumps(manifest))
    assert comparison_protocol(tmp_path)["primary_tm_score"] == "tm_predicted_length"
    (tmp_path / names[0]).write_text("different example")
    with pytest.raises(ValueError, match="differs from the published"):
        comparison_protocol(tmp_path)


def test_archive_mapping_distinguishes_replay_drift_from_an_input_error():
    row = {
        "table": "ablate_msa_col_layerwise_fwd.csv",
        "raw_tm_mean": 0.1,
        "raw_minus_historical": 0.0,
        "delta_predicted": -0.002,
        "delta_reference": 0.014,
    }
    stats = historical_normalization([row])[row["table"]]
    assert stats["raw_archive_matches"] == 1
    assert stats["replay_outside_precision"] == 1
    assert stats["replay_max_absolute_difference"] == 0.002

    with pytest.raises(ValueError, match="archive evidence"):
        historical_normalization([dict(row, raw_minus_historical=0.04)])
    with pytest.raises(ValueError, match="archive evidence"):
        historical_normalization([dict(row, raw_tm_mean=None)])
    with pytest.raises(ValueError, match="normalization"):
        historical_normalization([dict(row, delta_reference=0.0)])
