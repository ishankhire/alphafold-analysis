# Full-domain ablation TM-score release

The release keeps the original experimental design, PDBs, and cohort. It
corrects the ten ECOD experimental PDBs where an internal `TER` hid part of
the domain from TM-align. Those ten domains are discontinuous and were
predicted as one fused chain; see
[suspicious proteins](../../../docs/analysis/suspicious_proteins.md). The
original structures and tables provide the source keys and the legacy score
controls.

The canonical release is flat under `/work/hdd/bfna/ikhire/ablations/`.
`release_manifest.json` is the completion marker and lists the hashes of
all CSVs. The immutable historical inputs are
`/work/hdd/bfna/ikhire/thayes/FINAL_RESULT_CSVS_TRI_END_FIX_PATCHED_FROM_OLD/`.
Use the standalone triangle tables as the historical scores. The old
layerwise master predates the patched standalone triangle columns.

## Published validation

Delta jobs `24874777` and `24874787` validated and published 36 CSVs
with a checksum manifest. The release re-scores 7,630 saved predictions
for 7,350 eligible cells. All 8,329 cells with raw archive records agree
with the historical tables. The archived structure-module table supplies
the remaining 581 historical cells. Prediction-length normalization is
better supported in every table.

The legacy replay differs beyond recorded precision in 841 of 8,910
cells, with mean absolute difference 0.000212 and maximum 0.02222. All
1,648 control predictions have identical scores in both TER modes. For
the affected cells, the same-binary full-domain correction averages
+0.08293. Replay drift contributes at most 0.000044 to any full-cohort mean.
`corrected_cells.csv` records each effect separately. The release manifest
records the parity report's path and hash for the underlying evidence.

## Delta execution

Deploy `ablation_rescore.py`, `publish_ablation_rescore.py`, and
`ablation_rescore.sbatch` flat in
`/work/hdd/bfna/ikhire/openfold_interpretability_canonical/` beside
`random_layer_ablation_common.py`, `prepare_random_layer_ablation.py`, and
`score_random_layer_ablation.py`. Activate `~/protein_venv`.

Work files are separate under
`/work/hdd/bfna/ikhire/diagnostic_experiments/ablation_full_domain_v1/`:

- `predictions.csv` has one row per archived prediction or ECOD control.
  `pace_predictions.batch` lists only the missing PDBs. Transfer them using
  the [PACE collection](../../../miscellaneous/ecod_pace_transfer/README.md)
  and checksum verification, targeting the work directory's
  `pace_predictions/`. `pace_source_scores/` holds auxiliary raw legacy
  matrices and global tables used for parity.
- `protein_qc.csv` has one row per ECOD or CAMEO reference. The scorer
  verifies both reported lengths against this audit and checks that the
  output sequence for each regression exclusion omits its expected X.
- `shards/<ECOD_ID>/*.csv` are checkpointed by protein and condition.
  `historical_parity.csv` compares archived and derived legacy values.

Run from the flat deployment directory with `CLUSTER_NOTICE_EMAIL` set.

```bash
work=/work/hdd/bfna/ikhire/diagnostic_experiments/ablation_full_domain_v1
mkdir -p "$work/logs"
python3 ablation_rescore.py inventory
geometry_job=$(sbatch --parsable --time=00:10:00 --mail-user="${CLUSTER_NOTICE_EMAIL:?}" \
  --output="$work/logs/reference_%j.out" ablation_rescore.sbatch geometry)
```

After the Globus transfer completes and every listed file is nonempty,
submit CPU scoring. The 13 array indices map to ten target domains, two
regression exclusions, and one unaffected ECOD domain. The cap is ten
concurrent tasks, with four alignments in flight per task. The 1 GiB
allocation uses the measured 417 MiB reference audit and the available-PDB
scoring array as comparators. The longest available-PDB task took
11m24s for 556 predictions. Scaling to 763 predictions and adding roughly
2× headroom gives a 35-minute request for four workers.

```bash
score_job=$(sbatch --parsable --dependency="afterok:$geometry_job" \
  --array=0-12%10 --cpus-per-task=4 --mail-user="${CLUSTER_NOTICE_EMAIL:?}" \
  --output="$work/logs/rescore_%A_%a.out" ablation_rescore.sbatch score --workers 4)
```

A first pass with `--available-only` can score tables whose PDBs are
already on Delta while PACE files are in transit. A separate pass with
`--staged-only` covers the other tables. The two groups use different
checkpoints. Use fresh work directories when historical inputs or the
TM-align binary change.

Run `publish_ablation_rescore.py --partial` for the available-checkpoint
parity audit or run it without `--partial` to require full coverage.
Inspect any differences between the historical and the legacy-mode
replay before assembly. The same entrypoint with
`--stage "$work/release_candidate"` validates and assembles a flat
candidate. Add `--publish` after validation to install the checksummed
CSVs and completion marker. Reports include per-cell score changes and
protein-equal impact by condition and boundary. Publication only
accepts an existing release directory and refuses conflicting files.
