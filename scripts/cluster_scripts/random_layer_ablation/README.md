# ECOD random layer ablations

Sample eight eligible domains from each ECOD category. Each protein and
component gets four independently seeded permutations. Nested prefixes skip
2, 4, 8, 16, 24, and 32 layers. Each mask produces one unrelaxed PDB. A fixed
per-domain data seed controls MSA sampling. Production swaps any sampled domain listed
in [suspicious proteins](../../../docs/analysis/suspicious_proteins.md) for a
seeded draw from the same class with 300–440 residues; 000009122 became
000008762. The smoke and replay manifests keep the original sample. The archived FWD and REV scores
are evaluated at the matching skip count using the same domains.

## Inputs and deployment

Deploy the Python files and SBATCH launchers flat to
`/work/hdd/bfna/ikhire/openfold_interpretability_canonical/`. Deploy this
README as `random_layer_ablation_README.md` and the category file as
`ecod_protein_categories.csv` in the same directory. The eligibility file is
`regression_protocol_data/regression_master_split_v1.csv`.

- FASTAs live under `/work/hdd/bekh/thayes/ecod_dataset/fasta_files/`.
- Precomputed alignments live under `/work/hdd/bfna/ikhire/thayes/ecod/alignments/<ID>/<ID>/`.
  Pass the outer ID directory to OpenFold.
- Weights and CIFs default to the `params/` and `pdb_mmcif/mmcif_files/`
  subdirectories of `/work/hdd/rhaas/SUP-5301/database/`. The default template
  cutoff is 2025-12-01 from the original logs. Use the logged cutoff when
  a more specific record is available for the conditions being reproduced.
- Experimental PDBs are staged from
  `/work/hdd/bfna/ikhire/thayes/ecod/pdbs/ecod.latest.pdb.tar.gz`.
- Replay and production require the validated [full-domain ablation release](../ablation_rescore/README.md)
  at `/work/hdd/bfna/ikhire/ablations/`. Preparation checks the manifest
  and hashes of the comparison curves. Scoring uses the release's TM-align
  binary and `-ter 2`, with the same length normalization as the saved
  ECOD scores. The earlier smoke scores used the historical TM-align default.
- The archived ECOD comparison structures, where restored, live under
  `/work/hdd/bfna/ikhire/thayes/ecod/experiments/`.

Set `VIZFOLD_ROOT` to the recovered ablation-capable checkout and
`OPENFOLD_PYTHON` to the Python in its GPU-capable inference environment.
Both live outside this repository. Set `OPENFOLD_RUNTIME_ID` to the frozen
environment version or lock digest. Set `KALIGN` and `TMALIGN` to the
absolute paths of executable binaries. The controller and scorer use
`~/protein_venv`. Run `"$OPENFOLD_PYTHON" "$VIZFOLD_ROOT/run_pretrained_openfold.py" --help`
before submitting GPU work to check entrypoint imports. The prediction worker
also verifies the triangle-end guard and records the runtime fingerprints.

## Prepare and run the smoke test

Set `CLUSTER_NOTICE_EMAIL` to the job notification address. Run the commands
from the deployment directory. The `smoke` manifest chooses five domains
across the sampled length range. Each has one mask with two skipped layers,
and each of the five components is used once.

```bash
source ~/protein_venv/bin/activate
experiment=/work/hdd/bfna/ikhire/diagnostic_experiments
smoke=$experiment/ecod_random_layer_ablation_smoke_v1
replay=$experiment/ecod_triangle_ablation_replay_v1
production=$experiment/ecod_random_layer_ablation_v1
prepare=(--eligibility regression_protocol_data/regression_master_split_v1.csv
         --categories ecod_protein_categories.csv)
runtime=(--vizfold "${VIZFOLD_ROOT:?}" --openfold-python "${OPENFOLD_PYTHON:?}"
         --runtime-id "${OPENFOLD_RUNTIME_ID:?}" --kalign "${KALIGN:?}")

python3 prepare_random_layer_ablation.py smoke "${prepare[@]}"
mkdir -p "$smoke/logs"
smoke_job=$(sbatch --parsable --time=00:10:00 --mail-user="${CLUSTER_NOTICE_EMAIL:?}" \
  --output="$smoke/logs/inference_%j.out" run_random_layer_ablation.sbatch \
  --root "$smoke" "${runtime[@]}")
sbatch --dependency="afterok:$smoke_job" --mail-user="$CLUSTER_NOTICE_EMAIL" \
  --output="$smoke/logs/scoring_%j.out" score_random_layer_ablation.sbatch \
  --root "$smoke" --tmalign "${TMALIGN:?}"
```

Review the five PDBs, both TM-align scores, exact ablation events in each
inference log, and GPU allocation time. The smoke stage ends with that review.

## Replay and production

When authorized, prepare replay and main manifests with the same inputs.

```bash
python3 prepare_random_layer_ablation.py replay "${prepare[@]}"
python3 prepare_random_layer_ablation.py main "${prepare[@]}"
mkdir -p "$replay/logs" "$production/logs"
replay_job=$(sbatch --parsable --array=0-2%3 --mail-user="${CLUSTER_NOTICE_EMAIL:?}" \
  --output="$replay/logs/inference_%A_%a.out" run_random_layer_ablation.sbatch \
  --root "$replay" "${runtime[@]}")
sbatch --dependency="afterok:$replay_job" --mail-user="$CLUSTER_NOTICE_EMAIL" \
  --output="$replay/logs/scoring_%j.out" score_random_layer_ablation.sbatch \
  --root "$replay" --tmalign "${TMALIGN:?}"
```

Each replay array task handles one domain, with 95 distinct masks and one
unablated prediction. Once scoring finishes, run
`python3 summarize_random_layer_ablation.py --root "$replay"`.
Pass `--corrected-predictions` if the corrected historical PDB directory is
accessible. The report otherwise uses the archived baseline template headers.
It holds on any parent mismatch, directional curve MAE above 0.03, or absolute
point difference above 0.10 using the released score normalization. Inspect
`replay_report.json` and `figures/replay_curves.pdf` before production. To accept a held replay, write
`replay_override.json` in the replay root with the decision, the reason and
`replay_report_sha256` (the report's SHA-256). The worker accepts only an
override that matches the current report.

```bash
production_job=$(sbatch --parsable --array=0-31%8 --mail-user="${CLUSTER_NOTICE_EMAIL:?}" \
  --output="$production/logs/inference_%A_%a.out" run_random_layer_ablation.sbatch \
  --root "$production" --replay-root "$replay" "${runtime[@]}")
sbatch --dependency="afterok:$production_job" --mail-user="$CLUSTER_NOTICE_EMAIL" \
  --output="$production/logs/scoring_%j.out" score_random_layer_ablation.sbatch \
  --root "$production" --tmalign "${TMALIGN:?}"
```

Each production task handles one domain across all five components. Passing
replay controls are reused. Both stages write a PDB and status per completed
prediction. Resubmit the affected array index to retry an interrupted job.
The worker checks saved provenance and logs every attempt. The historical
launchers allocated 32 GiB to one A100. A 90-minute production allocation
allows headroom for the 121 predictions in a long-domain task. The smoke
allocation is capped at ten minutes for five predictions.

After scoring, run `python3 summarize_random_layer_ablation.py --root "$production" --replay-root "$replay"`.
Input and output filenames are relative to each experiment root.

| Data | Output |
|---|---|
| Frozen inputs and runs | `metadata/cohort.csv`, `metadata/layer_masks.csv`, `metadata/run_manifest.json` |
| Per-prediction structures and provenance | `predictions/<run_id>/prediction.pdb`, `run_status.json`, inference attempt logs |
| Scores and binary provenance | `tables/tm_scores.csv`, `metadata/scoring_manifest.json` |
| Replay comparison and gate | `tables/replay_comparison.csv`, `replay_report.json`, `figures/replay_curves.{pdf,png}` |
| Production comparisons | `tables/paired_comparisons.csv`, `tables/curve_summary.csv`, `comparison_report.json` |
| Production figures | `figures/{tm_score_by_skipped_layers,tm_score_loss_by_skipped_layers,paired_differences,tm_score_by_category}.{pdf,png}` |

The cohort summary weights the four category means by 100, 99, 99, and 100.
The paired table aggregates four draws per protein. Bootstrap intervals
resample proteins within categories. The loss views use the same fresh
unablated control for random, FWD, and REV values. Retain prediction PDBs on
Delta and copy compact outputs to the same experiment slugs under
`delta_files/diagnostic_experiments/`.
