# Delta cluster guide

Use the live [NCSA Delta documentation](https://docs.ncsa.illinois.edu/systems/delta/en/latest/)
for current partitions, accounts, modules, limits, and filesystem availability.
This guide defines this repository's deployment and submission conventions.
[Current sources and status](../project_status.md) identifies the active results;
[datasets.md](../../datasets.md) defines the input pool and protein input paths.
For the current state of the project's Delta data after the November 2026
purge, see the [Delta data inventory](delta_data_inventory.md); it supersedes
older Delta path references in this guide.

## Agent access and permissions

Agents may connect to Delta, inspect files and manifests, read logs, and monitor
jobs without asking for permission. Use an authenticated Kerberos/Duo session.
Report authentication failures rather than assuming remote work is incomplete.

To use Codex's saved approvals, start Delta commands with `ssh -- delta` and invoke Globus directly as `~/.globus-cli-venv/bin/globus`.

Agents may make cluster changes needed for the user's task without asking,
including submitting or cancelling jobs, deploying or editing files, and
creating directories. Always ask the user's permission before deleting any
files on the cluster. Clearly report the exact cluster changes made in chat,
including affected paths and job IDs where applicable; documentation updates
do not substitute for this chat report. Keep login-node inspection lightweight;
analysis belongs in a Slurm job.

## Repository deployment layout on Delta

Source launchers are colocated with workflows under `scripts/cluster_scripts/`,
including `cross_validation/`, `generalized_model_ecod/`, `per_protein_scripts/`,
`gated_linear_probes/`, `diagnostics/`, and `xgboost_search/`.

Deploy cluster Python entrypoints, launchers, shared helpers, and configuration
files for active canonical workflows flat into
`/work/hdd/bfna/ikhire/openfold_interpretability_canonical/`. Repository source
subdirectories are for organization; do not reproduce them in the deployment.
Retain `regression_protocol_data/` for the frozen master split manifest.

```text
$HOME/
  openfold_interpretability_canonical/
    <entrypoints, launchers, helpers, configuration, workflow READMEs>
    regression_protocol_data/regression_master_split_v1.csv
  csv_files/
    regression_5fold_v1/             # legacy models and compact outputs
/work/hdd/bfna/ikhire/
  regression_5fold_v1/               # final, analysis-ready results and artifacts
    predicted_distances_5fold_v1/    # packed OOF distance exports
    tm_score_optimized_v1/          # optimized scoring outputs
  main_experiments/
    <experiment_name>/              # final results made after regression_5fold_v1 was frozen
  diagnostic_experiments/
    <experiment_name>/              # exploratory and diagnostic outputs
```

## CSV and result storage

The default Delta CSV output root is `/work/hdd/bfna/ikhire/`:

- `regression_5fold_v1/` holds final, analysis-ready regression results and their
  associated model artifacts, exports, and provenance. Derived analysis tables
  belong under `regression_5fold_v1/analysis/<analysis_name>/`.
- `main_experiments/<experiment_name>/` holds final, analysis-ready results
  produced after `regression_5fold_v1/` was published. That collection carries
  `collection_manifest.json`, and `canonical_storage.assert_writable` refuses any
  write under it, including `analysis/`. New main experiments therefore write here,
  one directory per experiment, for example `main_experiments/null_triangles_5fold_v1/`.
  Their local copies may still sit under `delta_files/regression_5fold_v1/analysis/`.
- `diagnostic_experiments/<experiment_name>/` holds exploratory runs and
  diagnostic experiments, with a separate directory per experiment.

New workflows must select the appropriate output directory explicitly.
For workflows that append `regression_5fold_v1/` to `CSV_ROOT`, use
`CSV_ROOT=/work/hdd/bfna/ikhire` for new final-result outputs. Diagnostics should
resolve their output directory under `diagnostic_experiments/`.

`$HOME/csv_files/` is the legacy root. Existing retained model inputs and compact
outputs may still live there; this convention does not migrate them. Older
launchers may still hard-code or default to that root, so verify their effective
paths before running. If a workflow uses `CSV_ROOT` for both inputs and outputs,
preserve the actual input paths and configure outputs separately when needed.
Pair tensors and predicted PDBs are at the locations in `datasets.md`. The ECOD
ones are under `/work/hdd/bfna/ikhire/thayes/ecod/`, restored from PACE after
the purge.

## Submission directory

Submit from the flat deployment directory so `SLURM_SUBMIT_DIR` resolves
colocated entrypoints and helpers:

```bash
cd /work/hdd/bfna/ikhire/openfold_interpretability_canonical
sbatch --mail-user="${CLUSTER_NOTICE_EMAIL:?Set CLUSTER_NOTICE_EMAIL}" <launcher>.sbatch
```

Export `CLUSTER_NOTICE_EMAIL` in your shell profile. The command aborts if it is
unset, and the option overrides any address still hard-coded in an older
launcher.

Copy each workflow README under a distinct name, such as
`predicted_distance_export_README.md`, so flat deployment does not overwrite
another workflow's instructions.

## Python environment

Launchers activate `~/protein_venv`, a plain virtual environment. Recreate it with
the versions the frozen producer recorded in its `run_manifest.json`:

```bash
module reset
module load python    # expect Python 3.13.5
python3 -m venv ~/protein_venv
source ~/protein_venv/bin/activate
pip install numpy==2.4.2 scipy==1.17.1 scikit-learn==1.8.0 biopython matplotlib pandas pytest
```

XGBoost workflows also need `xgboost==3.2.0`.

## Launcher requirements

- When creating, moving, or renaming a cluster Python entrypoint, verify every
  sbatch reference under `scripts/cluster_scripts/`.
- Request memory and walltime according to the [memory](suggested_sbatch_memory.md)
  and [walltime](suggested_sbatch_walltime.md) guides, with reasonable headroom.
- Save outputs after every completed layer or similarly meaningful unit so
  partial results survive timeouts.
- Log timestamps and elapsed times for every major stage and layer.
- Every new or modified sbatch file must include
  `#SBATCH --mail-type=BEGIN,END,FAIL` and must not hard-code `--mail-user`.
  Slurm does not expand variables in `#SBATCH` lines, so pass the recipient at
  submission from the user-defined `CLUSTER_NOTICE_EMAIL` environment variable,
  as shown under [Submission directory](#submission-directory).
- Resolve Python entrypoints with `SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}` and
  `srun python3 -u "$SCRIPT_DIR/<script>.py"`.

## Fivefold OOF regression deployment

Before running protocol-2.0 arrays, place these frozen metadata files under
`$CSV_ROOT/regression_5fold_v1/metadata/`:

- `regression_outer_folds_v1.csv`
- `per_protein_pair_folds_v1.csv`
- `fold_digests.json`

The master split stays under `regression_protocol_data/` beside the deployed
`regression_protocol.py`. The checked-in workers declare `scratch&work` filesystem
dependencies for `/work/hdd` inputs; verify current Delta requirements before
submission. See the [fivefold release runbook](../../scripts/cluster_scripts/cross_validation/README.md)
for the exact file inventory, task maps, aggregation, and replay commands.

Related runbooks: [distance export](../../scripts/cluster_scripts/predicted_distances/README.md),
[TM-score rescoring](../../scripts/cluster_scripts/tm_scores/README.md), and
[publication subgroup replay](../../scripts/cluster_scripts/publication_figures/README.md).

## Experiment READMEs and submission

Every new cluster experiment needs a short colocated `README.md` containing:

- Files to deploy, including shared helpers and required executable/configuration files.
- Exact input and output roots, including the Slurm log directory.
- Commands to submit the full arrays, their task mapping/concurrency, and any
  preparation, aggregation, or finalization dependencies.

When the user's task calls for submission, submit the full arrays with appropriate
concurrency caps. A separate one-task resource pilot is not required by default.
Use existing measurements or comparator-based estimates from the
[memory](suggested_sbatch_memory.md) and
[walltime](suggested_sbatch_walltime.md) guides; record successful
production measurements for subsequent runs. Independent arrays may be submitted
together. Dependent stages must wait for their prerequisites or use Slurm
`afterok` dependencies. Create required log directories only after authorization.

## Arrays and monitoring

`#SBATCH --array=0-47%4` creates 48 tasks, with at most four running at once.
`SLURM_ARRAY_TASK_ID` selects the task; log names should use `%A` for the array
job ID and `%a` for the task ID. Concurrency caps limit simultaneous memory,
CPU, and filesystem load; full-array submission does not mean unlimited concurrency.

Useful read-only commands, also covered in the live
[Delta running-jobs guide](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html):

```bash
squeue -u "$USER" -o "%.18i %.12P %.100j %.2t %.10M %R"
scontrol show job JOB_ID
sacct -j JOB_ID --format=JobID%24,JobName%35,State,Elapsed,Timelimit,MaxRSS
tail -n 40 /path/from/StdOut
```

`scontrol show job` reports stdout/stderr paths and pending reasons. Inspect
array tasks and relevant steps when reading `sacct`; process-reported peak RSS
is not interchangeable with allocation accounting.

## Layerwise ablation CSV source

The [full-domain scoring workflow](../../scripts/cluster_scripts/ablation_rescore/README.md)
published directly to `/work/hdd/bfna/ikhire/ablations/`. The copy helper
uses that directory, and the local mirror is under
`delta_files/ablation_full_domain_v1/`. The release
retains 554 source proteins, and regression-aligned plots select the
existing 552-protein cohort.

The historical source remains
`/work/hdd/bfna/ikhire/thayes/FINAL_RESULT_CSVS_TRI_END_FIX_PATCHED_FROM_OLD`,
with its original split and master tables in
`delta_files/layerwise_ablation_csvs/`. The copy helper supports an
explicit `LAYERWISE_ABLATION_SOURCE_DIR` and
`LAYERWISE_ABLATION_DEST_DIR`. The default copy destination uses a
separate name for the new release.

## Canonical migration handoff

The new flat runtime is deployed at
`/work/hdd/bfna/ikhire/openfold_interpretability_canonical/`;
`deployment_manifest.json` records Git revision, source mapping, hashes, and
Linux binary provenance. The HOME deployment remains preserved. Migration job
`23142906` timed out during permissions after full cutover and all 40,341
pre-publication checks. Recovery `23162599` passed all 40,343 revalidation
checks, then was cancelled at the user's request after 2h54m12s during
permission normalization. The user accepted the validated data and declined
remaining permission/access work. Owner reads are available; uniform group
access remains unconfirmed. Keep the existing incomplete completion statuses
and consult `_migration_v1/cancellation_23162599.json` in the shared results
root. Do not resume this work unless the user requests it.
Recovery logs are `canonical_resume_23162599.{out,err}` in the shared
deployment; previous runtime/inventory files remain under
`deployment_history/recovery_de3827c_20261024/` there. Preserve all copies.
See the [execution handoff](../plans/delta_canonical_results_migration_plan.md#execution-handoff--october-23-2026).

Mutating entrypoints refuse a collection with `collection_manifest.json`
before creating locks or tee logs. Reruns require explicit fresh roots.
The coefficient, gain/split importance, and TM-score-comparison derived bundles
remain repository-only. Their local analysis entrypoints accept `--input-root`
and `--output-root`; no local MDS exports or publication figures were migrated.
The full access-audit completion criteria remain unexecuted; do not claim
uniform shared access or automatically finalize the collection manifests.
