# Branch Analysis

## Session: 2026-12-04 — Geometric-consistency claims cut; stress controls to supplement

Ishan no longer treats the normalized-stress trend as separate evidence: the matched-error
controls of `smacof_error_decomposition_5fold_v1` (Gaussian and within-bin shuffled errors on
B10, 3 draws) follow the same layerwise trend (shared linear: control 0.23 at L0 → 0.13 at L24 →
0.14 at L30 → 0.09 at L47), while observed stress is below both controls for every protein at
every layer (≥99.9% of protein-layers for the other probes). `generate_shared_probe_paper_figures.py`
gained `stress_controls_panel` → `shared_probe_paper_v1/supplemental_figures/supp_figure_smacof_stress_controls_shared`
(observed per-protein lines and mean, control means; asserts observed matches the SMACOF table).
Overleaf commit `450f8aa`: geometric-consistency wording in intro, methods, results and discussion
marked red with purple replacements; the stress figure moved to a new supplement section
(`sec:stress-controls`, label `fig:supp-mds-stress` kept) adapted from the main_v4 triangle-null text.

Follow-up (2026-12-04): Overleaf `dbc10ac` — `\newtext` is now dark green (`newtextgreen`, RGB 0,128,0)
so new text is not confused with red cuts; the intro's "decodability follows a non-monotonic
trend" became "decodability increases stage-wise" (original deleted). AGENTS.md updated to green.

## Session: 2026-12-04 — SMACOF version of the ten-protein structure figure

The September structure grid (`shared_ols_mds_structures_visualized.png`) shows classical-MDS + Kabsch
reconstructions, but the paper's TM-scores now use SMACOF. Copied the shared-OLS SMACOF coordinate shards
for layers 0/10/20/30/40/47 from Delta (`smacof_error_decomposition_5fold_v1/layer_shards/`, observed
matrices, already Kabsch-aligned to OpenFold's final CA structure) into
`delta_files/shared_ols_smacof_pdb_exports/smacof_coordinates/`. New
`scripts/multi_protein/export_shared_ols_smacof_pdbs.py` writes CA-trace PDBs in the same format as the
classical export (reference atom records, deviation B-factors, CONECT) and checks every RMSD against the
decomposition table's `smacof_rmsd` (all 60 match). The PyMOL renderer and grid compositor take
`SHARED_OLS_RECONSTRUCTION=smacof` (default `mds` is unchanged); the SMACOF variant is not copied into
`overleaf/`. Rendered headless with the `pymol` conda env; output
`delta_files/shared_ols_smacof_pdb_exports/shared_ols_smacof_structures_visualized.png`.

Overleaf commit `f34c880`: `supplemental_v6.tex` `fig:mds-structures` now uses the SMACOF PNG (copied into
`supplemental_figures/`; the classical-MDS PNG stays for the v5 drafts). Caption changes are in `\newtext`:
"SMACOF-reconstructed", "reconstructed C$\alpha$ traces", and one sentence on the Kabsch/mirror-image superposition.

## Session: 2026-12-04 — Probe main figures show per-protein lines

User request: main-text Figures 7 (R2 / TM-score / spatial MAE) and 8 (stress) show a thin line per protein
and the protein mean, with no bootstrap band. `generate_shared_probe_paper_figures.py` now draws the shared
main figures from the committed per-protein tables (and asserts the plotted mean equals the summary mean);
supplement all-probe figures keep bootstrap bands. Axis truncation: R2 at -1 hides 15 values from 3 proteins;
the >=40 A MAE panel at 40 A hides 44 values from 1 protein. Overleaf commits `fac6fdf` (PDFs) and `ebc2b0b`
(captions).

## Session: 2026-12-04 — Paper reports only the shared linear probe

The user decided the main text reports only the shared linear probe; the other three probes go to the
supplement. `scripts/multi_protein/generate_shared_probe_paper_figures.py` redraws the R2, SMACOF
TM-score, normalized stress and spatial-MAE figures from the committed bootstrap summaries (no statistics
recomputed): shared-only main figures and all-probe supplement figures, under
`delta_files/publication_plots/shared_probe_paper_v1/`. Overleaf commit `b805dbf` swaps the main figures to
the `_shared` PDFs, adds `fig:supp-all-probes` to `supplemental_v6.tex`, removes per-probe qualifiers from
Results and Discussion, and adds one sentence that the other probes qualitatively match. Abstract and
intro probe sentences are rewritten in red for the user's review; other new text is purple (`\newtext`).
The paper clone's local `AGENTS.md` (git-excluded) now says to keep the user's wording and to color new text.

## Session: 2026-12-04 — main_v6 distance-probe methods tightened

Overleaf commit `c1d38a0` (`main_v6.tex`, Methods "Distance Probes and Geometric Consistency"): the user is
refocusing the paper on the shared linear probe, with the other three probes in the supplement. Typos fixed;
the probe is now stated as OLS with an intercept and training-fold feature standardization; the per-protein
probe is noted as evaluated on held-out pairs and XGBoost as nonlinear; "closely matched" became "showed the
same qualitative trends". The cohort paragraph is now one sentence (552 proteins, zero-recycle TM-score > 0.7
against the experimental structure) pointing to a new `\label{subsec:data}`. The cohort-representativeness
caveat was dropped because the Discussion covers limitations. Superseded commented-out probe paragraphs and
the stale `\ishan{}` note were deleted. Results still describe all four probes equally; that is left for later.

## Session: 2026-12-02 — Suspicious ECOD proteins

The ten TER-truncated ECOD references are discontinuous domains whose segments
OpenFold predicted as one fused chain. They and the unresolved 001312438 are
listed in [docs/analysis/suspicious_proteins.md](docs/analysis/suspicious_proteins.md).
The user decided to keep them and not rerun.

## Session: 2026-12-02 — Paper ablation figures from full-domain scores

`scripts/multi_protein/regenerate_paper_ablation_figures.py` reruns thayes's
legacy `vizfold-main` plotting scripts with only their paths changed. On the
historical CSVs it reproduces the paper's images up to font rasterization.
From `ablation_full_domain_v1/` it replaced the 65 JOINT and ECOD ablation
images referenced by `main_v6` and `supplemental_v6` (Overleaf `21dcd2c`).
The 554-protein cohort, filenames and styles are unchanged. CAMEO-only images
were left alone because CAMEO scores did not change. Unreferenced images in
those folders were also left alone; some came from older table versions.

## Session: 2026-12-02 — Standalone SMACOF stress main figure

`generate_smacof_tm_score_figures.py` now also writes
`main_figures/main_figure_04_smacof_stress.{pdf,png}` under
`delta_files/publication_plots/smacof_tm_score_v1/`, styled like the TM-score
main figure. The paper uses it in place of the two-panel geometry figure; the
top-three eigenvalue panel is no longer used. Other outputs are unchanged.

## Session: 2026-12-02 — Full-domain ablation rescoring

Added the CPU-only release workflow and audited all 554 references. Ten
ECOD references have internal TER truncation. The two regression-only
exclusions have expected missing X coordinates, checked separately.
Delta scoring uses checkpointed tables and a checksum-verified PACE
inventory. Job `24874787` published 36 validated CSVs directly under
`/work/hdd/bfna/ikhire/ablations/`. The checksum-verified mirror is
`delta_files/ablation_full_domain_v1/`, and the historical tables remain
available.

## Session: 2026-12-02 — Show per-protein spread in ablation lag panels

The two lag panels in each `mean_per_protein/` figure now draw every
protein's own Pearson r against lag as a thin line, with the mean in bold.
The top two panels, `cohort_mean/` and all three CSVs are unchanged. The
regeneration used `LAYERWISE_ABLATION_CSV_DIR=delta_files/layerwise_ablation_csvs`
to keep the 2026-12-01 inputs. The script now defaults to the full-domain scores,
which change every correlation.
Raw-curve r is tight for most ablations (lag-0 SD 0.06–0.18). MSA row attention
is the exception (SD 0.42) because its ablation gap is close to zero, so its r
mostly reflects noise. Change correlations spread ±0.1–0.2 around a mean near
zero. The Pair Transition peak at −6 (mean 0.31, SD 0.22) is positive for 91% of
proteins.

## Session: 2026-12-01 — Average within-protein ablation correlations

Moved the cohort-mean figures to `cohort_mean/` under
`delta_files/diagnostic_experiments/ablation_decodability_v1/`. Added
`mean_per_protein/` with seven PDF/PNG pairs and a lag table averaging
within-protein Pearson correlations with shared linear OOF R². The table records
one row per ablation and lag, with the mean and contributing protein counts for
both raw curves and successive changes.

## Session: 2026-12-01 — Standardize the ablation decodability figures

Generated PDF and PNG figures for all seven ablations using the shared linear
probe in `delta_files/diagnostic_experiments/ablation_decodability_v1/`.
The raw panels use a TM-score gap range of −1 to 1 and an R² range of 0 to 1.
The change and lag panels use common signed scales across the seven figures.
Added raw-curve cross-correlation above the layer-to-layer cross-correlation
and removed the layers 10–20 shading from all figures.

## Session: 2026-12-01 — Correlate cumulative ablations with decodability

Compared REV minus FWD ablation TM-score gaps for seven interventions with four
fivefold out-of-fold mean per-protein R² curves on the same 552 proteins.
Same-layer Pearson correlations, lags from −8 through +8, and the Pair Transition
figure are in `delta_files/diagnostic_experiments/ablation_decodability_v1/`.
For Pair Transition, correlations across curve values were 0.88–0.92 and
same-layer correlations of successive changes were 0.01–0.07. The change
correlations peaked with decodability leading the ablation gap by six layers.

## Session: 2026-11-09 — Null-triangle results (552 proteins)

Pilot `23689526_47`, array `23689609` and aggregation `23694765` completed; layer 6 hit a
transient zero-byte read (all 2,208 of its prediction files then verified) and was rerun as
`23694764`. Gates: 53,184 bit-identical comparisons, 105,984 paper-parity rows (worst
violation-fraction gap 2.4e-5), 556,416 Null B histogram checks, 0 failures. Max 5m12s and
3.13 GiB per layer, about 57 CPU-h in total; recorded in `docs/cluster/`. Tables copied
(sha256 verified) to `delta_files/regression_5fold_v1/analysis/null_triangles_5fold_v1/`,
and the analysis was run. Observed is below Nulls A and B at all layers for all probes, on
both metrics and under B5/B10/B20/B10×S6. The second-peak contrast survives in observed −
Null B for every probe. The K=3 Monte Carlo SE is about 2e-5, against bootstrap half-widths
of about 1e-3.

## Session: 2026-11-09 — Null-triangle experiment on the 552-protein cohort

The null-triangle experiment is now a main experiment, `null_triangles_5fold_v1`, in
`scripts/cluster_scripts/null_triangles/` (moved from `diagnostics/`). It covers 552
proteins (CAMEO + ECOD), Nulls A and B only, K=3, and scores every triangle, with all 37
vectors of a protein in one streaming pass. Null B also runs on B5, B20 and B10×S6 for
shared OLS. Delta outputs go to `/work/hdd/bfna/ikhire/main_experiments/null_triangles_5fold_v1/`,
because the published `regression_5fold_v1/` collection is write-protected. That is a new
root for final results, documented in `docs/cluster/README.md` and `AGENTS.md`. The local copy
is `delta_files/regression_5fold_v1/analysis/null_triangles_5fold_v1/`. The
parity table now covers all 552 proteins (`paper_triangle_parity_5fold_v1.csv.gz`). In
`cluster_regression_helpers.py`, `ECOD_PDB_ROOT` now points to the restored
`/work/hdd/bfna/ikhire/thayes/ecod/...` copy. `analyze_null_triangles.py` was rewritten to
make a main figure, two supplements and the diagnostics. The CAMEO outputs moved to
`delta_files/historical_outputs/null_triangles_cameo_v1/`. Estimated cost: about 85 CPU-h.
Not yet deployed or submitted.

## Session: 2026-11-08 — Null-triangle results (CAMEO)

All 48 layers of array `23656699` and aggregation `23656700` completed. Gates:
9,600 bit-identical comparisons, 29,568 paper-parity rows (worst violation-fraction gap
1.7e-5), 739,200 Null B histogram checks, 0 failures. Copied `tables/` to
`delta_files/diagnostic_experiments/null_triangles_cameo_v1/` (sha256 verified) and ran
`analyze_null_triangles.py`; figures are in `delta_files/diagnostic_plots/null_triangles_cameo_v1/`.
Observed is below Nulls A, B and C at every layer for all four probes, on both metrics and
on B10×S6. The gap narrows with depth. The second-peak contrast (L30–34 minus L20–22) is
positive in observed − Null B for every probe. Null B alone has a smaller second peak for
the shared and per-protein OLS probes and none for sequence-gated OLS or XGBoost.
`RESULTS.md` now also reports the second-peak contrast in Null B alone. At XGBoost layer 47,
Null A is above Null B; the residuals are heavy-tailed. Recorded measured walltime
(max 11:22) and memory (max 2.58 GiB) in `docs/cluster/`. No cluster files changed.

## Session: 2026-11-07 — Null models for triangle violations (CAMEO)

Added `scripts/cluster_scripts/diagnostics/null_triangles/` and the local
`scripts/multi_protein/null_triangles/analyze_null_triangles.py`. Nulls A
(Gaussian per B10 bin), B (residuals permuted within bin) and C (bin mean and
per-residue offsets kept, remainder permuted) run on the 154 CAMEO proteins, 4
probes, 48 layers, K=10, on a 1M-triple sample per protein. Observed is scored on
every triple. Also run: B and C on B10×seq-sep, and B5/B20 sensitivity for
shared OLS. The slim triangle reducer is gated bit-identical to
`compute_metric_rows` and within float32 tolerance of the paper's per-protein
values. Deployed flat to the canonical runtime; created
`/work/hdd/bfna/ikhire/diagnostic_experiments/null_triangles_cameo_v1/logs/`;
submitted array `23656699` and aggregation `23656700` (afterok).

## Session: 2026-11-07 — Catalogue Delta data and plan CAMEO copy

Surveyed the bekh and bfna allocations, found the root-owned six-month and
one-year purge lists, and sized candidate folders with read-only job
`23646162`. Wrote `docs/plans/cluster_data_preservation_plan.md` and the copy
script `scripts/cluster_scripts/data_rescue/copy_cameo.sbatch`. The script is
deployed to `/work/hdd/bfna/ikhire/cameo_copy/`. Created
`/work/hdd/bfna/ikhire/{storage_audit,cameo_copy/logs}/`. With the user's
go-ahead, job `23649985` copied tiers 1–3 (777.3 GiB, 293,280 files) to
`/work/hdd/bfna/ikhire/thayes/cameo/` and verified them with 0 mismatches.
Sources untouched; nothing deleted.

## Session: 2026-11-06/07 — Rescue of purged thayes data and Delta inventory

`/work/hdd/bfna/toDelete/thayes/` was purged during the session. Copied all
surviving contents to `/work/hdd/bfna/ikhire/thayes/` with parallel rsync
(scripts and logs under `/work/hdd/bfna/ikhire/`). ECOD pair representations
and alignments were already gone; 313/400 cohort experiment folders and
303/398 checksum-verified ECOD predicted PDBs survive. Verified that the
layerwise (git `sept-2-archive` and Delta) and global (Delta only) ablation
tables fully cover the paper's ablation figures. Findings and to-dos are in
`docs/cluster/delta_data_inventory.md`; the ECOD row in
`docs/project_status.md` now points there. No cluster files deleted.
Committed the full rescued `FINAL_RESULT_CSVS_TRI_END_FIX_PATCHED_FROM_OLD/`
(65 files, 47 MB, SHA-256 matched to Delta) as
`delta_files/layerwise_ablation_csvs/`, and repointed
`copy_layerwise_ablation_csvs.sh` to the rescued Delta copy.

## Session: 2026-11-03 — Correct ablation input and confirm retention scope

Fixed the ablation CSV copy helper's source to the accessible relocated
`/work/hdd/bfna/toDelete/thayes/FINAL_RESULT_CSVS_TRI_END_FIX_PATCHED_FROM_OLD/`
(singular `RESULT`) and updated current source documentation. Recorded that
possible OpenFold/ablation reruns and attention/triplet studies remain in the
preservation scope; older representation/autoencoder studies are not planned.
Historical directory-check errors remain intact. No data deletion authorized.
Updated the existing HOME-deployed copy helper at
`/u/ikhire/openfold_interpretability_canonical/copy_layerwise_ablation_csvs.sh`;
shell syntax passes and all 15 required source filenames pass presence/read
metadata checks. No CSVs copied or jobs submitted.

## Session: 2026-11-03 — Delta directory preservation inventory

Reviewed the path PDF, current code/runbooks and archived inference scripts;
saved a keep list and simple live `cd` checks under
`miscellaneous/required_paths_2026-11-03/`. Of 88 directories, 60 were accessible,
23 missing at the tested path, and five permission denied. Important ECOD
inputs and ablation tables survive under `/work/hdd/bfna/toDelete/thayes/`;
the old `/work/hdd/bfna/thayes/` paths fail. Stopped the preliminary bulk
audits (jobs `23484057`, `23484189`) when the user requested directory-only
checks; retained remote audit artifacts. No research data or permissions changed.
Moved the inventory into `miscellaneous/` at the user's request and added a
short missing-path list separating unresolved, relocated and permission-blocked
locations, with future-study retention candidates left undecided.

## Session: 2026-10-15 — Refresh canonical TM-scores and paper

Downloaded compact optimized geometry outputs and promoted only TM-score cells
and summary statistics into the four existing local result families. All 240
non-TM column checks passed; original non-TM summary rows were preserved.
Added repeatable validation/apply and targeted plotting commands, refreshed the
two reconstruction TM-score figures, and updated the active Overleaf draft and
supplement. All-probe thresholds moved from layers 11/22 to 9/18. Sixteen focused
tests pass; figure checksums and Overleaf copies match. LaTeX compilation was
unavailable locally. Detailed CSVs remain Git-ignored; Delta originals are intact.

## Session: 2026-10-15 — Compare optimized and saved TM-scores

Added a local comparison of the checksum-verified 105,984-row score ledger,
with model/layer summaries and PNG/PDF trajectories under
`delta_files/regression_5fold_v1/analysis/tm_score_optimization_comparison_v1/`.
Mean all-layer gains are +0.012–0.023; final-layer gains are +0.0026–0.0079.
The predictions and overall model ranking are unchanged; no confidence
intervals or hypothesis tests were produced.

## Session: 2026-10-15 — Replace the bulk TM-score audit with consolidation

At the user's request, cancelled audit `22923530` after 24 verified layers and
no validation errors. Added a separate consolidation entrypoint/launcher that
checks layer-table coverage, checksums, and provenance while preserving the
original scoring-code identity and all saved PDBs. Completion records the
skipped physical-file audit explicitly. All 24 tests pass, including identical
CSV output versus full finalization and rejection of inconsistent metadata.
Deployed and completed consolidation `22930940` in 1m43s; verified all 16 output
hashes, 105,984 rows in each root index, and four 26,496-row geometry tables.
Recorded the 1.56 GiB step MaxRSS and reduced future consolidation walltime
to the guide's ten-minute minimum; original scoring code/PDBs were preserved.

## Session: 2026-10-15 — Deploy and submit the PDB-enabled TM-score rerun

With user authorization, deployed checksum-verified scoring code from `511ab5b`,
cancelled blocked finalizer `22908534`, and cleared only the disposable scoring
output tree. Submitted full layer array `22923529` (`0-47%4`, 2 GiB / 2 hours)
and finalizer `22923530` (`afterok:22923529`, 2 GiB / 4.5 hours). The finalized
distance export and model inputs were preserved; four initial workers are
running without tracebacks. Verified checksums and C-alpha counts for 16 saved
reconstruction PDBs across those layers; full-run completion remains pending.

## Session: 2026-10-15 — Retain all TM-score reconstruction PDBs

Added winning TM-aligned C-alpha PDBs and checksum indexes to packed-distance
rescoring, with artifact-aware resume/repair and finalization. Fixed the
preparation-lock race responsible for 11 failed layers of `22908533`; raised
worker memory to 2 GiB from observed usage. Documented the clean rerun at the
existing output root; cluster deployment, cleanup, cancellation, and submission
await separate authorization. Validation: 74 tests passed (four existing
expected failures); eight native parity cases retained identical scores.

## Session: 2026-10-14 — Shorten agent instructions and colocate cluster references

Reduced `AGENTS.md` to 103 lines by moving launcher details into the cluster
guide and memory-sizing rules into the resource guide. Moved both SBATCH
resource guides to `docs/cluster/` and updated their references.

## Session: 2026-10-14 — Consolidate current documentation and archive old material

Added one current-source/status page, consolidated Delta guidance and agent
permissions, and made full-array submission the default without a resource
pilot. Archived completed plans, dated audits, and the old preprint bundle;
kept dataset and analysis-dependent paths unchanged. Clarified pending TM-score
rescoring and the saved figures' scoring method.

## Session: 2026-10-07 — Audit Delta storage dependencies

Added a source/PDF/archive audit with protected cohort input paths and conditional
cleanup candidates under `docs/analysis/delta_storage_audit_2026-10-07/`, plus a
read-only cluster file-size/header inventory tool. Identified repeated ablation
representation saves and older full-MSA/duplicate stores as leading candidates;
no Delta files were deleted or remotely measured.

## Session: 2026-10-05 — Match paired triangle main figures

Saved the triangle trajectory and decodability panels on equal canvases and
kept one shared model/marker legend in the trajectory panel. Updated hashes.

## Session: 2026-10-05 — Consolidate main-figure legend

Increased the gap between the spatial-MAE x label and its model key, removed
duplicate legends from the main R2 and TM-score plots, and refreshed hashes.

## Session: 2026-10-05 — Share labels across individual-protein figures

Extended the shared x/y labels to the TM-score and two triangle-metric
individual-protein grids, and refreshed their PDF/PNG manifest hashes.

## Session: 2026-10-05 — Share individual-R2 axis labels

Regenerated the four-panel individual-protein R2 figure with one x label and
one y label for the grid, and refreshed its manifest hashes.

## Session: 2026-10-05 — Share sequence-separation MAE axes

Regenerated the six-panel sequence-separation MAE supplement with one shared
axis label, consistent 0–7 Å y limits, and refreshed figure hashes.

## Session: 2026-10-05 — Separate triangle-grid labels from ticks

Replaced hard-coded y-label coordinates in the stratified triangle grids with
label padding and regenerated the RMS-size, area, relative-slack, and
largest-angle figures with refreshed manifest hashes.

## Session: 2026-10-05 — Set manuscript TM-score axis to 0–1

Regenerated main Figure 3 from its saved fivefold summary with a fixed 0–1
TM-score axis and refreshed its PDF/PNG manifest hashes.

## Session: 2026-09-03 — Enlarge manuscript figure typography

Increased tick and regression-model label sizes across the September 2 main
and supplemental publication figures, with additional manuscript-scale sizing
for half-width diagnostics and dense multi-panel supplements. A follow-up pass
reduced the main spatial-MAE grid's axis typography and separated the two row
labels in the dense triangle grids.

## Session: 2026-09-02 — Align layerwise ablations with the 552-protein cohort

Filtered the six selected forward/reverse ablation trajectories to the frozen
552-protein regression cohort and added twin-axis comparisons with protein-equal
R2 and normalized triangle-violation means for all four protocol-2.0 probes.

## Session: 2026-09-02 — Enlarge September 2 main-figure typography

Increased main-figure titles, axis labels, tick numbers, legends, and numeric
annotations by 50% in the September 2 publication generator while preserving
the original supplemental-figure typography and analytical content.

## Session: 2026-09-02 — Generate fivefold-only publication figure bundle

Added a September 2 publication generator and 27-pair PDF/PNG bundle derived
exclusively from protocol-2.0 `regression_5fold_v1` inputs. The figures use
protein-equal R2, TM-score, spatial/sequence subgroup MAE, and triangle metrics
with paired-protein 95% bootstrap intervals; add globally search-adjusted
peak/trough annotations, joint decodability-consistency intervals, focused
triangle supplements, and model-separated individual-protein views; and retain
pooled MAE only as a reconciliation diagnostic. Added source tables,
input/output hashes, strict cohort/path/inventory checks, and synthetic tests.

## Session: 2026-09-01 — Plan fivefold OOF triangle-subgroup refactor

Replaced the historical 111-protein triangle-subgroup plan with a versioned
protocol-2.0 replay plan over all 552 proteins. The plan assembles one complete
OOF distance matrix per protein before triangle calculations and adds a
per-protein diagnostic that stratifies triangles by whether their edges come
from one, two, or three pair-fold models, with exact schemas, row counts,
reproduction checks, and measured-resource follow-up requirements.

## Session: 2026-08-31 — Restore the full MDS diagnostic figure

Restored main Figure 4 as a three-panel comparison of top-three positive
eigenvalue fraction, negative eigenvalue mass, and normalized 3D reconstruction
stress for all five models.

## Session: 2026-08-30 — Add layerwise MDS stress

Added normalized 3D distance-reconstruction stress to the main MDS diagnostic,
using the same five models, 48 layers, and locked 111-protein test population as
the two eigenvalue-fraction panels.

## Session: 2026-08-30 — Add MDS eigenvalue-fraction comparison

Expanded main Figure 4 into a two-panel, five-model comparison of the top-three
positive eigenvalue fraction and the negative-to-positive eigenvalue mass
fraction across all 48 Evoformer layers.

## Session: 2026-08-27 — Plan pair-representation triangle dominance

Added a no-training CAMEO pilot plan for four directional/absolute pair-channel
triangle transformations across all 48 layers. It freezes 20,000 uniformly
sampled residue triples per protein, L1-normalized clipped and signed margins,
protein-equal and channel-level summaries, compact auditable outputs, and a
production run without a separate timing-calibration job.

## Session: 2026-08-26 — Normalize decodability-consistency phase grids

Added five 2×4 phase grids that compare per-model min–max-normalized R² with
triangle violation fraction and normalized mean triangle violation across the
four focused subgroup probe families and reference-geometry category systems.

## Session: 2026-08-25 — Focus triangle-subgroup main figures

Added a five-figure focused main set retaining only violation fraction and
normalized mean triangle violation. The four subgroup figures use model
columns, metric rows, category trajectories within panels, and shared row-wise
y-axes so subgroup levels can be compared without rescaling.

## Session: 2026-08-25 — Plot all triangle-violation subgroups

Expanded the local triangle-subgroup analyzer into a source-validated figure
suite under `delta_files/analysis/triangle_violation_subgroups/`. It now plots
all 7 category systems, 21 labels, 13 absolute/relative metrics, 4 probe
families, and 48 layers, plus length-quintile and continuous length-effect
diagnostics. Added compact derived tables, source/artifact hashes, and a
generated results narrative with evaluation-scope caveats.

## Session: 2026-08-25 — Implement triangle-violation subgroup replay

Added reference preparation, checkpointed 48-layer four-probe replay, strict
aggregation, artifact/Figure-5 validation, protein-length analyses, synthetic
geometry tests, and local PDF generation for exact RMS, angle, slack, and area
triangle subgroups. The workflow only evaluates all edges, retains individual
protein rows, and performs no bootstrap resampling. Its Delta replay resolves
the per-protein artifacts from their producer-native
`$CSV_ROOT/per_protein_base256_combined` directory.

## Session: 2026-08-24 — Expand decodability-versus-error phase plots

Added reproducible Figure-8-style phase trajectories for all canonical exact-
triangle metrics, conditional violation severity, and MAE in all five true
spatial-distance bins. Kept the 14 PNG/PDF figure pairs in a dedicated paper-
figure subdirectory and saved their exact points, transition directions,
source-digested manifest, evaluation caveats, and concise interpretation. The
transition diagnostic remains tabular only; it is not overlaid on the plots.

## Session: 2026-08-24 — Triangle-violation subgroup analysis plan

Added a four-model, 48-layer frozen-replay plan for exact triangle violations
stratified by reference RMS size, angle, area, and relative slack. Defined
scale-normalized severity metrics, exact output schemas, and protein-length
composition, stratification, adjustment, and weighting checks.

## Session: 2026-08-18 — Interpret generated main paper figures

Added a concise results narrative for generated main Figures 1--9 and 11--18,
covering the five probe variants, evaluation-scope caveats, figure-specific
findings, and the combined scientific interpretation.

## Session: 2026-08-18 — Generate paper figure catalog items 1–9 and 11–18

Added a reproducible local workflow that derives the catalog tables and writes
PNG/PDF main-paper figures for items 1–9 and 11–18 from the five canonical
probe families. Consolidated triangle catalog items 5 and 6 into one six-panel
figure covering total violation fraction, conditional and maximum magnitude,
and the 0–5, 5–10, and 10+ Å violation fractions. Added source-digested figure
provenance, paired-protein uncertainty summaries, AA-pair timing/gain tables,
and ECOD category, architecture, and protein-length analyses.

## Session: 2026-08-18 — Paper figure catalog plan

Added a content-first plan for 20 separately numbered main figures and 30
supplemental figures covering model comparisons, geometry consistency,
sequence separation, all 210 amino-acid pairs, ECOD categories, protein-length
effects, and secondary-structure emergence. The plan distinguishes ready,
local-derived, running, and new-computation figures and defines their intended
analysis outputs.

## Session: 2026-08-18 — Canonical shared-OLS coefficient replay

Added a non-fitting 48-layer Delta workflow that replays the historical
`general_base256_combined` raw coefficients into canonical regression,
subgroup, geometry, provenance, status, runtime, and model-artifact outputs.
The workflow uses validated layer shards and strict aggregation while retaining
explicit historical split, precision, and unavailable-conditioning caveats.

## Session: 2026-08-13 — Secondary-structure emergence diagnostic

Added a staged DSSP/calibration, six-layer replay array, and consolidation
workflow for held-out helix and beta-sheet emergence, stability, and stratified
distance accuracy using saved `general_base256_combined` coefficients.

## Session: 2026-08-13 — DSSP final-PDB smoke test

Added a one-protein Delta DSSP smoke test that exports raw DSSP, residue and
secondary-structure segment tables, plus coordinate-based CYS SG--SG candidates.
Its temporary PDB preparation now removes OpenFold metadata records that
mkdssp rejects, and the shared annotation pipeline applies the same fix.

## Session: 2026-08-13 — Matched-R² geometry null

Added a checkpointed Delta diagnostic that perturbs final-PDB distances to each
probe's saved held-out R², reruns MDS, and compares observed geometry with an IID
matched-error null without refitting probes.

Restricted it to layers 0/10/20/30/40/47 and made the launcher a concurrency-safe
six-task Slurm array with one checkpointed layer per task.

Made this diagnostic and the DSSP smoke test safe when copied into a flat Delta
working directory instead of retaining their repository-relative nesting.

## Session: 2026-08-07 — ECOD category probe analysis

Added a local ECOD category analysis for shared/per-protein base256 trajectories,
coefficient cosine clustering, permutation testing, and length-adjusted effects.

## Session: 2026-08-07 — CAMEO-50 pair-interaction annotation prototype

Added Delta DSSP setup/job scripts and a restart-safe structural annotation
pipeline for salt bridges, DSSP backbone/beta interactions, and hydrophobic cores.

## Session: 2026-07-27 — Add ECOD input copy utility

Added a Delta-ready script to copy the first 100 ECOD `.a3m` files and layer-47
predicted PDBs into `$HOME/csv_files`, plus a matching sbatch launcher that
activates `~/protein_venv`.

## Session: 2026-07-03 — Rename generalized exact triangle replay

Renamed the generalized base256 exact-triangle replay script/sbatch from
`sample_triangle_violations` to `exact_triangle_violations`.

## Session: 2026-06-19 — Reconcile per-protein geometry CSVs to exact triangle metrics

Added `combine_per_protein_exact_triangle_metrics.py` (merges the 48 per-protein
exact-triangle shards into `exact_triangle_metrics.csv` + `layer_batches/`) and
`reconcile_per_protein_base256_combined_triangle_metrics.py` (per-protein analogue
of the general reconcile; no split, summary grouped by layer). Rewrote
`per_protein_base256_combined/{geometry_metrics,geometry_summary}.csv` to the 7
exact triangle fields. Updated `analyze_delta_per_protein_base256_combined.py`
(new schema + severity-bin triangle plot + corrected report). Verified
`per_protein_base256_common.py` already emits the 7-field schema for future runs
and the shard aggregator is header-agnostic.

## Session: 2026-06-19 — Reconcile combined geometry CSVs to exact triangle metrics

Added `reconcile_general_base256_combined_triangle_metrics.py`: rewrites
`general_base256_combined/geometry_metrics.csv` and `geometry_summary.csv`,
dropping the old min-indirect-path triangle columns and substituting the 7 exact
per-triangle fields from `exact_triangle_metrics.csv` (summary mean/std, ddof=0).
Non-triangle columns preserved exactly. Updated
`analyze_delta_general_base256_combined.py` for the new schema: enriched triangle
plot with severity bins (0-5/5-10/10+ A) and corrected report description.

## Session: 2026-06-19 — Per-protein exact triangle replay

Added `per_protein_base256_exact_triangle_violations.py` (+ sbatch) under
`per_protein_scripts/`: per-protein port of the generalized exact-triangle replay.
Reads each protein's own coefficients from the per-protein layer-window shards
(48-task layer array, one shard per layer), reconstructs pred_dist, writes
triangle-only metrics per protein to `exact_triangle_metrics/`.

## Session: 2026-06-19 — Add project orientation summary

- Added `analysis_summaries/project_orientation_summary.md`: high-level map of
  the project, the two focus directories (`general_base256_combined`,
  `per_protein_base256_combined`), the exact-triangle thread, and repo
  conventions.

## Session: 2026-06-18 — Add exact triangle local analysis

- Added a local exact-triangle helper to merge layer shards, validate the new
  triangle bins, and plot layer-wise violation proportions/magnitudes.

## Session: 2026-06-18 — Add Slurm array reference note

- Added a concise local note for when to use Delta refs vs upstream Slurm docs
  and how Slurm array task IDs/concurrency behave.

## Session: 2026-06-18 — Exact triangle metric replay

- Reworked the generalized base256 triangle replay into a 48-task layer array
  that writes exact per-protein triangle metric shards for all 552 proteins.

## Session: 2026-06-16 — Sample held-out triangle violations

- Added a Delta replay job that samples 2,000 held-out/test triangles per
  protein for layers 0,10,20,30,40,47 using saved `general_base256_combined`
  raw coefficients.

## Session: 2026-06-16 — Analyze per-protein combined base256 outputs

- Added per-protein combined base256 plots and comparison against
  `general_base256_combined`.

## Session: 2026-06-16 — Analyze generalized combined base256 outputs

- Added a local analyzer for `general_base256_combined` plots, coefficient
  cosine heatmap, geometry trends, and baseline comparison.

## Session: 2026-06-16 — Split per-protein base256 layers

Added Delta per-protein base256 shards for layers 0-9, 10-19, 20-29, 30-39,
and 40-47.

## Session: 2026-06-12 — Add per-protein combined base256 regression

Added a Delta layer-47 per-protein base256 regression workflow for the combined
CAMEO+ECOD manifest, including per-model coefficients and geometry metrics.
Fixed its sbatch launcher to resolve the Python entrypoint from
`SLURM_SUBMIT_DIR` instead of Slurm's spool copy.

## Session: 2026-06-12 — Document combined CAMEO and ECOD dataset

Added `datasets.md` with TM-score > 0.7 CAMEO/ECOD counts, Delta input paths,
and protein IDs; updated AGENTS.md to treat them as one combined analysis pool.
Set the default Delta CSV output directory to `$HOME/csv_files`.
Added a combined CAMEO+ECOD generalized train/test layer-47 base256 cluster job.
Added combined base256 wrappers for layer ranges 0-23 and 24-47.

## Session: 2026-06-03 — Add next-layer delta analysis plots

Added a local analyzer for the 7b3a_A next-layer distance-delta outputs that
plots held-out R2, train/test gaps, and context gain over the center-pair probe.

## Session: 2026-06-03 — Add baseline256 layer-47 copy_X k-fold diagnostic

Added a Delta-ready baseline256 layer-47 diagnostic that compares
`LinearRegression(copy_X=False)` against `copy_X=True` under the shared strict
size-stratified 5-fold pipeline.
Kept the diagnostic sbatch launcher aligned with the existing diagnostics
convention: submit from the script directory.

## Session: 2026-06-02 — Add next-layer distance-delta diagnostic

Added a Delta-ready 7b3a_A ridge probe for layer-to-layer decoded distance
changes with k=5/10/20 final-PDB context features.
Fixed two stale miscellaneous ICE sbatch Python targets found during sbatch
reference verification.

## Session: 2026-05-02 — Add Variant A MDS publication diagnostics

Extended publication summary stats with avg-symmetric stress, negative
prediction, and MDS eigenvalue diagnostics.
Moved the generated MDS geometry writeup into a separate publication markdown.

## Session: 2026-05-02 — Add Chimera publication grid

Added a fixed-config Chimera montage composer for the 10 rendered proteins,
writing SM/L10/L15/L22/L47 PNG and PDF grids.

## Session: 2026-05-02 — Add publication summary stats

Added `delta_files/publication_plots/summarize_publication_statistics.py` and
generated compact R2/TM-score summary tables/report for the two figure variants.

## Session: 2026-05-02 — Add original/full 7b3a PyMOL renderer

Added a fixed-view 7b3a renderer for the green original full model and selected
red reconstructed CA layers without B-factor coloring.
Scoped CA-trace settings to reconstructed layers and restored moderate ray
shadows so the full original uses normal secondary-structure cartoon.
Slightly darkened the fixed green/red PyMOL colors and disabled auto-zoom during
the renderer.
Enabled mild depth fading for ray renders so rear cartoon/trace elements fade
toward the white background.
Added per-render clipping reset and forced orthoscopic view to prevent accidental
PyMOL scroll/slab settings from cutting structures out of PNGs.
Reduced the clipping buffer to preserve visible depth fading while still
resetting bad scroll/slab state.
Switched fading from PyMOL fog to deterministic camera-depth residue colors so
the fade survives clipping resets.

## Session: 2026-04-30 — Add PyMOL CA B-factor renderer

Added `chimera_files/render_ca_bfactor_layers.py` to batch-render saved-view
CA traces colored by B-factor bins for the first three reconstructed proteins.
Updated it to find the repo root reliably from PyMOL sessions.
Temporarily narrowed rendering to `7b3a_A` reference plus layer 47 for PyMOL
debugging.
Changed test rendering to create the 7b3a view from the reference and ray-trace
CA tube/stick output to debug blank PyMOL PNGs.
Switched the 7b3a test renderer back to recalling the saved `7b3a_A_view`.
Removed stick overlay artifacts and disabled ray tracing for cleaner PyMOL PNGs.
Changed all-layer 7b3a batch rendering to ray PNGs with shadows disabled.

## Session: 2026-04-26 — Add fold-4 coefficient replay MDS export for first five proteins

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/cluster_scripts/diagnostics/diagnostic_general_base256_avg_symmetric_montage10_mds_replay.py`
- `scripts/cluster_scripts/diagnostics/diagnostic_general_base256_avg_symmetric_montage10_mds_replay.sbatch`

### Why
Adds a Delta-ready replay job that reuses saved baseline256 fold-4
coefficients to reconstruct all-layer MDS coordinates and ChimeraX-friendly
PDB exports for the first five proteins without rerunning regression.

## Session: 2026-04-29 — Retarget replay exporter to avg-symmetric montage proteins

### What changed
Updated:
- `branch-analysis.md`
- `scripts/cluster_scripts/diagnostics/diagnostic_general_base256_avg_symmetric_montage10_mds_replay.py`
- `scripts/cluster_scripts/diagnostics/diagnostic_general_base256_avg_symmetric_montage10_mds_replay.sbatch`

### Why
Repoints the replay job to `general_base256_avg_symmetric` coefficients and a
fixed 10-protein montage set, with avg-symmetric feature replay and renamed
output paths that reflect the new model source.

## Session: 2026-04-29 — Add constrained MDS replay variants

Updated the avg-symmetric montage replay script to also export seq1-clipped and
global-floor-plus-seq1-clipped MDS PDBs, metrics, and coordinate rows.

## Session: 2026-04-26 — Add MDS coordinate PDB exporter

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/export_mds_coords_to_pdb.py`

### Why
Adds a small local utility that converts reconstructed MDS coordinate CSVs into
CA-trace PDBs for PyMOL overlays.

## Session: 2026-04-14 — Add baseline256 segment coefficient evolution analysis

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/regression/analyze_delta_baseline256_kfold_segment_coefficients.py`

### Why
Adds a fold-4 post-processing script that reuses the saved K=3 layer
segmentation to summarize coefficient channels by segment and write
interpretation-focused CSVs plus plots.

## Session: 2026-03-26 — Add generalized avg-symmetric axial train/test shard for layers 00-04

### What changed
Updated:
- `branch-analysis.md`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`

Added:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_00_04.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_00_04.sbatch`

### Why
Adds a memory-conscious generalized train/test variant that uses the symmetric
average center pair plus four symmetric-average axial neighbors, restricted to
layers 0-4 with the usual per-layer checkpointing and logging.

## Session: 2026-03-26 — Simplify cluster guidance to Delta only

### What changed
Updated:
- `AGENTS.md`
- `.claude/CLAUDE.md`
- `branch-analysis.md`

### Why
Removed obsolete ICE guidance and added cluster-script rules for per-layer output checkpointing and detailed stdout time logging.

## Session: 2026-03-26 — Add dedicated generalized-model train/test regressions for diagonal and average-symmetric variants

### What changed
Updated:
- `branch-analysis.md`

Added one shared helper:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`

Added two train/test Python launchers:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_plus_diagonal_train_test.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_train_test.py`

Added two matching Delta sbatch files:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_plus_diagonal_train_test.sbatch`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_train_test.sbatch`

### Why
You wanted a permanent generalized-model train/test workflow that stays separate
from the strict K-fold suite, preserves the same regression/geometry outputs,
and supports new feature variants without having to retrofit the existing
K-fold helper into a dual-mode script.

### Key design decisions
- Copied the generalized-model K-fold helper structure into a standalone
  train/test helper instead of importing the K-fold runner, so future split
  changes cannot accidentally alter the K-fold behavior.
- Switched the outer split policy to one deterministic protein-level
  `StratifiedShuffleSplit` with:
  - `test_size=0.2`
  - `random_state=42`
  - strict failure when all five size bins cannot be represented in both train
    and test
- Renamed fold-oriented outputs to split-oriented outputs and replaced `fold`
  metadata with `split_id=0` while keeping the same coefficient, per-protein,
  and geometry statistics.
- Kept checkpoint flushing after every completed layer and timestamped progress
  messages throughout, so partial outputs survive timeouts or cluster failures.
- Added exactly the two requested feature variants:
  - directional `(i,j)+(j,i)` plus long diagonals `(i,i)+(j,j)` -> 512 features
  - memory-conscious symmetric average of `(i,j)` and `(j,i)` -> 128 features
- Used Delta sbatch settings tailored to the expected memory/runtime footprint:
  - diagonal variant: `8` CPUs, `128g`, `12:00:00`
  - avg-symmetric variant: `4` CPUs, `64g`, `10:00:00`
  - shared output root: `$HOME/general_train_test_split_csv_files`
- Follow-up performance tuning for the train/test helper:
  - switched the hot layer-cache path from `np.load(..., mmap_mode="r")` back
    to plain `np.load(...)` to match the older fast cluster scripts and avoid
    repeated random-access page faults during advanced indexing
  - rewrote diagonal/symmetric feature assembly to fill one preallocated output
    array directly instead of building intermediate concatenation pieces
  - added layer-level timing breakdowns for regression, geometry, and
    checkpoint writing so slow future runs are easier to diagnose from logs

## Session: 2026-03-25 — Add local aggregate analysis for baseline256 generalized-model outputs

### What changed
Updated:
- `branch-analysis.md`

Added one local analysis script:
- `scripts/multi_protein/regression/analyze_delta_baseline256_aggregate.py`

Generated aggregate-analysis outputs under:
- `delta_files/baseline256/analysis/`

### Why
The merged `delta_files/baseline256/` CSVs now cover all 48 layers of the
generalized baseline256 run, and you wanted a fixed local post-processing pass
that turns those aggregates into reusable summary statistics, cross-fold
coefficient stability measures, a Markdown report, and a small set of plots
without adding any new CLI surface.

### Key design decisions
- Kept the workflow repo-relative and non-interactive:
  - no CLI arguments
  - fixed input directory `delta_files/baseline256/`
  - fixed output directory `delta_files/baseline256/analysis/`
- Used the merged aggregate CSVs directly rather than recomputing any regression
  fits, with only lightweight validation for required columns, full layer/fold
  coverage, coefficient-vector completeness, and duplicate plotting keys.
- Defined protein-level R² trajectories as the mean of each protein's five
  fold-specific `per_protein_r2` values at a given layer, after combining train
  and test membership into one row per `(fold, layer, protein)` because each
  protein appears exactly once per fold.
- Restricted every cosine analysis to raw-scale coefficients with the intercept
  removed:
  - same-layer pairwise cosine similarity across the five folds
  - 48x48 layer-by-layer cosine matrix for fold 4
- Wrote both human-readable and machine-readable outputs:
  - Markdown report
  - summary statistics CSV
  - same-layer fold-cosine CSV
  - last-fold layer-cosine matrix CSV
  - three PNG plots covering layer trajectories, fold-4 layer similarity, and
    layer-47 size trends

## Session: 2026-03-25 — Add temporary single-split layer shards under temp_files

### What changed
Updated:
- `branch-analysis.md`

Added one temporary shared helper:
- `scripts/cluster_scripts/temp_files/context_feature_train_test_common.py`

Added ten temporary baseline256 train/test shard launchers plus ten matching
sbatch files under `scripts/cluster_scripts/temp_files/`.

Added ten temporary baseline256-plus-axial train/test shard launchers plus ten
matching sbatch files under `scripts/cluster_scripts/temp_files/`.

### Why
The strict 5-fold generalized-model jobs were still too slow and too variable to
be practical on the current Delta resource budget. You wanted an isolated
temporary fallback that keeps the same generalized feature construction and
geometry/statistics flow, but drops the 5-fold outer loop in favor of one
deterministic train/test protein split and still shards the work by 5-layer
windows.

### Key design decisions
- Kept the temporary path entirely inside `scripts/cluster_scripts/temp_files/`
  so the main generalized-model helper and launchers remain untouched.
- Reused the stable generalized-model numeric and feature-cache helpers from
  `context_feature_kfold_common.py` instead of copying the full regression
  stack again.
- Borrowed the deterministic size-stratified-when-feasible 80/20 split policy
  from `diagnostic_context_feature_sweep_regression.py`.
- Wrote temporary outputs under
  `CSV_ROOT/temp_context_feature_train_test/<variant_name>/` so they cannot
  collide with the main k-fold artifacts while still staying under the same
  configured root.
- Used single-split CSV schemas that mirror the generalized outputs but drop the
  `fold` column:
  - `split_summary`
  - `per_protein`
  - `coefficients`
  - `split_assignments`
  - `geometry_metrics`
  - `geometry_summary`
- Kept geometry on both train and test proteins for every requested layer,
  since there is no longer a “last fold” concept.
- Sized the temporary shard jobs to the current cluster preference:
  - baseline256 shards: `8` CPUs, `64g`, `03:00:00`
  - baseline256_plus_axial shards: `8` CPUs, `128g`, `03:00:00`

## Session: 2026-03-25 — Retune all split-layer generalized-model sbatch jobs to 8 CPUs / 3 hours

### What changed
Updated:
- `branch-analysis.md`
- all baseline256 split-layer sbatch files in `scripts/cluster_scripts/generalized_model/`
- all baseline256-plus-axial split-layer sbatch files in
  `scripts/cluster_scripts/generalized_model/splitting_layers/`

### Why
Early Delta runs showed large wall-clock variability across layer shards, with
some split jobs spending far longer than expected inside the first fold. You
wanted every layer-split sbatch launcher moved to a consistent `8` CPUs and
`03:00:00` walltime to give the runs more headroom while keeping the split-job
shape unchanged.

### Key design decisions
- Updated only the split-layer sbatch launchers; the full-range generalized
  sbatch files were left alone.
- Standardized both split families on the same CPU count (`8`) and the same
  walltime (`03:00:00`) so comparisons across baseline and axial shards stay
  simpler.
- Left each split family's memory request unchanged:
  - baseline256 split jobs stay at `64g`
  - baseline256-plus-axial split jobs stay at `128g`

## Session: 2026-03-25 — Add layer-split baseline256-plus-axial launchers under splitting_layers

### What changed
Updated:
- `branch-analysis.md`

Added ten baseline256-plus-axial Python launchers under:
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_00_04.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_05_09.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_10_14.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_15_19.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_20_24.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_25_29.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_30_34.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_35_39.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_40_44.py`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_45_47.py`

Added ten matching Delta sbatch files under:
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_00_04.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_05_09.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_10_14.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_15_19.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_20_24.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_25_29.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_30_34.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_35_39.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_40_44.sbatch`
- `scripts/cluster_scripts/generalized_model/splitting_layers/context_feature_kfold_baseline256_plus_axial_layers_45_47.sbatch`

### Why
The full `baseline256_plus_axial` generalized-model run is even heavier than the
plain baseline split, so you wanted the same layer-window sharding pattern for
the axial variant while keeping the new files isolated inside
`generalized_model/splitting_layers/`.

### Key design decisions
- Reused the shared layer-window and filename-suffix support already added to
  `context_feature_kfold_common.py`, so the new axial shards keep the exact same
  regression logic, fold construction, geometry path, and output schemas as the
  existing full-range launcher.
- Left the original full-range `context_feature_kfold_baseline256_plus_axial.py`
  and `.sbatch` files untouched as a fallback.
- Matched the baseline split output convention:
  - write to `CSV_ROOT/baseline256_plus_axial/`
  - keep `variant=baseline256_plus_axial`
  - encode layer windows only in filenames such as `fold_summary_0-4.csv`
  - `coefficients_25-29.csv`, and `summary_45-47.txt`, which keeps later CSV
    merging simple while avoiding extra output-directory branching.
- Placed the new files in `generalized_model/splitting_layers/`, so each shard
  wrapper adds the parent `generalized_model` directory to `sys.path` before
  importing `context_feature_kfold_common`.
- Sized each axial shard job more generously than the plain baseline shards:
  `8` CPUs, `128g`, and `02:00:00`.

## Session: 2026-03-25 — Split generalized baseline256 Delta job into layer-window launchers

### What changed
Updated:
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_common.py`
- `branch-analysis.md`

Added ten baseline-only Python launchers:
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_00_04.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_05_09.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_10_14.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_15_19.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_20_24.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_25_29.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_30_34.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_35_39.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_40_44.py`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_45_47.py`

Added ten matching Delta sbatch files:
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_00_04.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_05_09.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_10_14.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_15_19.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_20_24.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_25_29.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_30_34.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_35_39.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_40_44.sbatch`
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_baseline256_layers_45_47.sbatch`

### Why
The full 48-layer `baseline256` generalized-model job is too slow for one Delta
submission window. You wanted that same regression procedure split into smaller
layer-wise jobs so each run can finish in about two hours, produce mergeable CSV
artifacts, and preserve the current output conventions closely enough for later
aggregation on your local machine.

### Key design decisions
- Kept the existing unsplit `context_feature_kfold_baseline256.py` launcher as a
  fallback and added layer-window launchers alongside it, so the full job path
  remains available.
- Added optional `layer_indices` and `output_filename_suffix` plumbing to the
  shared generalized runner rather than copying the regression logic into ten
  near-duplicate scripts.
- Kept split outputs under the existing `CSV_ROOT/<variant_name>/` directory and
  encoded the layer window in filenames only, e.g. `fold_summary_0-4.csv`,
  `coefficients_25-29.csv`, and `summary_45-47.txt`, which keeps later CSV
  merging simple while avoiding extra output-directory branching.
- Preserved the `variant` field as `baseline256` in every split artifact so the
  layer shards can be concatenated directly without post-hoc renaming.
- Fixed the generalized-model helper import path by adding the parent
  `scripts/cluster_scripts` directory to `sys.path`, because
  `cluster_regression_helpers.py` lives one level above `generalized_model`.
- Sized each new Delta shard job for the requested lighter footprint:
  `4` CPUs, `64g`, and `02:00:00`.

## Session: 2026-03-24 — Refactor generalized context-feature k-fold runner toward stacked sklearn fitting

### What changed
Updated:
- `scripts/cluster_scripts/generalized_model/context_feature_kfold_common.py`
- `branch-analysis.md`

### Why
The generalized context-feature k-fold jobs were timing out because the shared
runner still used a streamed normal-equations fit path with repeated float64
materialization and repeated per-protein standardization passes. You wanted the
runtime shape moved closer to the older `cluster_multi_protein_regression.py`
workflow while keeping the newer semantics: strict size-stratified folds,
protein-equal weighting, float64 fitting, current output files, and last-fold
geometry on every layer.

### Key design decisions
- Kept the existing `layer -> fold` execution order and shared generalized CSV
  schemas so all four fixed-variant entrypoints continue to behave the same from
  the outside.
- Switched the per-layer feature-cache path from `mmap_mode="r"` gathers to
  plain `np.load(...)`, building one dense float32 feature chunk per protein and
  freeing the raw pair block immediately after extraction.
- Replaced streamed normal-equations fitting with stacked `LinearRegression`
  over one float64 train matrix per fold, using per-row `sample_weight` values
  that give equal total mass to each protein.
- Kept the float64 boundary convention from the precision diagnostics:
  - cached raw feature chunks stay float32
  - scaler statistics are accumulated in float64
  - train/test matrices, targets, weights, and predictions are materialized in
    float64 only at fit / eval time
- Removed repeated per-protein re-standardization during train metrics, test
  metrics, and last-fold geometry by reusing stacked split predictions and
  stable row offsets instead.
- Preserved last-fold-only geometry across all 48 layers and kept per-layer
  checkpoint writes, since the outputs are useful even when long cluster jobs
  stop early.
- Expanded timestamped progress logging so cluster `slurm` output now clearly
  marks cache-build start/end, per-fold fit/eval start, and per-layer / total
  elapsed time.

## Session: 2026-03-24 — Add small Delta experiment for 256d center plus lower+upper axial context

### What changed
Added one new small-experiment Delta regression script:
- `scripts/cluster_scripts/small_experiments/context_feature_sweep_256_plus_axial_both_triangles_regression.py`

Added one matching Delta sbatch launcher:
- `scripts/cluster_scripts/small_experiments/context_feature_sweep_256_plus_axial_both_triangles_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted a focused follow-up to the `baseline256_plus_axial` context-sweep
variant that keeps the same 256d center pair features but augments them with
axial neighbors from both triangles instead of only the lower triangle.

### Key design decisions
- Kept the experiment in `small_experiments/` as a single-purpose script rather
  than expanding the larger diagnostic sweep again.
- Reused the existing context-sweep diagnostic for:
  - protein discovery
  - PDB loading
  - deterministic train/test splitting
  - streamed float64 fitting
  - metric / coefficient export
- Overrode only the feature-construction path so each lower-triangle training
  row now concatenates:
  - `pair(i, j)`
  - `pair(j, i)`
  - 4 axial lower-triangle neighbors around `(i, j)`
  - 4 axial upper-triangle neighbors around the mirrored `(j, i)`
- Used explicit `lower_context_*` and `upper_context_*` coefficient names so
  the exported weights make it obvious which triangle each axial block came
  from.
- Left the Delta memory request at `192g` because this small experiment only
  fits one streamed variant, and the larger parent diagnostic already ran with
  that allocation after its OOM-driven increase.

## Session: 2026-03-24 — Add main cluster scripts for strict 5-fold context-feature runs

### What changed
Added one shared main-module helper:
- `scripts/cluster_scripts/context_feature_kfold_common.py`

Added four standalone main cluster scripts:
- `scripts/cluster_scripts/context_feature_kfold_baseline256.py`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_axial.py`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_diagonal.py`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_diagonal_plus_axial.py`

Added four matching Delta sbatch launchers:
- `scripts/cluster_scripts/context_feature_kfold_baseline256.sbatch`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_axial.sbatch`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_diagonal.sbatch`
- `scripts/cluster_scripts/context_feature_kfold_baseline256_plus_diagonal_plus_axial.sbatch`

### Why
You wanted the previously planned context-feature ablations promoted out of the
diagnostic folder into main cluster scripts, with one fixed variant per file,
strict size-stratified outer 5-fold CV, all 48 layers, and detailed last-fold
geometry exports for both train and test proteins.

### Key design decisions
- Kept the new jobs in `scripts/cluster_scripts/` instead of `diagnostics/` so
  they read like production cluster entrypoints rather than one-off probes.
- Split the work into four thin entrypoints over one shared helper module so:
  - the fold logic, feature construction, and CSV schemas stay identical
  - each sbatch file points at exactly one fixed feature variant
- Matched the requested feature definitions to the reference context sweep:
  - `baseline256` uses `[pb[i,j,:], pb[j,i,:]]`
  - `+axial` appends four zero-padded lower-triangle axial context blocks
  - `+diagonal` appends the self-diagonal blocks `pb[i,i,:]` and `pb[j,j,:]`
- Used a `layer -> fold` execution order with a per-layer protein cache so each
  protein's feature block is loaded once per layer and then reused across all
  five folds.
- Preserved the protein-equal weighted linear objective from the reference sweep
  while switching from one held-out split to strict outer 5-fold CV.
- Made fold construction fail fast when strict 5-fold size stratification is
  infeasible, reporting the observed size-bin counts directly in the error.
- Restricted geometry reconstruction to the final outer fold while still
  evaluating all 48 layers and both train/test splits, keeping the requested
  detail without the much larger all-fold geometry cost.
- Wrote each variant's outputs under `CSV_ROOT/<variant_name>/` so the four jobs
  can share one root output directory without filename collisions.

## Session: 2026-03-23 — Add unified context-feature sweep diagnostic for held-out R² comparisons

### What changed
Added one new Delta/local-compatible diagnostic:
- `scripts/cluster_scripts/diagnostics/diagnostic_context_feature_sweep_regression.py`

Added one matching Delta sbatch launcher:
- `scripts/cluster_scripts/diagnostics/diagnostic_context_feature_sweep_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted one apples-to-apples sweep over context and feature-augmentation
variants after the float-precision issue was resolved, with a shared held-out
evaluation protocol and coefficient export for every final fitted model.

### Key design decisions
- Kept the sweep in one standalone diagnostic so all requested variants share:
  - one deterministic size-stratified protein split
  - one protein-equal weighting policy
  - one train-only standardization path
  - one primary leaderboard metric: test mean per-protein `R^2`
- Implemented the requested linear variants in one fixed in-code table instead
  of spreading them across several older diagnostics.
- Exported coefficients for every final fitted model, including:
  - all linear variants
  - the final CV-selected ridge baseline
- Added a compact ranked leaderboard CSV and text summary on top of the raw
  per-protein and coefficient tables, so the best variants are easy to inspect.
- Treated the float64 question as an in-memory materialization ablation for the
  `baseline256` feature family, since the stored pair-block `.npy` files are
  already `float32` on disk.
- Made pair-block and PDB path resolution work for both:
  - Delta cluster layout via the documented environment variables
  - the local sibling `../protein_data/` layout used for smoke testing
- After the first all-row implementation hit a Delta OOM before writing CSVs,
  replaced full `n_rows x d` matrix materialization with streamed weighted
  normal-equation fitting:
  - process one protein block at a time
  - keep only the current standardized block plus a `d x d` system in memory
  - preserve the same linear / ridge objectives and coefficient outputs
- Added incremental output flushing after each finished variant so partial CSVs
  still appear on disk even if a later variant or cluster job fails.
- Increased the sbatch memory request from `128g` to `192g` to add headroom for
  the largest per-protein feature blocks during the streamed run.

## Session: 2026-03-23 — Add repo-wide float64 reminder for dense regression diagnostics

### What changed
Updated local agent docs:
- `AGENTS.md`
- `.claude/CLAUDE.md`

Updated:
- `branch-analysis.md`

### Why
Recent precision diagnostics showed that large dense least-squares fits on
pair-block features can behave pathologically in `float32`, while `float64`
materially improves stability and downstream `R^2`.

### Key design decisions
- Added the reminder in both local instruction files so the precision lesson is
  easy to find regardless of which agent is editing the repo.
- Scoped the note to the operations where it matters most here:
  - dense linear regression
  - least-squares
  - PCA / SVD
  - related matrix-based diagnostics on pair-block features
- Kept `float32` available as an explicit opt-in for:
  - intentional precision-comparison experiments
  - memory/performance tradeoff studies

## Session: 2026-03-23 — Move local regression inputs to sibling protein_data root

### What changed
Updated local agent docs:
- `AGENTS.md`
- `.claude/CLAUDE.md`

Updated local multi-protein regression scripts:
- `scripts/multi_protein/regression/aa_augmented_regression.py`
- `scripts/multi_protein/regression/benchmark_kfold_mds_runtime.py`
- `scripts/multi_protein/regression/kfold_mds_regression.py`
- `scripts/multi_protein/regression/linear_regression_sequential_distance.py`
- `scripts/multi_protein/regression/logistic_regression_pair_type.py`
- `scripts/multi_protein/regression/logistic_regression_pair_type_with_diagonal.py`
- `scripts/multi_protein/regression/mds_reconstruction.py`
- `scripts/multi_protein/regression/multi_protein_regression.py`
- `scripts/multi_protein/regression/multi_protein_regression_with_diagonal.py`
- `scripts/multi_protein/regression/neighbor_context_pair_regression.py`
- `scripts/multi_protein/regression/regression_variants_predicted.py`
- `scripts/multi_protein/regression/symmetric_antisymmetric_pair_regression.py`

Updated:
- `branch-analysis.md`

### Why
The per-protein pair representations and predicted PDB inputs were moved out of
the repo workspace from `protein/proteins/` into the sibling directory
`../protein_data/`, but the local regression scripts were still defaulting to
the old input root.

### Key design decisions
- Split local input and output roots in every affected local regression script:
  - inputs now come from `PROJECT_ROOT.parent / "protein_data"`
  - aggregated outputs stay in `PROJECT_ROOT / "proteins" / "multi_protein_results"`
- Left `lib.data_loading` unchanged because its per-protein subdirectory
  expectations still match the new layout inside each `../protein_data/<id>/`
  directory.
- Preserved per-protein CSV writes relative to each discovered `protein_dir`, so
  those outputs continue to land beside the moved protein data.
- Updated the repo guidance docs so future agents know that local per-protein
  inputs live outside the workspace and are reached from the repo root via
  `../protein_data/`.

## Session: 2026-03-23 — Add local analysis script for precision / row-cap / PCA diagnostic

### What changed
Added one new local analysis script:
- `scripts/multi_protein/regression/analyze_delta_precision_rowcap_pca.py`

Updated:
- `branch-analysis.md`

### Why
You wanted a reproducible post-hoc analysis pass over the new
`diagnostic_precision_rowcap_pca` outputs that would summarize the main
conclusions, quantify residual size effects, and measure coefficient similarity
across the manual size buckets.

### Key design decisions
- Kept the work in a standalone local analysis script instead of extending the
  cluster diagnostic, so the original run outputs stay reproducible and the
  interpretability layer can evolve independently.
- Focused the report on the user-facing questions that motivated the diagnostic:
  - how much of the old failure was float precision
  - whether size effects remain after switching to float64
  - whether the manual bucket models learn meaningfully different coefficient
    vectors
- Exported both machine-readable tables and a markdown report:
  - key-variant overview
  - row-cap and PCA summaries
  - per-bucket test `R^2` aggregates
  - size-vs-`R^2` correlation summaries
  - bucketed coefficient cosine-similarity tables
  - top shifted channels between bucket models
- Compared bucket coefficients in both standardized and raw-scale spaces, while
  treating raw-scale comparisons as the main interpretive view because the
  bucketed models use different scalers.
- Added a small, focused visualization set rather than a large figure dump:
  - row-cap precision sweep
  - PCA sweep
  - test `R^2` by size bucket for key variants
  - bucketed-coefficient cosine heatmap
  - test size-vs-`R^2` scatter panels

## Session: 2026-03-22 — Add layer-47 precision / row-cap / PCA / bucketed diagnostic

### What changed
Added two new Delta diagnostic files:
- `scripts/cluster_scripts/diagnostics/diagnostic_precision_rowcap_pca_regression.py`
- `scripts/cluster_scripts/diagnostics/diagnostic_precision_rowcap_pca_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted one combined follow-up diagnostic that can separate row-count-driven
float32 instability from genuine protein-size heterogeneity, while also
exporting the coefficient vectors needed for later similarity analyses.

### Key design decisions
- Kept the work in one standalone layer-47 diagnostic so the comparison uses:
  - one deterministic protein-level size-stratified 80/20 split
  - one shared output family
  - one consistent per-protein evaluation policy across all variants
- Focused the global exact-control sweep on the requested matrix:
  - `128d` lower-triangle center features
  - `256d` paired lower-triangle features
  - `row_cap_per_train_protein in {5000, 20000, all}`
  - `float32` and `float64` for protein-equal fits
  - one extra `256d` float64 pair-equal all-row control
- Computed the singular-spectrum diagnostics from the weighted standardized
  `d x d` Gram matrix instead of a massive full-row SVD, so the script can
  report effective rank and float32 / float64 cutoff counts cheaply once the
  design matrix is materialized.
- Added a weighted train-row PCA ablation only for the `128d` float64
  protein-equal all-row baseline:
  - fit over `k in {1, 2, 5, 10, 20, 50, 100, 128}`
  - export both PC-space coefficients and back-projected raw-space
    coefficients for direct later similarity tests
- Added one manual fixed-bucket `128d` float64 protein-equal variant using the
  integer bucket boundaries implied by the earlier tree thresholds:
  - `<=255`
  - `256-371`
  - `372-500`
  - `501+`
- Exported coefficients for every fitted model, including:
  - every global raw linear fit
  - every PCA fit in PC space
  - every PCA back-projected raw-space coefficient vector
  - every bucket-specific linear model

## Session: 2026-03-22 — Add float-precision vs protein-size takeaway summary note

### What changed
Added one new analysis summary:
- `analysis_summaries/float_precision_size_takeaways.md`

Updated:
- `branch-analysis.md`

### Why
You wanted a durable repo note that captures the main conclusions from the
float32 vs float64 debugging discussion, especially the overlap between solver
precision issues and protein-size / dataset-heterogeneity effects.

### Key design decisions
- Kept the note focused on the most decision-relevant conclusions:
  - what is actually proven about float32-backed code paths
  - what remains a likely interpretation rather than a proof
  - which next analyses would best separate competing explanations
- Explicitly distinguished pooled pair-level scripts from later
  protein-level diagnostics, since that difference matters for interpreting
  the older 25-protein versus 184-protein results.
- Recorded both sides of the current picture instead of forcing a single-cause
  story:
  - float32 least-squares appears to become much less reliable as row count
    grows
  - size-aware weighting / bucketing still improves results, which points to a
    real heterogeneity problem beyond precision alone

## Session: 2026-03-17 — Add fast 128d float32 vs float64 linear-regression check

### What changed
Added one new standalone diagnostic script:
- `scripts/cluster_scripts/diagnostics/diagnostic_float_precision_128d_regression.py`
- `scripts/cluster_scripts/diagnostics/diagnostic_float_precision_128d_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted a very small follow-up script to isolate whether solver precision
alone changes the layer-47 128d linear-regression result, without the larger
ridge-stability diagnostic machinery.

### Key design decisions
- Kept the script narrowly scoped to one feature family:
  - lower-triangle 128d center features `pb[i,j,:]`
- Preserved the same core training setup for both runs:
  - one protein-level 80/20 split with size-bin stratification when feasible
  - protein-equal training weights
  - train-only protein-equal feature standardization
  - plain `LinearRegression`
- Ran the fit twice with identical data and split:
  - once with `float32` feature / target arrays
  - once with `float64` feature / target arrays
- Limited output to exactly what was needed for the check:
  - test mean per-protein `R^2` printed to stdout
  - a tiny CSV with one row per dtype

## Session: 2026-03-17 — Add ridge-stability diagnostic and Delta sbatch for exact 128d/256d controls

### What changed
Added two new Delta diagnostic files:
- `scripts/cluster_scripts/diagnostics/diagnostic_ridge_stability_regression.py`
- `scripts/cluster_scripts/diagnostics/diagnostic_ridge_stability_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted a dedicated follow-up to the protein-fairness exact-control work to
explain why a tiny ridge penalty (`alpha=1e-8`) can move the 256d paired-feature
baseline so far from the no-ridge solution, while also testing whether ridge or
lasso tuning can improve `R^2`.

### Key design decisions
- Kept the new work in a standalone diagnostic instead of modifying
  `diagnostic_protein_fairness_regression.py`, so the earlier fairness run
  remains reproducible and the ridge-stability analysis has its own output
  family.
- Preserved the residue-exact baseline setup as the default outer evaluation:
  - lower-triangle unordered residue pairs only
  - protein-level 80/20 split with size-bin stratification when feasible
  - protein-equal training weights
  - train-only protein-equal feature standardization
  - absolute-distance targets
- Added both feature families side by side:
  - `128d`: center-only `pb[i,j,:]`
  - `256d`: paired `[pb[i,j,:], pb[j,i,:]]`
- Ran the main instability comparison with matched linear and ridge fits for
  both feature sets, then extended that with two intercept ablations:
  - `fit_intercept=True`
  - `fit_intercept=False`
  - centered-target / no-intercept fits
- Added weighted design-spectrum diagnostics from the standardized train design
  to expose singular-value structure, effective rank, and near-null directions
  for each feature set and split family.
- Added explicit symmetry diagnostics for the 256d design:
  - weighted train correlations between matched `ij` / `ji` channels
  - symmetric / antisymmetric coefficient decompositions for every 256d fit
- Added ridge-vs-linear comparison rows that summarize coefficient cosine
  similarity, intercept shifts, coefficient-difference norms, and per-protein
  bias deltas on the test split.
- Added a small performance-tuning section using inner 5-fold protein-level CV
  on the outer-train proteins:
  - ridge alpha sweep across `1e-12` to `100`
  - lasso alpha sweep across `1e-6` to `3e-2`
  - alpha chosen by validation mean per-protein `R^2`
- Added a limited split-family ablation for `ridge(alpha=1e-8)` only, comparing
  the default stratified outer split against a plain random protein split.
- Sized the new Delta sbatch above the fairness diagnostic (`8` CPUs, `128g`,
  `08:00:00`) because this script now performs multiple outer fits plus nested
  ridge and lasso CV sweeps.

## Session: 2026-03-16 — Add fixed-threshold all-layer piecewise linear context regression for Delta

### What changed
Added two new Delta cluster files:
- `scripts/cluster_scripts/piecewise_linear_regression.py`
- `scripts/cluster_scripts/piecewise_linear_regression.sbatch`

Updated:
- `branch-analysis.md`

### Why
You wanted a standalone all-layer follow-up to the layer-47 context linear-tree
diagnostic that keeps the same data-loading, context-feature, split, weighting,
and geometry-analysis pipeline, but replaces learned tree splits with fixed
leaf regions derived from the selected layer-47 thresholds.

### Key design decisions
- Kept the work in a new standalone cluster script instead of modifying the
  existing context linear-tree diagnostic, so the original tree run remains
  reproducible and the fixed-threshold comparison has its own output family.
- Reused the same two context feature variants from the reference diagnostic:
  - lower-triangle center only
  - lower-triangle center plus axial context
- Preserved the reference train/test setup:
  - one deterministic protein-level 80/20 split with `seed=42`
  - protein-equal pair weights with each protein summing to `1.0`
  - z-scoring of all non-`n_residues` features using train-only moments
- Replaced the learned depth-2 tree with four fixed residue-count leaf models
  per variant and per layer:
  - `LL`, `LR`, `RL`, `RR`
  - routing uses only raw `n_residues`
  - each leaf fits its own ordinary `LinearRegression`
- Hardcoded the selected layer-47 thresholds into an exported rules CSV so the
  exact routing policy is explicit and easy to analyze later.
- Extended the diagnostic from layer 47 only to all 48 AlphaFold layers while
  keeping per-protein geometry exports and adding region-mass diagnostics for
  both train and test.
- Added explicit start/end timestamps and elapsed-time prints after every layer
  so cluster logs make layer runtimes easy to monitor during long runs.

## Session: 2026-03-26 — Add explicit resume-from-layer support for avg-symmetric train/test

### What changed
Updated:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_train_test.py`
- `branch-analysis.md`

### Why
The original avg-symmetric train/test job saved layers incrementally before timing
out. You already have canonical outputs through layer 33 and needed the rerun to
continue from layer 34 while preserving and extending the existing CSV and
summary files.

### Key design decisions
- Implemented the resume logic in the shared train/test helper rather than in
  the wrapper so the existing checkpoint/write flow stays in one place.
- Kept the resume path narrow and explicit:
  - wrapper now requests `resume_from_layer=34`
  - helper validates that canonical outputs exist and cover exactly layers `0-33`
  - helper refuses to resume if saved files already contain layer `34+` or if the
    saved deterministic split assignments no longer match the rebuilt split
- Reused the canonical output filenames rather than writing temp suffix files,
  and skipped the initial empty-output flush when resuming so earlier results are
  not touched before validation passes.
- Preserved cumulative elapsed time by parsing the prior `summary.txt` elapsed
  value and adding the new resumed-run time during later checkpoints.

## Session: 2026-03-26 — Resume diagonal train/test from layer 16

### What changed
Updated:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_plus_diagonal_train_test.py`
- `branch-analysis.md`

### Why
The diagonal train/test run completed through layer 15 before timing out. You
needed the rerun to preserve the canonical outputs already written for layers
`0-15` and continue from layer 16 through layer 47.

### Key design decisions
- Reused the existing shared helper resume path instead of adding diagonal-
  specific merge logic.
- Kept the wrapper change narrow and temporary:
  - requests all 48 layers
  - hard-codes `resume_from_layer=16`
- Left the Delta sbatch resource request unchanged at 12 hours, 8 CPUs, and
  128 GB because that already matches the requested runtime envelope.
- The prior hot-path speed fix already applies to this diagonal run because it
  uses the same shared helper:
  - plain `np.load(...)` in the layer cache path
  - direct preallocated feature writes instead of repeated concatenation

## Session: 2026-04-01 — Verify resume neutrality and remove resume-from-layer support

### What changed
Updated:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_train_test.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_plus_diagonal_train_test.py`
- `branch-analysis.md`

### Why
The helper already supported arbitrary layer subsets through `layer_indices`, so
the separate `resume_from_layer` path was unnecessary extra orchestration. Before
removing it, we needed to verify that prior resumed runs were numerically
consistent with direct subset runs for the same resumed layers.

### Key design decisions
- Verified resume neutrality before removal using a controlled synthetic setup
  for both full-run variants:
  - `general_base256_avg_symmetric`
  - `general_base256_plus_diagonal`
- Compared resumed layers against direct subset runs for:
  - `split_summary.csv` ignoring only `elapsed_seconds`
  - `per_protein.csv`
  - `coefficients.csv`
  - `geometry_metrics.csv`
  - `geometry_summary.csv`
- The resumed-layer CSV rows matched exactly in the synthetic comparison, which
  supports treating previous resumed outputs as valid.
- Removed the resume-specific helper orchestration entirely:
  - no CSV reload/validation helpers
  - no prior-summary elapsed parsing
  - no `resume_from_layer` argument on `run_variant_job(...)`
- Kept `layer_indices` and `output_filename_suffix` as the long-term mechanism
  for partial-layer train/test runs, including the existing axial layer-split
  wrappers.
- Simplified the two full-run wrappers back to plain all-layer calls without
  explicit resume constants.
Adds a fold-4 post-processing script that reuses the saved K=3 layer
segmentation to summarize 256 coefficient channels by segment and write
interpretation-focused CSVs plus plots.

## Session: 2026-03-27 — Narrow generalized geometry resume coercion

### What changed
Updated:
- `branch-analysis.md`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`
- `scripts/multi_protein/regression/backfill_general_base256_plus_diagonal_geometry_summary.py`
- `scripts/multi_protein/regression/backfill_general_base256_avg_symmetric_geometry_summary.py`

### Why
Shrinks the earlier resume fix to one geometry-only coercion path instead of
typing every resumed CSV table.

## Session: 2026-03-27 — Backfill general avg-symmetric geometry summary

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/regression/backfill_general_base256_avg_symmetric_geometry_summary.py`

Generated:
- `delta_files/general_base256_avg_symmetric/geometry_summary.csv`

### Why
Repairs the already-saved `general_base256_avg_symmetric/geometry_summary.csv`
after confirming the same resume-string aggregation bug left the early layers as
`NaN`.

## Session: 2026-03-27 — Add fold-4 layer segmentation analysis for baseline256_kfold

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/regression/analyze_delta_baseline256_kfold_segmentation.py`

### Why
Adds a fixed local post-processing script that finds contiguous layer
segments from the fold-4 coefficient vectors, writes boundary/evidence CSVs,
and overlays the K=3 boundaries on the fold-4 cosine heatmap.

## Session: 2026-03-27 — Fix resumed generalized geometry summary backfill

### What changed
Updated:
- `branch-analysis.md`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_train_test_common.py`

Added:
- `scripts/multi_protein/regression/backfill_general_base256_plus_diagonal_geometry_summary.py`

Generated:
- `delta_files/general_base256_plus_diagonal/geometry_summary.csv`

### Why
Retypes resumed CSV rows before aggregation so resumed train/test jobs no longer
emit `NaN` geometry summaries, and backfills the already-broken
`general_base256_plus_diagonal/geometry_summary.csv` from the saved per-protein
geometry metrics.

## Session: 2026-03-27 — Add one combined base256 variant analysis workflow

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/regression/analyze_delta_base256_variants.py`

### Why
Adds one fixed local post-processing script that analyzes `baseline256_kfold`
plus the three `general_base256*` train/test variants, writes per-variant
analysis outputs, and produces shared comparison plots under
`delta_files/comparing_variants/`.

## Session: 2026-04-29 — Add Chimera image strip builder

Added `chimera_files/make_chimera_image_strip.py` for composing Chimera PNG
exports into a labeled horizontal strip.

Follow-up:
- switched the comparison outputs to held-out/test-only aggregates so the
  train/test variant curves line up with each variant `summary.txt`
- added `delta_files/publication_plots/create_publication_plots.py` to
  render paper-oriented held-out R2/TM-score panels in
  `delta_files/publication_plots/`.

## Session: 2026-06-08 — Ignore oversized local CSV outputs

- Added exact `.gitignore` entries for tracked CSV outputs >=25 MB and removed them from the git index.

## Session: 2026-06-16 — Aggregate per-protein base256 combined shards

- Added a streaming merge script for `delta_files/per_protein_base256_combined`
  layer shards and generated canonical combined CSVs plus `summary.txt`.

## Session: 2026-03-27 — Aggregate generalized avg-symmetric axial train/test shards

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/multi_protein/regression/aggregate_general_avg_symmetric_plus_axial_shards.py`

Generated:
- `delta_files/general_base256_avg_symmetric_plus_axial/coefficients.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/geometry_metrics.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/geometry_summary.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/per_protein.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/split_assignments.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/split_summary.csv`
- `delta_files/general_base256_avg_symmetric_plus_axial/summary.txt`

### Why
Adds a checked local merge step so the three layer shards produce the same
single-file aggregate statistics layout as the other generalized train/test
variants.

## Session: 2026-03-26 — Add remaining generalized avg-symmetric axial train/test shards

### What changed
Updated:
- `branch-analysis.md`

Added:
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_05_25.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_05_25.sbatch`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_26_47.py`
- `scripts/cluster_scripts/generalized_model/mar25_train_test_split_regressions/general_base256_avg_symmetric_plus_axial_tt_layer_26_47.sbatch`

### Why
## Session: 2026-06-16 — Plot sampled triangle violation diagnostics

Added a reproducible plotting script for `general_base256_combined` sampled
triangle violations, including thresholded summaries and sample-vs-aggregate
comparison artifacts under the variant analysis directory.

## Session: 2026-06-18 — Use exact triangle violation metrics

Updated geometry helpers and CSV schemas to report exact unordered-triangle
violation fractions plus severity-bin proportions.

## Session: 2026-06-19 — Publication R²/TM layer grid

Added `delta_files/publication_plots/june19_plots/make_r2_tm_layer_grid.py`
(2x3 grid: general vs per-protein base256 R²/TM-score across layers, mean +
individual-protein background, y∈[0,1]). Outputs `r2_tm_layer_grid.{png,pdf}`.

## Session: 2026-06-19 — Triangle-violation 2x4 grid

Added `delta_files/publication_plots/june19_plots/make_triangle_violation_grid.py`
(2x4: left 2x2 general held-out, right 2x2 per-protein; exact triangle violation
total + 0–5/5–10/10+ Å bins across layers, mean + individual background,
per-metric shared y-scales). Outputs `triangle_violation_grid.{png,pdf}`.

## Session: 2026-07-03 — June 19 combined geometry CSV

Added one CSV combining generalized held-out and per-protein layer summaries used
by the June 19 publication plots.

## Session: 2026-08-03 — Correct XGBoost search evaluation

Fixed per-protein XGBoost row weighting, added train R², reduced the shared cap
sweep to 5k/10k/20k, and made winner outputs regression-only.

## Session: 2026-07-04 — Per-protein held-out pair R²

Updated per-protein base256 runs to fit train pairs only, save train/test R²,
add a Slurm layer array, and plot held-out pair scores.

## Session: 2026-08-02 — Combined XGBoost searches

Added shared and per-protein XGBoost search/winner arrays for anchor layers,
with deterministic splits, cap sweeps, validation-only selection, and MDS/TM outputs.

## Session: 2026-08-07 — Layer-47 salt-bridge classification probe

Added a two-hour CAMEO-50 probe with matched controls, protein-level splits,
regularized logistic feature ablations, and matched/natural-pool evaluation.
Revised the salt-bridge probe to ignore failed DSSP/SASA annotations entirely.
Generalized the probe to one configurable layer and made its sbatch run all 48
zero-indexed layers (0–47) as independent array tasks with isolated outputs.

## Session: 2026-08-07 — Salt-bridge layer trajectories

Added reproducible 48-layer metric/hyperparameter plots, aggregate CSVs, and a
report recommending a compact cross-probe regularization grid.

## Session: 2026-08-08 — Layer-47 coefficient clustering

Added reproducible k-means diagnostics and metadata-confound checks for the
per-protein layer-47 standardized coefficient profiles.

## Session: 2026-08-13 — Sequence-separation-gated distance probes

Added a six-layer array comparing sequence-separation-gated base256 probes with
a sequence-separation-only baseline using 100 training proteins.

## Session: 2026-08-14 — Gated-probe aggregate metrics

Added whole-protein and whole-layer summaries that correctly recombine the six
sequence-separation gates from additive error and target moments, plus readable
layer-by-separation metric matrices.

## Session: 2026-08-14 — Gated linear distance probe suite

Added reproducible sequence-, AA-pair-, and joint-gated float64 OLS probes,
true-distance statistics, restartable Delta arrays, strict aggregation, and a
separate deterministic smoke workflow.

## Session: 2026-08-14 — Remove redundant gated-probe rank SVD

- Reused scikit-learn's dense OLS rank/singular diagnostics instead of running
  a second full matrix-rank SVD, and tightened dense materialization, subgroup
  slicing, timing logs, and resume-manifest validation without changing outputs.
- Relaxed audit replay tolerance to `1e-9` for harmless summation-order drift.
- Made audit replay scale-aware at nine significant digits for extreme negative
  R-squared values.
- Kept consolidated production outputs under `$CSV_ROOT` for flat Delta runs.
- Made the aggregator derive its destination directly from its working root.

## Session: 2026-08-14 — Gated-probe visualization analysis

Added local trajectory, coefficient-cosine, and whole-protein comparison plots
for consolidated A1/A2/A4 results and the general base256 probe.

## Session: 2026-08-14 — Sequence-gated secondary-structure replay

Added a sparse six-layer replay of the sequence-gated coefficients for only
helix offsets and beta-sheet controls, reusing frozen DSSP annotations so the
parallel Delta workflow targets a sub-25-minute elapsed runtime.

## Session: 2026-08-15 — Recover XGBoost history

Restored the final corrected XGBoost search/diagnostic code and the saved
layer-0/23/47 search artifacts and logs from the archive branch.

## Session: 2026-08-15 — First-draft publication trajectories

Added reproducible R², TM-score, short-range MAE, MDS top-3 fraction, and
helix AUROC/recall figures with companion plot-data CSVs.

## Session: 2026-08-16 — Initial repository cleanup

Removed explicitly retired local/cluster code and generated clutter, archived
the MDS reference renders, and replaced stale cluster PDFs with live Delta docs.

## Session: 2026-08-16 — Remove legacy multi-protein outputs

Removed the retired result tree and obsolete local analysis scripts, while
keeping the MDS-to-PDB exporter and routing active local outputs to `delta_files/`.

## Session: 2026-08-16 — Archive miscellaneous workflows

Archived old generalized-model scripts and supporting results, moved plans into
`docs/`, and removed redundant test outputs and empty legacy directories.

## Session: 2026-08-16 — Regression methodology standard

Added a canonical paper protocol for shared, per-protein, gated, and XGBoost
distance probes plus a code-and-results audit of current methodology gaps.

## Session: 2026-08-17 — Refine regression protocol

Replaced mandatory 48-layer cohort prevalidation with stable runtime-checked
membership and allowed clearly labeled all-pair per-protein summaries.

## Session: 2026-08-17 — Regression output standard

Defined compact common regression, subgroup, geometry, model-artifact, and
runtime outputs and audited the current principal result families.

## Session: 2026-08-17 — Simplify regression output contract

Dropped per-protein sequence-bin and uncertainty outputs, added global plus
conditional baselines, and limited timing and OLS diagnostics to cheap fields.

## Session: 2026-08-17 — Add shared regression contract helpers

Added a frozen canonical protein split plus tested shared protocol, metric,
coverage, subgroup, geometry-summary, schema, and atomic-output helpers without
changing existing regression runners.

## Session: 2026-08-17 — Canonical gated OLS suite

Migrated all three gated families to the frozen development/test protocol,
recombined canonical outputs, replayable shards, complete-coverage geometry,
and restartable 48-layer Delta arrays with explicit joint partial coverage.

## Session: 2026-08-17 — Agent regression and SU guidance

Routed regression work through the canonical methodology and added streaming,
MaxRSS-based sizing, and Delta memory-billing guidance.

## Session: 2026-08-18 — SBATCH memory guidance

Added MaxRSS-based memory recommendations for the final regression workflows.

## Session: 2026-08-18 — Close gated regression audit gaps

Marked the migrated gated OLS code as canonical while retaining the pending
Delta rerun explicitly, and right-sized its six launch stages from the recorded
MaxRSS guidance.

## Session: 2026-08-18 — Align shared XGBoost search inputs

Moved the shared XGBoost anchor-layer search and cap sweep to the frozen master
protein split and canonical directional base256 features, leaving per-protein
XGBoost behavior unchanged and explicitly on hold. Right-sized both shared
XGBoost launchers to the recommended initial 64 GiB request.

## Session: 2026-08-18 — Canonical per-protein base256 OLS

Migrated per-protein OLS to the frozen cohort and deterministic 80/20 pair
split, canonical train/held-out/all-pair outputs, pooled baselines, locked-test
subgroups, explicit fit status, compact coefficient shards, and validated
48-layer consolidation. The production Delta rerun remains pending.

## Session: 2026-08-18 — Plan final shared XGBoost trajectory

Specified the canonical S4/5k/700 shared-XGBoost 80%-refit workflow, including
validation-only selection provenance, 48 restartable layer shards, all common
regression/subgroup/geometry outputs, native boosters, strict consolidation,
and explicit disclosure of the historical locked-test exposure.

## Session: 2026-08-18 — Implement final shared XGBoost trajectory

Added the frozen validation-only S4/5k/700 decision artifact, development-only
search and cap-sensitivity paths, restartable 48-layer final fits, canonical
streamed metrics and geometry, native-booster replay checks, strict shard
consolidation, Delta launchers, and focused tests. The production Delta rerun
and artifact copy remain pending.

## Session: 2026-08-18 — Colocate per-protein cluster aggregation

Moved the canonical per-protein base256 shard aggregator into its cluster
workflow, added a Delta launcher, and clarified that all cluster entrypoints
must live under `scripts/cluster_scripts/` rather than `scripts/multi_protein/`.

## Session: 2026-08-18 — Document flat Delta deployment

Documented the canonical flat `$HOME/openfold_interpretability_canonical`
script deployment, its sole `regression_protocol_data/` subdirectory, and the
separate `$HOME/csv_files` output root.

## Session: 2026-08-18 — Secondary-structure model comparison

Implemented the restartable DSSP-based 48-layer comparison of sequence-gated
OLS, shared OLS, per-protein OLS, and final shared XGBoost, with canonical
artifact/split validation, sparse shared-pair replay, matched held-out
sensitivity, strict consolidation, trajectories, plots, Delta launchers, and
focused regression tests. Production execution and result transfer remain
pending until all four source result families are complete.

## Session: 2026-08-19 — Add repository README

Added a concise repository guide linking the shared regression methodology,
main result summary, analysis outputs, paper figures, and experiment plans, and
excluded generated coefficient artifacts, compressed model shards, and outputs
larger than 20 MB from Git.

## Session: 2026-08-25 — Tighten SBATCH memory sizing

Recorded the triangle-violation subgroup replay's 6.15 GiB peak, reduced its
request from 64 GiB to 8 GiB, and made the shared memory guide mandatory for
all new or modified SBATCH allocations with a default 1.5–2x MaxRSS target.

## Session: 2026-08-25 — Add SBATCH walltime guidance

Added measured elapsed-time references and a default 1.5–2x walltime policy,
required the shared guide for all launcher changes, and right-sized the
triangle-violation subgroup replay from six hours to 80 minutes.

## Session: 2026-08-26 — Test triangle-metric peaks and troughs

Added a local full-search paired t-test analysis for strict +/-5-layer extrema
in the five focused triangle-consistency families. The generated tables and
annotated figures apply outcome-specific Benjamini--Hochberg correction across
all 3,952 predefined hypotheses and report raw and paired standardized effects,
plus exact and +/-2-layer agreement across models and categories.

## Session: 2026-08-27 — Freeze fivefold OOF protocol metadata

Promoted fivefold OOF evaluation to protocol/output version 2.0, preserved the
80/20 runners as historical v1 workflows, and checked in deterministic outer-
protein and within-protein pair-fold manifests with validated semantic digests.
Recorded the locked comparator-derived no-pilot memory and walltime estimates;
model runners remain for later refactor stages.

## Session: 2026-08-27 — Add the common fivefold OOF engine

Added the isolated protocol-2.0 CV engine with frozen-fold/task loading,
deterministic sampling, train-only protein-equal preprocessing and baselines,
exact OOF accumulation and pair assembly, complete-coverage geometry, strict
v2 output builders, replay checksums, and corruption-aware atomic resume
manifests. Synthetic protein- and pair-level integration tests cover the common
engine; model-family runners and launchers remain for later stages.

## Session: 2026-08-27 — Implement fivefold shared OLS

Added the 240-task fold/layer shared base256 OLS runner, exact sufficient-
statistic aggregator, replayable coefficient/scaler artifacts, cross-fold
coefficient stability, complete OOF regression/subgroup/geometry outputs, and
the locked 120 GiB/30-minute Delta launcher. Synthetic tests cover fitting,
full fivefold consolidation, valid resume, and checksum-corruption rejection;
deployment and production execution remain pending.

## Session: 2026-08-28 — Implement fivefold per-protein OLS

Added the 48-task per-protein base256 OLS runner with five deterministic
train-only pair-fold fits per protein-layer, exact-once complete OOF regression
and geometry, all-five-fit stability filtering, compressed layer coefficient
shards with model-level replay indexing, strict consolidation, and the locked
12 GiB/two-hour Delta launcher. Synthetic tests cover train-only scaling,
one-load behavior, exact pair coverage, replay, resume, and corruption
rejection; deployment and production execution remain pending.

## Session: 2026-08-28 — Implement pair-representation triangle dominance

Replaced the incomplete initial workflow with manifest-backed deterministic
triangle sampling, chunked float64 four-variant layer reductions, explicit
failure rows, hash-verified atomic checkpoints, strict 48-layer consolidation,
protein-equal channel summaries, local trajectory/heatmap analysis, and
single-CPU Delta launchers. Synthetic end-to-end tests cover cohort identity,
numerical boundaries, chunk invariance, restart and corruption handling,
incomplete-layer rejection, output contracts, and flat deployment; production
execution remains pending.

## Session: 2026-08-28 — Implement fivefold sequence-gated OLS

Added the 240-task sequence-gated base256 OLS runner with six independent
gate/fold train-only protein-equal scalers, fits, global and conditional
baselines, all-or-nothing held-out recombination, complete OOF regression and
geometry, 1,440 replayable coefficient/scaler models, strict consolidation,
gate-wise coefficient stability, and the locked 120 GiB/three-hour Delta
launcher. Synthetic tests cover gate isolation, scaling, weighting, complete
coverage, replay, resume, and corruption rejection; deployment and production
execution remain pending.

## Session: 2026-08-28 — Implement fivefold fixed shared XGBoost

Added the 240-task fixed-S4 base256 XGBoost runner with deterministic reusable
5k samples, protein-equal fitting weights, fold-specific seeds, exact 700-round
fits, and a checksummed booster boundary before held-out inputs are opened. The
strict aggregator publishes complete OOF regression, subgroup, geometry,
fivefold feature-importance, and 240-booster replay outputs while retaining the
non-nested selection and historical-test-exposure disclosures. Mocked tests
cover the fixed configuration, sampling, fit controls, phase ordering, replay,
resume, and corruption rejection; deployment and production execution remain
pending.

## Session: 2026-08-29 — Release-harden fivefold OOF regression

Added exact physical-shard inventory and duplicate-task enforcement across all
four protocol-2.0 aggregators, exhaustively validated the 240-task fold/layer
and 48-task layer mappings, and tested missing, incomplete, duplicate, and
same-size checksum-corrupt shards for every family. Confirmed the locked
comparator-derived resources, aligned launchers with current Delta filesystem
constraints, and documented flat deployment, aggregation, and triangle replay.
All active local regression suites passed; no files were deployed and no jobs
were submitted.

## Session: 2026-08-30 — Plan adversarial fivefold correctness review

Added a risk-driven review plan for protocol-2.0 cross-validation that avoids
duplicating Stage-7 shard checks and instead specifies leakage perturbations,
independent aggregation oracles, detailed MDS/alignment/TM and exact-triangle
tests, real artifact replay, stability checks, review outputs, and fix gates.

## Session: 2026-08-30 — Implement adversarial fivefold correctness review

Added independent local adversarial CV-wiring and geometry-oracle suites plus a
local review driver and structured review artifacts. The expanded 68-test CV
suite passes with four classified expected failures for defensive validation
gaps in low-level complete-distance helpers; the unchanged 107-test release
baseline also passes with one declared skip. No production regression or
analysis implementation was changed, and real protocol-2.0 replay plus native
XGBoost verification remain deferred until Delta outputs exist.

## Session: 2026-08-31 — Overlay all-triangle consistency trajectories

Redesigned focused decodability-consistency Figure 01 as two side-by-side
metric panels with all four probe trajectories overlaid, using the canonical
model colors, shared endpoint markers, and labels at layers 0, 10, 20, 30, 40,
and 47. Ordinary layers retain small points, while white-outlined milestone
points emphasize layers 10, 20, 30, and 40. The three-category Figures 02–05
retain their existing 2×4 grids for legibility.

## Session: 2026-08-31 — Add fivefold aggregation launchers

Added four simple serial Delta launchers for the protocol-2.0 cross-validation
aggregators, with family-specific logs, conservative initial resources, and no
worker-data `/work/hdd` dependency. Updated the runbook, resource guides, and
flat-deployment hashes; shell checks, the 69-test focused suite, the 108-test
broad regression suite, and the 39-file deployment verification all pass.

## Session: 2026-08-31 — Document triangle strata and extrema tests

Added a self-contained methods note beside the triangle-violation subgroup
figures defining the frozen reference geometry strata, violation outcomes,
paired peak/trough tests and nulls, and outcome-specific Benjamini-Hochberg
families. Linked the note from the analysis README.

## Session: 2026-09-01 — Implement fivefold OOF triangle subgroup replay

Refactored the triangle-violation subgroup workflow to protocol 2.0 over the
552-protein fivefold cohort and four frozen replay families. Added strict
artifact/digest validation, exact shared and cross-fitted per-protein OOF
matrices, the edge-model-count stitching diagnostic and reference balance,
checkpointed reference/layer stages, layer-streaming aggregation with producer
geometry reproduction, versioned local figures, right-sized Delta launchers,
and synthetic plus real-artifact loader checks. Production Delta execution and
resource measurement remain pending.

## Session: 2026-09-01 — Implement publication figure bundle workflow

Added a standalone four-family replay for per-protein sequence- and
spatial-bin MAE, including restartable Delta layer shards, strict aggregation,
and exact reconciliation to the canonical pair-pooled subgroup outputs. Added
the September 1 local publication generator with fivefold protein-equal
R2/TM/MAE figures, bootstrap intervals, 2-SD and individual-protein variants,
historical triangle placeholders, source CSVs, and hashed provenance. The new
and related test suites pass and representative available-data figures were
visually inspected. Full bundle generation remains pending the new Delta
replay output; the generator fails explicitly rather than using pooled MAE.

## Session: 2026-09-01 — Enable interim pooled publication MAE plots

Added a user-approved temporary fallback that renders the combined and
standalone sequence/spatial MAE figures from the complete protocol-2.0
pair-pooled subgroup tables when the per-protein replay CSV is absent. The
bundle labels the aggregation and temporary status in source data, manifest,
README, and generation metadata, omits unsupported MAE uncertainty/spaghetti
variants, and automatically restores the per-protein path once available.

## Session: 2026-09-02 — Separate all-triangle consistency metrics

Changed both all-triangle main figures to show only normalized mean triangle
violation. Moved the violation-fraction peak/trough trajectory and decodability
phase plot into separate supplemental PDF/PNG pairs, with updated generator,
manifest, source-data links, and bundle documentation.

## Session: 2026-09-02 — Repair paths after output archival

Restored the frozen XGBoost selection source, current cross-validation review,
and publication PDFs at their documented canonical paths. Repointed the
publication generator to the archived historical triangle analysis and updated
the top-level current-results links and saved publication provenance.

## Session: 2026-09-02 — Add fivefold MDS geometry figures

Added supplemental layerwise figures for the protein-equal top-3 MDS
eigenvalue fraction and normalized MDS stress across all four protocol-2.0
fivefold regression families, with paired-protein bootstrap 95% intervals and
source-data provenance in the September 2 publication bundle.

## Session: 2026-09-02 — Assemble supplemental publication figures

Copied the September 2 supplemental PDFs into the Overleaf project, added the
selected triangle, ablation, sequence-separation, MDS-reference, and
individual-protein figures to the supplemental draft with descriptive metric
captions, and moved the triangle-mechanism ablation panels out of draft 4.

## Session: 2026-09-02 — Reference MDS geometry figures in the supplement

Added the September 2 top-three positive-eigenvalue fraction and normalized
MDS stress figures to the supplemental Other Results section with explicit,
non-interpretive metric definitions.

## Session: 2026-09-02 — Consolidate supplemental captions and MDS panels

Centralized the shared triangle-figure bootstrap and extrema-test conventions,
shortened the individual triangle captions, and replaced the outdated MDS
diagnostic figure with a current two-panel eigenvalue-fraction and stress figure.

## Session: 2026-09-02 — Merge medium-range spatial-distance panels

Combined the canonical 10–20 and 20–40 Å evaluation bins into an exact
per-protein 10–40 Å MAE panel for the September 2 main figure by summing pair
counts and absolute-error totals before recomputing MAE. Regenerated the
paired-protein bootstrap intervals, source tables, manifest, and Overleaf figure.

## Session: 2026-09-02 — Add layerwise ablation CSV copy utility

Added a Delta utility that copies and byte-verifies the 15 joint CAMEO/ECOD
layerwise paper CSVs from the shared `/work/hdd` result directory into
`$HOME/csv_files/layerwise_ablation_csvs` without transforming their contents.

## Session: 2026-09-02 — Plot selected layerwise ablation trajectories

Added a local plotting entrypoint and generated six individual-protein TM-score
trajectory figures for FWD and REV Pair transition MLP, MSA MLP, and combined
TMU plus triangle-attention ablations under the September 2 plot bundle. The
figures use gray protein trajectories with a marked black protein-equal mean.

## Session: 2026-09-02 — Update layerwise ablation CSV source

Repointed the Delta layerwise ablation copy utility to the patched final-results
directory containing the current triangle-end fixes and documented that source
in the cluster notes.

## Session: 2026-09-02 — Validate current layerwise ablation plots

Validated all 15 current layerwise-ablation CSVs against the expected shared
554-protein, 48-layer schema. The selected trajectory plotter required no code
changes; regenerated its six figure pairs and confirmed their joint mean curves
agree with the corresponding Overleaf plots. The pair-transition and MSA PNGs
were unchanged, while the combined TMU plus triangle-attention figures were
refreshed from the corrected CSV values.

## Session: 2026-09-02 — Add canonical shared-OLS MDS PDB export

Added a Delta-ready diagnostic that replays each of the ten proteins from the
outdated MDS montage through its protocol-2.0 held-out-fold shared-OLS model at
layers 0, 10, 20, 30, 40, and 47. It validates replay checksums and published
metrics, then writes aligned reconstructed and reference CA PDBs plus compact
checkpointed metrics/provenance. The bounded one-protein replay uses an initial
8 GiB / 30 minute request based on the existing replay measurements; record its
first successful MaxRSS and elapsed time before any broader use.

## Session: 2026-09-02 — Restyle layerwise ablation trajectories

Made the six standalone layerwise-ablation trajectory figures narrower and
more legible at paper scale, removed their titles, legend, and protein-count
annotation, simplified the x-axis label to `Layer`, and slightly reduced the
opacity of individual-protein trajectories. Refreshed the matching Overleaf
PDFs without changing the twin-axis overlay figures.

## Session: 2026-09-02 — Combine layerwise ablation trajectories

Added a one-row, six-panel summary of the Pair Transition, MSA MLP, and combined
TMU plus triangle-attention FWD/REV ablation trajectories. The panels share a
0–1 TM-score scale and figure-level axis labels, with enlarged panel titles and
tick labels for readability after reduction in the paper; copied the matching
PDF into the Overleaf figure directory.

## Session: 2026-09-02 — Remove triangle panels from combined ablation figure

Reduced the combined layerwise-ablation summary to the four Pair Transition and
MSA MLP FWD/REV panels, retaining the shared axes and enlarged typography. The
standalone TMU plus triangle-attention figures remain available.

## Session: 2026-09-03 — Add protocol-2.0 supplemental draft

Added a standalone NeurIPS-style supplemental draft covering the complete
five-fold OOF probe protocol, MDS and triangle methods, paired extremum tests,
selected cumulative ablations, verified current figures and extrema, and
ranked figure TODOs. The Overleaf source was committed and pushed separately.

## Session: 2026-09-03 — Preserve historical MDS visualization references

Copied the three top-level visualization Python references and the ten original
full-atom OpenFold PDBs from `aug-16-archive` into the current shared-OLS MDS
export directory. Added a provenance note that distinguishes the reference-only
legacy scripts from the OpenFold structures used as final predicted structures.

## Session: 2026-09-03 — Render shared-OLS MDS PyMOL panels

Added a local PyMOL renderer and generated 60 ray-traced panels for the ten
visualization proteins: detailed green Structure Module cartoons plus red
CA-tube reconstructions at layers 0, 10, 20, 30, and 47. Each protein uses its
own six-structure union frame, held fixed across that protein's panels.

## Session: 2026-09-03 — Assemble shared-OLS MDS structure figure

Added a local compositor for the 60 PyMOL panels and generated the current
ten-protein by six-column supplemental structure figure. Replaced the outdated
Overleaf assets and placeholder captions with the held-out shared-OLS version.

## Session: 2026-10-05 — Share legend across paired triangle figures

Matched the two main triangle-panel canvases, moved their model and extrema key
into a larger full-width legend PDF, and included it below the pair in drafts
4–6. Updated the figure manifest and generator inventory.

## Session: 2026-10-13 — Plan canonical predicted-distance export

Mapped and checksum-verified the four saved fivefold model inventories and
documented an OOF replay exporter for all 552 proteins and 48 layers. The
agreed packed float32 layout uses 192 NPY arrays (12.96 GB) beside the model
families, with protein offsets, validation, provenance, and resumable layers.

## Session: 2026-10-13 — Simplify predicted-distance file layout

Revised the export plan to one packed float32 NPY per protein/layer/probe
(105,984 files, the same 12.96 GB numeric payload). Checkpoints track completed
files; finalization combines CSV metadata only and never duplicates model
artifacts or aggregates prediction arrays.

## Session: 2026-10-13 — Implement packed OOF distance export

Added preparation, layer replay, and finalization entrypoints with Delta
launchers writing per-protein/layer/probe float32 predictions to the agreed
`/work/hdd/bekh/ikhire` root. Exports retain model provenance, validate original
metrics and complete pair coverage, and resume from checksummed protein files.
Synthetic integration/failure tests and real local three-family OLS replay
passed; native XGBoost parity and resource measurements remain Delta checks.

## Session: 2026-10-13 — Move predicted-distance export to bfna storage

Moved all exporter output/log defaults and documentation to
`/work/hdd/bfna/ikhire` after preparation failed on the bekh allocation quota.
Raised preparation memory to 3 GiB for headroom over its observed 1.79 GiB
partial-run peak and recorded the user's full-array, no-pilot preference.

## Session: 2026-10-13 — Optimize reconstruction TM-scores

Added standard TMscore searches to shared geometry and MDS diagnostics while
preserving regression CSV schemas and independent Kabsch RMSD. Added a
resumable packed-distance rescorer producing separate replacement geometry
tables without inference or fitting. Native tests and 60 local PDB checks passed;
mean score increased from 0.612 to 0.635. Full exported-distance scoring and
publication refresh remain pending on Delta.

## Session: 2026-10-14 — Verify exports and prepare Delta TM-score scoring

Verified all 48 export tasks and complete 552-protein layer manifests, then
submitted missing export finalization as job `22907683`. Its 15-minute limit
expired after four validated layers; revised the finalizer to 3 GiB / 4.5 hours
and documented the provisional whole-run estimate. Built pinned TMscore source
for Linux; all 10 local scoring tests passed. Queued export finalization
`22908531`, gated helper deployment/validation `22908532`, the 48-layer scoring
array `22908533` (concurrency four), and score finalization `22908534` with
success dependencies. Exporter helpers and deployed README remain frozen until
its finalizer succeeds; score-finalization walltime now reflects the same
105,984-file validation workload.

## Session: 2026-10-15 — Plot XGBoost split dimensions

Added a local plotter for saved fivefold XGBoost split counts, with all-layer
and final-layer histograms, a layer heatmap, and feature summaries under
`delta_files/regression_5fold_v1/analysis/xgboost_split_dimensions/`. Validated
complete 48 × 256 coverage, directional feature names, and integer split totals.

Updated the plotter to default to saved mean gain, writing figures and summaries
under `analysis/xgboost_gain_dimensions/`; `--importance split_count` retains
the original view. Verified gain averages/normalization against source values
and byte-identical split-count CSV reproduction.

## Session: 2026-10-15 — Shared linear coefficient layer similarities

Added standardized and raw-scale 48 × 48 cosine heatmaps under
`delta_files/regression_5fold_v1/analysis/linear_coefficients_analysis/`, averaging
within-fold comparisons over five folds with intercepts excluded. Saved matrix
CSVs, per-fold values, and source provenance; verified all 240 artifact hashes
and every similarity against independent SciPy cosine calculations.

## Session: 2026-10-20 — Default Delta CSV storage

Declared `/work/hdd/bfna/ikhire/` the default CSV output root, with
`regression_5fold_v1/` for final, analysis-ready results and
`diagnostic_experiments/<experiment_name>/` for exploratory runs. Updated the
dataset reference, agent guidance, cluster guide, output contract, and status;
retained legacy input paths and documented older launcher compatibility.

## Session: 2026-10-20 — Cluster change permissions

Updated agent guidance and the cluster guide to allow task-related cluster
changes without approval, require exact change reports in chat, and retain
explicit permission before deleting cluster files.

## Session: 2026-10-23 — Canonical results migration tooling

Centralized active canonical storage defaults, added pre-write publication
protection and fresh-root overrides, and replaced stale deployment hashes with
a Git/source inventory. Added an allowlisted copy/verification/cutover job that
preserves originals and historical identities, plus local analysis root options.
Deployed 61 runtime files at the shared HDD code root and submitted migration
job `23142906`; all 13,312 copied files passed integrity checks at last inspection.
Monitoring stopped at the user's request; final publication/access checks and
resource accounting remain pending. All 135 focused tests pass, with four
expected failures; external-root analyses reproduce existing numeric reports.

## Session: 2026-10-24 — Resume interrupted canonical publication

Confirmed migration `23142906` timed out during permissions after all 40,341
pre-publication checks and full cutover. Added an explicit publication recovery
that preserves prior audit/provenance, revalidates copied and resident compact
outputs, and finishes access checks without recopying results. Batched shared
ACL updates and added a 6 GiB / four-hour recovery launcher based on the
observed 2.984 GiB peak and unfinished filesystem work. Completion remains
unconfirmed until the recovery job and final audits pass. Focused validation:
143 passed, four documented expected failures retained.
Pushed implementation `de3827c`, preserved the previous runtime/inventory under
the shared deployment's `deployment_history/recovery_de3827c_20261024/`,
passed 65 deployment checks, and submitted recovery `23162599`. No deletions.

## Session: 2026-10-24 — Accept validation and stop access work

Cancelled recovery `23162599` at the user's request after 2h54m12s during
permissions; all 40,343 recovery validation rows passed. Preserved final-root
data, logs, audits, backups, staging, and incomplete completion statuses.
Recorded `_migration_v1/cancellation_23162599.json` on Delta and the user's
decision to forgo remaining access work. Do not resume unless requested.

## Session: 2026-10-30 — Georgia Tech writing sample

Created `overleaf/georgia_tech_writing_sample.tex` from draft 6 and the existing
supplemental methods, with the requested cover, restored authors, main figures
and references; omitted supplemental figures, cohort lists, and checklist.
Corrected citation/prose issues and removed dangling references. Checked source
structure, assets, and citation/label resolution; compilation and page-count
verification were skipped at the user's request. Original manuscripts unchanged.

Restored scientific wording in the application copy to pre-sample Overleaf
commit `8a56c0e` at the user's request, retaining presentation, grammar, and
citation fixes. Citation and section-reference checks pass; no compilation.

## Session: 2026-11-03 — Cross-layer shared-OLS probe transfer

Added `scripts/cluster_scripts/cross_layer_transfer/`, a diagnostic replay that
applies the 50 frozen shared-OLS fits from layers 22–26 and 43–47 to every
other selected layer's features (full 10×10 block, OOF by outer fold). It runs
in `raw` and `target_restandardized` modes, the latter using the target layer's
same-fold train-only scaler. Workers save additive sufficient statistics. The
aggregator rebuilds the canonical per-protein, pooled, fold, subgroup and
per-protein subgroup-MAE tables plus `transfer_matrix.csv`, and gates
completion on diagonal parity with the producer. No geometry is computed. Added
the workflow to the `canonical_deployment.py` allowlist, along with provisional
resource rows. Tests: 10 new tests pass, including a local seven-protein
end-to-end run whose diagonal matched the producer per protein (≤3.6e-15);
existing suites pass, with four documented expected failures.
Deployed the six new files flat to
`/work/hdd/bfna/ikhire/openfold_interpretability_canonical/` after confirming
that all 11 reused helper hashes matched. Submitted array `23482267` and
aggregation `23482269` (`afterok`). No deletions.

Array `23482267` failed: all 398 ECOD inputs were missing because
`/work/hdd/bfna/thayes/` had been moved to `/work/hdd/bfna/toDelete/thayes/`.
The 154 CAMEO proteins per target were checkpointed. Cancelled the stuck
aggregation `23482269`. As a one-time workaround for this run only, the worker
accepts `CROSS_LAYER_ECOD_EXPERIMENTS_ROOT` (unset by default). When set, it
repoints the ECOD pair-block and PDB roots for this process and records the
override in the provenance JSON. Shared helpers and dataset docs are unchanged.
Redeployed `cross_layer_transfer_replay.py` and resubmitted array `23533030`
plus aggregation `23533031` (`afterok`) with
`CROSS_LAYER_ECOD_EXPERIMENTS_ROOT=/work/hdd/bfna/toDelete/thayes/ecod/experiments`.
The workers resume from the CAMEO checkpoints. No deletions.

Diagnostic figure (2026-11-04): `delta_files/diagnostic_plots/spatial_distance_bias/`
plots the pooled spatial-bin bias (pred − true) by layer for the four fivefold
probes, in the layout of main figure 15. The 10–20 and 20–40 bins are merged
weighting by pair count. The data source is
`<family>/subgroup_metrics/by_spatial_distance.csv`. Values are pair-weighted
pooled bias with no bootstrap, because signed per-protein bin errors are not
stored. The publication bundle is unchanged.

Cross-layer transfer run `23533030`/`23533031` completed: `analysis_status=complete`,
431/431 parity checks pass, about 6 min per target task. Downloaded the compact
tables (everything except `per_protein_subgroup_mae.csv` and `layer_shards/`) to
`delta_files/diagnostic_experiments/cross_layer_probe_transfer_v1/`. Added
pooled-R² heatmaps for both modes under
`delta_files/diagnostic_plots/cross_layer_transfer/` (`make_transfer_heatmaps.py`).
Moved the `docs/project_status.md` entry from pending work to the data index.

## Session: 2026-11-06 — Slurm notice address

Slurm notices now come from the user-defined `CLUSTER_NOTICE_EMAIL` variable,
passed at submission with `sbatch --mail-user`, because Slurm does not expand
variables in `#SBATCH` lines (`docs/cluster/README.md`). New and modified sbatch
files must not hard-code `--mail-user`. The 59 existing launchers and their
header tests are unchanged, and the command-line option overrides their address.

## Session: 2026-11-06 — All-layer shared-OLS probe transfer

Added `scripts/cluster_scripts/cross_layer_transfer_all_layers/`, which replays
all 240 frozen shared-OLS probes across the 48 × 48 layer block in
`target_restandardized` mode only; the user ruled `raw` methodologically wrong.
Workers write one additive NPZ shard per target layer: per-protein statistics and
signed-error histograms, plus fold-level joint histograms and exact sums by fine
sequence separation × final structure distance and along the chain. The aggregator
rebuilds the canonical tables and adds `protein_anomalies.csv`, `error_quantiles.csv`,
`error_strata.csv`, and `error_position.csv`.

The ECOD `representation_saves/` and `openfold_reps_outputs_sm/` left `toDelete` on
2026-11-06, so the user chose CAMEO-only runs for now. `ALL_LAYER_COHORT` is an
explicit setting; `cameo` writes to its own output root and replaces the producer's
pooled, fold, and subgroup gates, which pool all 552 proteins, with per-protein and
per-category parity against the ten-layer shards. Re-run as `full` when ECOD returns.
Launchers leave `--mail-user` to the submit command. Outputs go to the user's home.

CAMEO run complete: pilot `23615941`, array `23616061`, aggregation `23616062`, with
figures redrawn in ad hoc job `23617049`. The run manifest's `code_revision`, `8329c5b`, is a
local commit that was squashed; the worker, shared module, and aggregator here are
byte-identical to it. `analysis_status=complete` with 792/792 checks, including 1,293,600
per-protein statistics against the ten-layer shards and all 48 native cells against
the producer. Pooled, fold, and subgroup CAMEO tables have no external reference; they
rest on the per-protein checks. Pair-weighted pooled metrics remain dominated by
`7stz_C`, the top squared-error contributor in all 2,304 cells.

## Session: 2026-11-06 — Native error strata

Added `scripts/cluster_scripts/native_error_strata/`, which bins the packed native
OOF predictions by fine sequence separation and final structure distance at all
48 layers, and adds a CAMEO per-protein view with a protein-by-protein claims
table. Job `23613749` confirmed the distances match the probes' training targets.
New figures say final structure distance, because the target is OpenFold's own
prediction; canonical columns keep their names. The 552-protein table cannot be
rebuilt until the ECOD final structures return. `.npz` files and built pages stay
outside the repository.

## Session: 2026-11-06 — Native XGBoost error strata

`native_error_strata/` now takes `NATIVE_ERROR_STRATA_PROBE` and
`NATIVE_ERROR_STRATA_COHORT`, with OLS as the default. `native_strata_xgboost.sbatch`
runs the strata for native `shared_xgboost_base256_fixed_s4` on the 154 CAMEO
proteins, because the ECOD final structures are unavailable. Job `23618658` reconciled
7,392 stored rows and 81,312 published per-protein subgroup rows. Layer 47 pooled MAE
was 1.29 Å against 2.16 Å for OLS on the same 153 proteins without `7stz_C`. The OLS
6–7 Å short read does not replicate: it holds in 17/149 proteins, against 129/149 for
OLS. Rebuilt OLS pages stayed byte-identical (native) or differed only in inert
comparison code (protein). The user decided against an XGBoost transfer run.

## Session: 2026-11-06 — Diagnostic workflows moved

`cross_layer_transfer_all_layers/` and `native_error_strata/` moved under
`scripts/cluster_scripts/diagnostics/`, with their tests in `diagnostics/tests/`.
Earlier entries keep the old paths. Flat deployment is unchanged. The replay worker and
aggregator now differ from the CAMEO run's code by one import path line each;
`all_layer_transfer_common.py` is still byte-identical, and the run's exact files are
in `e1b9d30`.

## Session: 2026-11-06 — Transfer follow-ups and report

Added `scripts/cluster_scripts/diagnostics/transfer_followups/`, which holds the
mechanistic breakdown, ablation comparison, gain versus direction, chain position,
and triangle violation experiments, and
`delta_files/analysis/all_layer_transfer_and_triangle_report_v1/REPORT.md`.
Tables and text reports are in
`delta_files/diagnostic_experiments/transfer_followups_cameo_v1/`; `.npz` shards stay on
Delta. These first ran as scratch scripts. Job `23624510` ran the moved code: all five
reports matched line for line, and layer 47 of both replays matched array for array.
Per-protein strata explain the shape of the violation curve but overstate its level,
and rescaling recovers 12% of transfer loss within layers 16–47.

## Session: 2026-11-07 — Result pages tracked

At the user's request, the published result pages are now tracked:
`delta_files/diagnostic_plots/cross_layer_transfer_all_layers_cameo/results_page.html` and
the native and XGBoost cohort and protein pages under
`delta_files/diagnostic_plots/native_error_strata*/`. Each is the published copy; the
strata page bodies match their builds byte for byte. The transfer page's image paths drop
`figures/` so they resolve beside its PNGs.

## Session: 2026-11-08 — ECOD copy found on PACE; Globus batch files

The PI's copy of thayes's ECOD tree is on PACE Phoenix at
`/storage/cedar/cedar0/cedarp-gkrishnan46-0/ecod/`. Its top level matches the Delta listing
from Nov 3 (`miscellaneous/required_paths_2026-11-03/remote_context.txt`): the same 9
directories and 11 files, with the same file sizes. It also has `alignments/` and
`logs_TRI_END_FIX/`, which Delta had already lost. The contents of the subdirectories have
not been checked. `miscellaneous/ecod_pace_transfer/` holds the 400 cohort IDs and Globus CLI
batch files for copying only the cohort's pair blocks (`representation_saves`) and layer-47
PDBs back to `/work/hdd/bfna/ikhire/thayes/ecod/`.

### Update: ECOD predicted PDBs restored to Delta

The PI's copy of ECOD `openfold_reps_outputs_sm/` came from PACE by Globus. It arrived
flattened into `thayes/ecod/` and was moved into
`/work/hdd/bfna/ikhire/thayes/ecod/experiments/openfold_reps_outputs_sm/`, the original
layout. It has 19,200 folders: the 400 cohort IDs from `datasets.md` × layers 0–47. Each
holds one non-empty `predictions/{ID}_model_1_ptm_unrelaxed.pdb`. The 100 layer-47 PDBs that
also exist locally (`vizfold-foundation/extract_pair_reps/sample_ecod_proteins/`) match by
MD5. Not yet copied: pair blocks (`representation_saves`) and `domain_pdbs/`. `datasets.md`
is updated.

### Update: Delta data docs brought up to date (2026-11-09)

Checked Delta directly. Since Nov 8 the only new ECOD data in `ikhire/thayes/` is the
PACE copy of `openfold_reps_outputs_sm/`. Its layer-47 PDBs are byte-identical (`cmp`) to
all 305 complete rescued `representations_layers_save_0_47` PDBs.
`docs/cluster/delta_data_inventory.md` now splits data that is missing from Delta but on
PACE (pair blocks, alignments, `domain_pdbs/`, raw ablation runs) from data that is truly
lost, and its to-do list is refreshed. Code still hard-codes the old
`bfna/thayes/ecod` roots; not yet changed. `datasets.md` lists the verified CAMEO backup
paths. `docs/project_status.md` and `docs/cluster/README.md` no longer say that ECOD is
unavailable. `miscellaneous/ecod_pace_transfer/README.md` describes the batch files.

### Update: which ECOD PDB copy to use; temporary AGENTS.md reminder (2026-11-09)

`datasets.md` and the inventory now say outright that the complete PACE-restored
`openfold_reps_outputs_sm/` is the only ECOD PDB copy to use. The rescued per-protein
`..._representations_layers_save_0_47/` copy is partial (305/400) and kept only as a
cross-check. Also recorded: the user plans to copy all ECOD representations and alignments
from PACE to `ikhire/thayes/ecod/`. `AGENTS.md` has a temporary section reminding agents
that scripts still use the old `bfna/thayes/ecod` roots; delete it once they are
repointed. CAMEO code keeps reading the original bekh paths.

## Session: 2026-11-10 — Triangle-null figure typography

Regenerated all 10 current null-triangle figures (PDF and PNG) under
`delta_files/regression_5fold_v1/analysis/null_triangles_5fold_v1/figures/`
with the main publication font scale, larger labels/legends, spaced layouts,
and fewer numeric y-axis ticks. All figures were visually checked; analysis
tables and results are unchanged. `AGENTS.md` now requires large, readable
publication typography and uncluttered numeric axes.

Follow-up (same day): null-triangle figures now use font scale 3.0 and 3 pt lines (the
canvases are 2–2.5× wider than the 8.6 in single-panel figures, so 1.75 read too small once
shrunk to the page). Every line-plot y-axis has exactly 5 round ticks with limits snapped to
the data (`five_y_ticks` in `analyze_null_triangles.py`); x-axes run 0–47 with ticks every 10.
Gap plots title each panel by metric; the heatmap uses one shared x-label.

## Session: 2026-11-10 — Manuscript audit and camera-ready prep (`overleaf/draft_7.tex`)

Audited every number in `draft_7.tex` and the supplement body against `delta_files/`
(September 2 source tables, null-triangle tables, layerwise ablation CSVs, fold and XGBoost
manifests). All matched except the Pair Transition forward-ablation drop: the text says
"around 0.5", the 552-protein mean falls 0.91 → 0.18 between boundaries 10 and 20. Left for
the author to decide, along with other wording questions reported in chat. Overleaf commit
`035f38c`: `[main, final]` option, author block, red wrappers and the to-do removed (text
kept), and small mechanical fixes. No LaTeX compiler locally, so the build was not checked.

## Session: 2026-11-13 — arXiv source package

Overleaf commit `e6699e1`: Tyler Hayes gets a `**` footnote, "Work done while at the Georgia
Institute of Technology." (`\setcounter{footnote}{6}` before his `\thanks` gives fnsymbol 7 =
`**`; the counter is reset to 0 before Giri's `\thanks` so that one stays `*`.) Built
`../arxiv_submission/` and `../arxiv_submission.zip` (35 files, 8.4 MB): `main.tex` is
`draft_7.tex` with comments stripped and the NeurIPS checklist removed, plus the supplement body,
`eocd-protein-list.tex`, `neurips_2026.sty`, and only the 26 referenced figures. The builder is a
one-off script, not committed. pdfLaTeX-compatible (inputenc/T1, inline `thebibliography`, PDF/PNG
figures). The local Docker TeX Live build failed because Docker Desktop kept shutting down, so
arXiv's own compile is the first real build. The supplement's code link still points to
anonymous.4open.science.

## Session: 2026-11-13 — Public code release `match-and-correct-evoformer` (local, not yet pushed)

`generate_sept_2_publication_plots.py` gained `--from-source-data` (commit `988af50`): the figure
stage moved into `render_publication_figures()`, and `render_from_source_data()` redraws all
29 figures from `source_data/` without Delta-only inputs. Every committed PNG reproduces byte
for byte when drawn with the matplotlib version that made it. 13 were drawn with 3.11.1 and the
rest (16 bundle figures plus all ablation, null-triangle and PyMOL-grid figures) with 3.10.8,
recorded in each PNG's `Software` tag. Exception: the committed
`supp_figure_all_triangles_violation_fraction_peak_troughs_overlay` (paper Fig. S8) predates the
legend fix. Its legend shows a filled circle for BH-supported extrema; the code (and the plot)
use a filled triangle. The data is unchanged.

The release repo is at `../match-and-correct-evoformer/` (fresh history, MIT). It keeps main's
paths (`scripts/cluster_scripts`, `scripts/multi_protein`, `delta_files/...`), so files are
identical to main apart from scrubbing:
- emails, allocation and `/work`/`/u` paths → `YOUR_EMAIL`, `YOUR_ALLOCATION`, `/path/to/...`
- `delta_bfna` → `DATA_GROUP` env var
- overleaf/ outputs redirected (ablation PDFs → `layerwise_ablation_trajectories/paper_pdfs/`; grid copies dropped)
- the Fig. S8 PNG/PDF and its manifest row replaced with the regenerated version

Bookkeeping files were left out (`runtime.csv`, `model_stability.csv`, `protein_length_effects.csv`,
`triangle_metric_summary.csv`, `edge_model_count_*`, logs). Total size is 265 MB, largest file
54 MB. `scripts/verify_figures.py` passes under 3.10.8 (34/34) and 3.11.1 (13/13) in a fresh
venv from `requirements.txt`. 194 tests pass when `TMSCORE_BINARY` is set; 17 need the
binary. The builder was a one-off scratch script. The stale ablation-inventory test (expected
18 PDFs, the code makes 19) was fixed here and in the release.

Follow-up (same day): published at https://github.com/ishankhire/match-and-correct-evoformer
(public, tag `v1.0` → `df4dbfd`). The paper's Fig. S8 now uses the corrected legend, and the
code-availability link in the supplement and checklist points to the release (Overleaf commit
`efe1aaf`). Main's copy of the Fig. S8 PNG/PDF and its manifest row were synced to match.
`../arxiv_submission.zip` was rebuilt (35 files).

## Session: 2026-11-13 — SMACOF error decomposition (`smacof_error_decomposition_5fold_v1`)

New diagnostic under `scripts/cluster_scripts/diagnostics/smacof_error_decomposition/` (worker,
aggregation, two launchers, parity table, README) with tests in `diagnostics/tests/`. Each decoded
distance matrix is fitted with metric SMACOF (own NumPy, raw stress in Å, classical-MDS start) and the
error against the final structure is split into inconsistent², consistent² and a cross term. The
controls are the triangle experiment's Null A/B on B10, rebuilt through
`null_triangles_replay.build_vectors` and checked against that run's saved per-vector counts. Local
analysis: `scripts/multi_protein/smacof_error_decomposition/analyze_smacof_error_decomposition.py`.
Plan: `docs/plans/smacof_error_decomposition_plan.md`.

Pilot on Delta (layers 0 and 47, full cohort): gate rehearsal `23922131`, then `23922169` (1e-10),
`23922775` (1e-12), `23923418` (1e-13). All gates passed and every run converged; a layer takes 2–7
minutes on 32 CPUs. The stopping tolerance matters for the consistent part of a minority of early-layer
matrices (SMACOF plateaus), not for cohort curves.

Full run (same day): array `23924664` at 1e-10 (cap 200,000) and aggregation `23924666`; all 741,888
runs converged, every gate clean, slowest layer 5m54s on 32 CPUs. Outputs in
`delta_files/diagnostic_experiments/smacof_error_decomposition_5fold_v1/` (`RESULTS.md`,
`sanity_checks.md`, `summary_table.csv`, figures). Observed errors are less inconsistent and more
consistent than both controls at every layer for every probe. Cohort curves are means of squares, so
`7stz_C` dominates the consistent part (up to 64% of the cohort sum); `figures/sensitivity/` and a
RESULTS table give the curves without it. The four large tables are not committed.

## Session: 2026-11-13 — ECOD cohort pair blocks and alignments: PACE → Delta transfers submitted

The Globus CLI (3.44.0) was installed in `~/.globus-cli-venv` and used to submit two transfers from
PACE Phoenix (`6df312ab-ad7c-4bbc-9369-450c82f0cb92`) to NCSA Delta
(`2d66a243-4a3f-4578-9d7f-1935fb5fba8f`), both with `--sync-level checksum`, into
`/work/hdd/bfna/ikhire/thayes/ecod/`:

- Pair blocks, task `a673c23a-dfc8-11f1-96c2-0affc602d875`:
  `miscellaneous/ecod_pace_transfer/pair_blocks.batch`, the 400 cohort folders of
  `experiments/representation_saves/`. All 400 exist on PACE. The whole PACE folder (402 folders;
  the two extras are `000000000` and `000000249`) measures 478.0 GB; each folder holds 48 pair
  blocks and 48 MSA blocks.
- Alignments, task `a72ad97d-dfc8-11f1-849c-0affc602d875`: new
  `miscellaneous/ecod_pace_transfer/alignments.batch`, the 400 cohort folders of `alignments/`
  (PACE has 31,605; each holds `bfd_uniclust_hits.a3m`, `hhsearch_output.hhr`, `mgnify_hits.sto`,
  `uniref90_hits.sto`).

Not copied: `experiments_TRI_END_FIX/` (cohort only, 400 protein folders), the non-cohort
alignments and `experiments/<ID>/` runs, and `domain_pdbs/` (its Globus listing fails with a 502;
`pdbs/` is permission-denied, and `pdbs_latest/` holds the 562 MB `ecod.latest.pdb.tar.gz`).
`datasets.md` and the inventory still say "not on Delta"; update them once the tasks succeed and
the destination is checked.

Follow-up (same day): the analysis also draws Plots 1, 3 and 4 with the mean of per-protein RMS (root
first, then average), which `7stz_C` barely moves, plus `figures/main/error_share_stacked` (per-protein
shares of total², which add to 100%) and `figures/diagnostics/smacof_rmsd_observed_vs_controls`.
`RESULTS.md` gained per-protein tables and a SMACOF vs classical-MDS TM-score table.

Follow-up (2026-11-14): the SMACOF vs classical-MDS TM-score figure is now one panel per probe
(`figures/diagnostics/smacof_vs_classical_tm_score`), replacing the single-panel
`smacof_vs_classical_reconstruction_quality`; its RMSD panel was dropped.

## Session: 2026-11-18 — ECOD inputs back on Delta; docs brought up to date

Both Nov 13 Globus transfers succeeded with no faults (pair and MSA blocks: 400 folders, 38,400
files, 476.4 GB; alignments: 400 folders, 1,600 files, 6.3 GB). Checked on Delta: the 400 cohort
IDs are under `/work/hdd/bfna/ikhire/thayes/ecod/experiments/representation_saves/` and
`/work/hdd/bfna/ikhire/thayes/ecod/alignments/`. Alignments are nested as
`alignments/{ID}/{ID}/`, as on PACE. `/work/hdd/bfna` is at 4.26 TB of a 4.88 TB soft quota.

Docs only; no script was changed. `datasets.md` now gives the ECOD pair block, MSA block, PDB
and alignment paths as plain current paths. `docs/cluster/delta_data_inventory.md` lists the
restored folders, renames "Missing from Delta, on PACE" to "Only on PACE", and drops its finished
to-do items. Also updated: `AGENTS.md` (temporary repoint reminder), `docs/project_status.md`,
`docs/cluster/README.md`, `miscellaneous/ecod_pace_transfer/README.md`, the space line in the
preservation plan, and the stale "ECOD unavailable" notes in the `native_error_strata`,
`cross_layer_transfer_all_layers` and `transfer_followups` runbooks. The Nov 3
`miscellaneous/required_paths_2026-11-03/` pages carry a "historical snapshot" notice, since
their `toDelete` paths are gone.

Decision (user, same day): older scripts that hard-code the purged `bfna/thayes/ecod` root will
not be repointed in bulk; repoint one when it is next run. Only `ECOD_PDB_ROOT` in
`cluster_regression_helpers.py` is on the new root. `AGENTS.md`, `datasets.md`, the status page and
the inventory's "Scripts on the old ECOD root" section say so.

## Session: 2026-11-18 — Per-channel MDS of the pair representation (`per_channel_mds_cameo_v1`)

New probe-free diagnostic under `scripts/cluster_scripts/diagnostics/per_channel_mds/` (maths module,
per-layer worker, aggregation, two launchers, README) with tests in
`scripts/multi_protein/tests/test_per_channel_mds.py`. Each of the 128 channels is symmetrised,
oriented by the sign with lower stress, shifted so its smallest off-diagonal value is zero and embedded
in 3D with `helpers.classical_mds`; one permutation of each channel's values is the null. Reference
rows put the final-structure distances and `|i − j|` through the same MDS, raw and min-shifted. Local
analysis: `scripts/multi_protein/per_channel_mds/analyze_per_channel_mds.py`; the shared linear
probe's numbers are joined from `regression_5fold_v1/shared_ols_base256/geometry_metrics.csv`, not
recomputed.

Run on Delta (154 CAMEO proteins, 48 layers, code `3102531`): array `24124699` (16 CPUs, `16g`) and
aggregation `24124700`; all 49 jobs completed and every gate passed (parity with
`helpers.classical_mds` 1.8e-14, no constant channels). Most layers took about 2 minutes; layers 16
and 47 took 10 and 6 minutes on busy nodes. Submitted without `--mail-user` because
`CLUSTER_NOTICE_EMAIL` is not set on Delta. Outputs in
`delta_files/diagnostic_experiments/per_channel_mds_cameo_v1/`; `tables/channel_metrics.csv.gz`
(129 MB) is not committed.

Results: single channels are far from Euclidean. At layer 47 the channel mean stress is 0.480, against
0.637 for permuted channels, 0.100 for the shared linear probe and 0.078 for min-shifted true
distances (the floor the shift rule allows). The best channel of each protein reaches 0.246. The
channel mean follows the probe's shape (drop over layers 10–20, lowest 0.473 at layer 22) but then
rises to 0.543 at layer 34 before falling again. At layer 0 low stress tracks sequence separation
(across channels r = −0.83 with `|ρ| separation`); from layer 20 it tracks distance (r ≈ −0.7), and
at layer 47 neither (r = −0.31 and −0.08): the lowest-stress layer-47 channels are mostly not
distance-like. About a third of each channel's off-diagonal variance is antisymmetric and discarded.

## Session: 2026-11-18 — Probe layer similarity; all-layer transfer on 552 proteins

Added `scripts/cluster_scripts/diagnostics/probe_layer_similarity/` (compute, figures, launchers,
runbook, tests). It compares the frozen probes across layers: weight cosine for the shared and
sequence-gated linear probes, and per-protein Pearson and Spearman correlation of stored OOF
predictions and of errors for all four probes. Everything is protein-equal; nothing is pooled over
pairs. Job `24125964` (32 min, 7.8 GiB) passed 192/192 MAE parity checks.

Reran the all-layer shared-OLS transfer with `ALL_LAYER_COHORT=full`, no code change (array
`24125962`, aggregation `24125963`; 2,456/2,456 checks). Report:
`delta_files/analysis/probe_layer_similarity_report_v1/REPORT.md`.

Follow-up (same day): `transfer_by_stratum.py` splits the 552-protein transfer by sequence separation
and by final structure distance from the stored shards, protein-equal, as absolute and excess
error (job `24134288`). Table `transfer_by_stratum.csv`, figures 10-13, report section 5.

## Session: 2026-11-29 — main_v5 without the triangle-violation analysis

Created `overleaf_mechanistic_analysis_evoformer/main_v5.tex` and `supplemental_information_v5_body.tex`
from main_v4 and the draft-5 supplement. All triangle-violation methods, results, null models and figures
are removed. Text that still refers to triangle-inequality or geometric-consistency findings is kept in red
for rewriting. Overleaf commit `2548762`.

## Session: 2026-12-01 — ECOD random layer ablations

Added the 32-domain random-mask workflow and a separate three-domain FWD/REV
replay. It preserves inference PDBs, verifies per-layer ablation events and
records both TM-align normalizations. Production requires a passing replay.

## Session: 2026-12-01 — main_v5 reconstruction TM-scores switched to SMACOF

Added `scripts/multi_protein/generate_smacof_tm_score_figures.py`. It reads the observed rows of
`smacof_error_decomposition_5fold_v1/tables/decomposition_per_protein.csv.gz` (TMscore program,
fixed residue correspondence, best of mirror images, vs OpenFold's final prediction) and writes, with
the sept_2 style and bootstrap, `delta_files/publication_plots/smacof_tm_score_v1/`: the main TM-score
figure, the per-probe individual-trajectory figure, a SMACOF stress panel and source tables
(per-protein values, summary, first layer above each TM threshold). All four probes are above 0.5 at
layer 0 (0.54–0.61), above 0.7 by layers 9–15, above 0.9 by layers 34–44, and 0.90–0.97 at layer 47.

Overleaf commit `9bba762`: in `main_v5.tex`, the old classical-MDS figures were deleted and replaced, the
reconstruction Methods paragraph was rewritten (classical-MDS start, SMACOF, TMscore), and the Results
numbers were updated; in the supplement, the TM-score trajectory figure and the stress panel were swapped.
New text is purple (`\newtext`); rewritten stress sentences are red. The supplement's own MDS section
still describes classical MDS with Kabsch alignment.

## Session: 2026-12-02 — Random layer ablations: replay submitted, flagged domain swapped

Replay submitted on Delta (array `24879985`, scoring `24879986`). Production
(`ecod_random_layer_ablation_v1`) now replaces the discontinuous domain
000009122 with a seeded same-class draw of 300–440 residues (000008762); the
other 31 domains' masks are unchanged. The superseded production metadata was
moved to `metadata_superseded_20261202/`. The ten-domain keep/drop decision in
`docs/analysis/suspicious_proteins.md` is now TBD.

## Session: 2026-12-03 — Random layer ablations: replay held, production submitted

Replay finished (288/288 scored) but held on the curve threshold: REV collapse
points differ by up to 0.32 (000001920 k=16; 000008857 k=16–24; MAE 0.042 on
000008857 REV). Templates all match. The historical pipeline is itself
nondeterministic (baseline run1–run3 PDBs differ; old-vs-new ≈ old-vs-old RMSD;
repeat 48-layer ablations vary by up to 0.06 TM), so the user accepted the replay.
The worker now also accepts a `replay_override.json` tied to the held report's
hash; the report itself stays `hold`. Production submitted: array `24908029`
(32 tasks, %8, 2 h), scoring `24908031`. Local copy of replay outputs under
`delta_files/diagnostic_experiments/ecod_triangle_ablation_replay_v1/`.
