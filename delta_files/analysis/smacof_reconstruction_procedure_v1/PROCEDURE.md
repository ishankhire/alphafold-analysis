# How the SMACOF reconstructions and their TM-scores were made

This explains, step by step, what produced the reconstruction TM-scores and stresses in
`main_v5.tex` (Figure `main_figure_03_tm_score_smacof`, the supplement's per-protein
trajectories and the SMACOF stress panel). It is written so you can write the Methods yourself.
Everything here was checked against the code that ran:

- SMACOF and stress: `scripts/cluster_scripts/diagnostics/smacof_error_decomposition/smacof_error_decomposition_common.py`
- Per-protein pipeline: `.../smacof_error_decomposition/smacof_error_decomposition.py` (`fit_vector`)
- Classical MDS and TM-score: `scripts/cluster_scripts/cluster_regression_helpers.py`
  (`classical_mds`, `compute_mds_tm_score`, `optimize_tm_score_alignment`, `compute_tm_score`)
- Results: `delta_files/diagnostic_experiments/smacof_error_decomposition_5fold_v1/`
  (run on Delta, array `23924664`, aggregation `23924666`)

The run covers 4 probes × 48 layers × 552 proteins = **105,984 reconstructions**.

---

## 0. The input: one decoded distance matrix per probe, protein and layer

For a given probe and layer, every unordered residue pair $(i, j)$ of a protein has one predicted
distance $\hat d_{ij}$ (in Å). It comes from the probe's **out-of-fold** prediction: for the
shared, sequence-gated and XGBoost probes the protein was in the held-out fold; for the
per-protein probe the pair was in the held-out fold of that protein's pairs. The probe input
is $[Z_{ij} \,\|\, Z_{ji}]$, so there is exactly one prediction per unordered pair, and the
matrix $\hat D$ is symmetric with zeros on the diagonal by construction.

Nothing is fitted in this step. The predictions are the ones cached by the canonical
regressions (`regression_5fold_v1`).

## 1. Clip negative predictions to zero

A linear probe can predict a negative distance. Every $\hat d_{ij} < 0$ is set to 0:

$$\hat d_{ij} \leftarrow \max(\hat d_{ij}, 0).$$

This is rare: on average 0.16% of a matrix's pairs are negative, but 70% of the
105,984 matrices have at least one. Nothing else is done to the matrix:
no rescaling, no normalization, no symmetrization beyond what is already there.

## 2. Classical MDS gives the starting structure

Classical (Torgerson) MDS turns a distance matrix into coordinates in one step, with no
iteration:

1. Square every entry: $\hat D^{(2)}_{ij} = \hat d_{ij}^{\,2}$.
2. Double-center it: $B = -\tfrac12 J \hat D^{(2)} J$, where $J = I - \tfrac1n \mathbf 1 \mathbf 1^\top$.
   In code this is "subtract the row mean and the column mean, add back the grand mean,
   multiply by −½". If $\hat D$ were the exact distance matrix of a 3D point cloud, $B$ would
   be that cloud's Gram matrix $X X^\top$ (inner products after centering), with rank 3.
3. Eigen-decompose $B$ and keep the three largest eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$
   and their eigenvectors $q_1, q_2, q_3$.
4. The coordinates are $X^{(0)} = [\,q_1 \; q_2 \; q_3\,]\,\mathrm{diag}(\sqrt{\lambda_1}, \sqrt{\lambda_2}, \sqrt{\lambda_3})$.
   A negative eigenvalue among the top three is set to 0 first (that axis collapses).

**Why classical MDS is not the end point.** Decoded distances are noisy, so $\hat D$ is not
exactly the distance matrix of any 3D structure. $B$ then has more than three non-zero
eigenvalues, some of them negative. Classical MDS keeps the top three and throws the rest away.
That gives the best rank-3 fit to $B$, which is a matrix of *double-centered squared* distances.
It is not the best fit to the distances themselves: squaring weights long distances heavily, and
the discarded eigenvalues spread error over all pairs. SMACOF fixes this by fitting the
distances directly.

## 3. SMACOF refines the structure to fit the distances directly

### What it minimizes

SMACOF ("Scaling by MAjorizing a COmplicated Function", de Leeuw 1977) finds 3D coordinates
$X = (x_1, \dots, x_n)$ that minimize the **raw stress**

$$\sigma(X) = \sum_{i<j} \bigl(\hat d_{ij} - d_{ij}(X)\bigr)^2, \qquad d_{ij}(X) = \lVert x_i - x_j \rVert .$$

So it asks: "what 3D point set has pairwise distances as close as possible, in Å², to the
decoded ones?" Details of the version used:

- **Metric** SMACOF: the decoded distances are used as they are. (Non-metric SMACOF would only
  try to keep their rank order.)
- **Unweighted**: every pair counts equally (all weights $w_{ij} = 1$). Long and short pairs are
  not treated differently, and large proteins simply have more pairs.
- **Raw** stress in Å²: the objective is not normalized during fitting.
- **One start**, the classical-MDS coordinates from step 2 (centered). There are no random
  restarts.

### The update (Guttman transform)

Stress is hard to minimize directly because $d_{ij}(X)$ is a square root. SMACOF builds, at the
current $X$, a simple quadratic function that lies on or above $\sigma$ everywhere and touches it
at $X$ (a "majorizer"), then jumps to that quadratic's minimum. Because the quadratic is above
$\sigma$ and equal to it at $X$, the jump can never increase $\sigma$: **every iteration lowers
stress or leaves it unchanged.** With unit weights the jump has a closed form, the
*Guttman transform*:

$$X^{\text{new}} = \frac{1}{n}\, \mathbf B(X)\, X,$$

$$\mathbf B(X)_{ij} = -\frac{\hat d_{ij}}{d_{ij}(X)} \;\; (i \ne j,\; 0 \text{ if } d_{ij}(X)=0), \qquad
\mathbf B(X)_{ii} = -\sum_{j \ne i} \mathbf B(X)_{ij}.$$

Intuitively, each point $i$ moves to the average of where every other point $j$ "wants" it to be:
along the current direction from $j$ to $i$, at the decoded distance $\hat d_{ij}$ from $j$.
Pairs currently too close push apart; pairs too far pull together.

### When it stops

After each iteration, the relative drop in stress is computed:
$$r = \frac{\sigma_{\text{old}} - \sigma_{\text{new}}}{\sigma_{\text{old}}}.$$
The fit stops when $r \le 10^{-10}$ (one step lowered stress by at most one part in $10^{10}$),
or when the fit is exact (stress below $10^{-24}$ of $\sum_{i<j}\hat d_{ij}^{\,2}$), or after
200,000 iterations.

**All 105,984 fits converged** by the relative criterion; none hit the cap. The median fit took
182 iterations (90th percentile 648, 99th 1,948, maximum 18,765). Early layers take longer
(median 425 at layer 0) than late layers (127 at layer 47), because their decoded distances are
less consistent.

Tolerance was tested in pilots at $10^{-10}$, $10^{-12}$ and $10^{-13}$ on layers 0 and 47. It
changes the cohort curves negligibly; it only matters for a minority of early-layer matrices
where SMACOF reaches a long, flat plateau.

### What SMACOF guarantees, and what it doesn't

- **It is never worse than classical MDS on raw stress.** Since it starts from the classical
  solution and each step can only lower stress, this holds by construction. The run also checks
  it on every matrix as a gate (it passed on all of them). In practice SMACOF raw stress is a
  median 60% of the classical-MDS raw stress (10th–90th percentile 37%–74%). The mean normalized
  stress drops from 0.134 to 0.095.
- **It finds a local minimum, not necessarily the global one.** Stress is non-convex. Starting
  from classical MDS is the standard way to land in a good basin, but this is a design choice, not
  a guarantee.
- **The scale is automatically right.** At a converged SMACOF solution the fitted distances
  satisfy $\sum \hat d_{ij}\, d_{ij}(X) = \sum d_{ij}(X)^2$: the reconstruction is not
  systematically larger or smaller than the decoded distances. This was checked: the ratio is
  1.000 for every matrix.
- **Orientation and handedness are arbitrary.** Distances do not change under rotation,
  translation or mirror reflection, so the reconstruction is only defined up to those. Step 5
  deals with this.

## 4. Normalized stress: the geometric-consistency measure

After fitting, the reported measure is

$$\text{normalized stress} = \sqrt{\frac{\sum_{i<j}\bigl(\hat d_{ij} - d_{ij}(X)\bigr)^2}{\sum_{i<j} \hat d_{ij}^{\,2}}} .$$

This is "RMS mismatch between decoded and reconstructed distances, divided by the RMS decoded
distance". It is 0 only if the decoded distances are exactly realizable as a 3D structure, and it
does not depend on the units or overall size of the protein. It measures **how far the decoded
distances are from being geometrically consistent in 3D**. It says nothing about whether they
match the true structure: a probe could decode a perfectly consistent but wrong structure and get
stress 0. Accuracy against the structure is what the TM-score in step 5 measures.

This is the same formula the old supplement used for classical-MDS stress, with SMACOF's distances
in place of classical MDS's.

## 5. TM-score against OpenFold's final prediction

**Reference.** The C$_\alpha$ coordinates of OpenFold's own unablated, zero-recycle final
prediction for that protein. This is the same structure whose distances the probes were trained to
predict. It is not the experimental structure. So this TM-score asks "how much of OpenFold's
final fold can be recovered from layer ℓ's pair representation", not "how good is the structure".

**Residue correspondence is fixed.** Residue $i$ of the reconstruction is matched to residue $i$
of the reference. There is no sequence or structural alignment step. This is why the **TMscore**
program is the right tool rather than **TM-align**. TM-align would search for its own residue
matching, which is unnecessary here, since the matching is known, and could pair the wrong residues
and inflate the score.

**The score.** For a given superposition (rotation + translation) of the reconstruction onto the
reference,

$$\text{TM} = \frac{1}{L}\sum_{i=1}^{L} \frac{1}{1 + (e_i / d_0)^2},\qquad
d_0 = 1.24\,(L - 15)^{1/3} - 1.8,$$

where $e_i$ is the distance between residue $i$ in the two structures after superposition and
$L = n$ is the protein length. (The code uses $\max(L, 16)$ inside the cube root and
$d_0 \ge 0.5$ Å; this only matters for very short chains, and the shortest protein in the
cohort has 30 residues.) The TM-score is the **maximum** of this over superpositions.
1 is identical, and above 0.5 usually means the same fold.

**How the superposition is found.**
1. Both structures are centered and written as C$_\alpha$-only PDB traces with residues numbered
   1…n, so the TMscore program matches them by index.
2. The standard TMscore executable (Zhang & Skolnick 2004) searches for the superposition that
   maximizes TM-score. This is a heuristic search: it is the standard tool, but it does not
   guarantee the global optimum.
3. The rotation and translation it returns are applied to the original double-precision
   coordinates, because PDB files round to 0.001 Å, and the TM-score is recomputed with the
   formula above.
4. The plain least-squares (Kabsch) superposition is also scored, and the better of the two is
   kept, so the result is never below the Kabsch-based score.

**Mirror images.** A rotation cannot turn a structure into its mirror image, and the
reconstruction's handedness is arbitrary (step 3). So steps 1–4 are run twice, once on the
reconstruction and once on it with its z-coordinate negated, and the **higher** TM-score is
kept.

This scorer is identical to the one used for the October 2026 classical-MDS refresh. Only the
coordinates being scored changed, from classical MDS to SMACOF.

## 6. From per-protein values to the curves in the paper

For each probe and layer, the plotted value is the **protein-equal mean** over the 552 proteins:
each protein counts once, whatever its length. The band is a 95% paired-protein bootstrap
interval: the 552 proteins are resampled with replacement 2,000 times with a fixed seed, and the
same resample is used at every layer and for every probe. The bands are therefore pointwise but
consistent across layers. Plotting code: `scripts/multi_protein/generate_smacof_tm_score_figures.py`.

---

## Numbers you may want in the Methods or Results

| Quantity | Value |
|---|---|
| Reconstructions | 105,984 (4 probes × 48 layers × 552 proteins) |
| Protein length | 30–794 residues (median 180) |
| Negative predictions clipped | 0.16% of pairs on average; ≥1 in 70% of matrices |
| SMACOF stopping rule | relative stress decrease ≤ 1e-10 per iteration; cap 200,000 |
| Converged | 105,984 / 105,984 |
| Iterations | median 182; 99th percentile 1,948; max 18,765 |
| SMACOF / classical raw stress | median 0.60 (10th–90th percentile 0.37–0.74) |
| Mean normalized stress | classical MDS 0.134 → SMACOF 0.095 (all probes and layers pooled) |
| Mean TM-score, layer 0 | 0.54 (shared linear) – 0.61 (per-protein) |
| Mean TM-score, layer 47 | 0.90 (shared linear) – 0.97 (XGBoost) |
| First layer with mean TM > 0.7 | per-protein 9, XGBoost 11, shared linear 15, sequence-gated 15 |
| First layer with mean TM > 0.9 | per-protein 34, XGBoost 35, sequence-gated 42, shared linear 44 |

## Suggested citations

- Classical MDS: Torgerson (1952), `torgerson1952` in `main_v2_additional.bib`.
- SMACOF: de Leeuw (1977), "Applications of convex analysis to multidimensional scaling",
  `deleeuw1977` (added for main_v5). Borg & Groenen, *Modern Multidimensional Scaling* (2005),
  is the standard textbook reference if you want one more.
- TM-score and the TMscore program: Zhang & Skolnick (2004), `zhangskolnick2004`.
- Fold threshold of 0.5: Xu & Zhang (2010), `xu2010`.

## Easy mistakes when writing it up

- Don't write "TM-align" for this score. It is TMscore with residues matched by index. TM-align
  is what the **ablation** experiments use against experimental structures (`zhang2005tmalign`).
- The reference is OpenFold's **final prediction**, not the experimental PDB structure.
- Stress is minimized **unweighted** and in Å². Only the reported number is normalized.
- "SMACOF is never worse than classical MDS" is true **for stress**, by construction. It is not
  guaranteed for TM-score. In practice the mean SMACOF TM-score is higher than the mean
  classical-MDS TM-score at all 192 probe–layer combinations, by +0.03 to +0.13.
- The TMscore superposition search is heuristic, and SMACOF finds a local minimum. Neither is a
  global optimum, so if you say "optimal", say "locally" or describe it as a search.
