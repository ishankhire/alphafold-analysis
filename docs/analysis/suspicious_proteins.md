# Suspicious proteins

Proteins among the 554 (CAMEO + ECOD) whose inputs or scoring need a caveat.
All are ECOD domains. Found 2026-12-02 while auditing the
[full-domain ablation rescoring](../../scripts/cluster_scripts/ablation_rescore/README.md).

## Discontinuous domains predicted as one fused chain

Each domain is two or three segments of its parent chain, separated by 17–174
residues that belong to other domains. The FASTA given to OpenFold joins the
segments into one sequence, so OpenFold bonds residues that are 5.6–31 Å apart
in the native structure. An internal `TER` between the segments in the
experimental PDB made TM-align read only the first segment. The full-domain
release fixes the scoring.

| Domain | Class | Segments (missing residues between) | Native → predicted junction CA–CA | Baseline TM, truncated → full domain |
|---|---|---|---|---|
| 000000464 | β | A6–120, A295–329 (174) | 11.1 → 3.7 Å | 0.760 → 0.898 |
| 000002735 | α | B386–487, B521–543 (33) | 21.7 → 3.9 Å | 0.763 → 0.850 |
| 000004796 | α | A146–445, A473–502 (27) | 10.1 Å native | 0.895 → 0.985 |
| 000007068 | α+β | A146–449, A467–479 (17) | 26.9 Å native | 0.948 → 0.948 |
| 000008710 | α/β | A1–261, A291–355 (29) | 25.1 → 4.0 Å | 0.791 → 0.987 |
| 000008876 | α/β | A10–327, A389–444 (61) | 6.6 → 3.9 Å | 0.849 → 0.999 |
| 000009122 | α/β | A9–322, A438–533 (115) | 10.7 → 3.9 Å | 0.764 → 0.992 |
| 001291870 | α | A15–625, A646–779, A808–856 (20, 28) | 31.3 and 23.5 Å native | 0.747 → 0.957 |
| 001349406 | β | B254–389, B414–424 (24) | 5.6 → 4.1 Å | 0.897 → 0.964 |
| 001843702 | α/β | A31–359, A484–556 (124) | 26.1 → 4.2 Å | 0.815 → 0.989 |

Baseline TM is the zero-recycle global baseline (`global__baseline_global_layers_0_to_47.csv`).
For 000004796, 000007068 and 001291870 the FASTA has 1–12 residues the
structure lacks, so the predicted junction distance was not measured.

**Decision: TBD.** Whether to keep, drop or rerun these ten in the existing
analyses is open (a 2026-12-02 "keep all ten" decision was reopened). The
random layer ablation production cohort replaced its one sampled flagged domain,
000009122, with 000008762; see the
[workflow README](../../scripts/cluster_scripts/random_layer_ablation/README.md).

## Unresolved

- **001312438**: no `TER`, but residue numbering jumps 411 → 618 and the FASTA
  has only 30 residues more than the structure. It may be a fused discontinuous
  domain too. Needs a sequence alignment against the structure.

## Already excluded

- **000196893** and **001681437**: layer-0 pair tensor and coordinate counts
  disagree (an expected missing `X` residue), so they are excluded from the probe
  analyses (552 of 554 proteins). They remain in the ablation figures.
