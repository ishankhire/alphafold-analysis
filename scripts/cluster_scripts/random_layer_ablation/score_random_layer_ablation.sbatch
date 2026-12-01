#!/bin/bash
#SBATCH --job-name=ecod-ablation-score
#SBATCH --partition=cpu
#SBATCH --account=bekh-delta-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --constraint=work
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
source ~/protein_venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
srun python3 -u "$SCRIPT_DIR/score_random_layer_ablation.py" "$@"
