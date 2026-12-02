#!/bin/bash
#SBATCH --job-name=ablation-rescore
#SBATCH --partition=cpu
#SBATCH --account=bekh-delta-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:35:00
#SBATCH --constraint=work
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$HOME/protein_venv/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
srun python3 -u "$SCRIPT_DIR/ablation_rescore.py" "$@"
