#!/bin/bash
#SBATCH --job-name=ecod-ablation
#SBATCH --partition=gpuA100x4
#SBATCH --account=bfna-delta-gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --constraint=work
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
source ~/protein_venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
task=()
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    task=(--task-index "$SLURM_ARRAY_TASK_ID")
fi
srun python3 -u "$SCRIPT_DIR/run_random_layer_ablation.py" "${task[@]}" "$@"
