#!/bin/bash
# Rebuild outputs/tables/paper_pvalues.csv (CPU only: permutation tests on
# per-participant vectors).
#SBATCH --job-name=d2b_pvalues
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
python build_pvalues.py
