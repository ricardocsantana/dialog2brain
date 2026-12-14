#!/bin/bash
# Arrhenius variant of run_array.sbatch: no Miniforge module, call the env python directly.
#   sbatch --array=0-N%K slurm/run_array_arrhenius.sbatch MANIFEST.csv [--config ...]
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python run_manifest_row.py "$@"
