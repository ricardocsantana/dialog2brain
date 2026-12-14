#!/bin/bash
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -J zada9
#SBATCH --output=logs/zada9-%A_%a.out
#SBATCH --error=logs/zada9-%A_%a.err
set -eo pipefail
cd /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain-release
export PYTHONPATH=$PWD
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python zada_ridge.py --fold ${SLURM_ARRAY_TASK_ID} --models state9 state9+text_split --out outputs/zada_ridge9_2026-12-11
