#!/bin/bash
# Run a manifest as a Slurm array: one array task per manifest row.
#
#   sbatch --array=0-69   slurm/run_array.sbatch outputs/linear_ridge_manifest.csv
#   sbatch --array=0-149%8 slurm/run_array.sbatch outputs/tribe_finetune_manifest.csv
#   sbatch --array=0-69%8  slurm/run_array.sbatch outputs/transfer_manifest.csv
#
# All three families use a GPU: the TRIBE runs obviously, and the linear
# baselines because himalaya's per-vertex hyperparameter search runs on the
# torch_cuda backend (set `linear.backend: numpy` in the config to fall back to
# CPU -- correct, but far slower).
#SBATCH --job-name=dialog2brain
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# Set your own allocation here, or pass it on the command line:
#   sbatch --account=YOUR_ALLOCATION --array=... slurm/run_array.sbatch ...
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00

set -eo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: sbatch --array=0-N[%K] slurm/run_array.sbatch MANIFEST.csv [--eval-only]" >&2
  exit 2
fi

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
python run_manifest_row.py "$@"
