#!/bin/bash
# Robustness map: the denoised gain-over-floor contrast recomputed against the
# capacity-matched (wide-projector) floor instead of the narrow one. Writes to
# its own output dir so the paper's Figure 2 is left untouched.
#SBATCH --job-name=d2b_wide_map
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

python -m dialog2brain.subject_vertex_maps \
  --condition-dir outputs/tribe_finetune/speaker_state_only_wide_motion6

python -m dialog2brain.plot_encoding_figure \
  --condition-dir outputs/tribe_finetune/dual_audio_tribe_init_motion6 \
  --floor-dir outputs/tribe_finetune/speaker_state_only_wide_motion6 \
  --output-dir outputs/tribe_finetune/dual_audio_tribe_init_motion6/figure_wide_floor
