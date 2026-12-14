#!/bin/bash
# Seed-pooled version of the denoised gain-over-floor map. The figures have
# always been single-seed while the tables pool three, which makes the
# "percent of cortex surviving FDR" statistic noisier than it needs to be --
# and that statistic is what the narrow-vs-capacity-matched floor comparison
# turns on. This rebuilds the per-subject maps over all 3 seeds for the model
# and both floors, then re-runs the contrast against each floor.
#
# Everything lands under outputs/tribe_finetune/_pooled3/ so the published
# single-seed figure/ directories are left exactly as they are.
#SBATCH --job-name=d2b_pooled_maps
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

POOLED=outputs/tribe_finetune/_pooled3

for CONDITION in dual_audio_tribe_init_motion6 speaker_state_only_motion6 speaker_state_only_wide_motion6; do
  python -m dialog2brain.subject_vertex_maps \
    --condition-dir "outputs/tribe_finetune/${CONDITION}" \
                    "outputs/tribe_finetune/${CONDITION}_seed34" \
                    "outputs/tribe_finetune/${CONDITION}_seed35" \
    --output "${POOLED}/${CONDITION}/subject_vertex_maps.npz"
done

# Same contrast against each floor, so narrow vs capacity-matched is compared
# at identical seed pooling.
python -m dialog2brain.plot_encoding_figure \
  --condition-dir "${POOLED}/dual_audio_tribe_init_motion6" \
  --floor-dir     "${POOLED}/speaker_state_only_motion6" \
  --output-dir    "${POOLED}/figure_narrow_floor"

python -m dialog2brain.plot_encoding_figure \
  --condition-dir "${POOLED}/dual_audio_tribe_init_motion6" \
  --floor-dir     "${POOLED}/speaker_state_only_wide_motion6" \
  --output-dir    "${POOLED}/figure_wide_floor"
