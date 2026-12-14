#!/bin/bash
# End-to-end reproduction, submitted as three dependent Slurm arrays.
#
#   ./reproduce.sh              # submit everything
#   ./reproduce.sh --analyse    # skip the jobs, just rebuild tables/tests/figure
#                               # from outputs that already exist
#
# The transfer array is gated on the fine-tuning array: three of its conditions
# start from checkpoints the fine-tuning jobs produce.
set -euo pipefail
cd "$(dirname "$0")"

BEST_CONDITION=dual_audio_tribe_init   # tribe.best_architecture in configs/paper.yaml

analyse() {
  echo "== aggregating (per-participant and per-fold tables) =="
  python -m dialog2brain.aggregate --input-dir outputs/linear_ridge   --prefix linear
  python -m dialog2brain.aggregate --input-dir outputs/tribe_finetune --prefix tribe
  python -m dialog2brain.aggregate --input-dir outputs/transfer       --prefix transfer

  echo "== significance tests =="
  python build_pvalues.py

  echo "== cortical map =="
  python -m dialog2brain.subject_vertex_maps --condition-dir "outputs/tribe_finetune/${BEST_CONDITION}"
  python -m dialog2brain.plot_encoding_figure --condition-dir "outputs/tribe_finetune/${BEST_CONDITION}"

  echo
  echo "Tables  -> outputs/tables/"
  echo "P-values -> outputs/tables/paper_pvalues.csv"
  echo "Figure   -> outputs/tribe_finetune/${BEST_CONDITION}/figure/"
}

if [[ "${1:-}" == "--analyse" ]]; then
  analyse
  exit 0
fi

echo "== checking data and splits =="
python -m dialog2brain.validate_data > outputs/validate_data.json
python -m dialog2brain.build_splits          # fails if the tracked folds do not regenerate

echo "== building manifests =="
for family in linear_ridge tribe_finetune transfer; do
  python -m dialog2brain.manifest --family "${family}" --output "outputs/${family}_manifest.csv"
done

last_row() { echo $(( $(wc -l < "$1") - 2 )); }

linear=$(sbatch --parsable --array=0-$(last_row outputs/linear_ridge_manifest.csv) \
  slurm/run_array.sbatch outputs/linear_ridge_manifest.csv)
tribe=$(sbatch --parsable --array=0-$(last_row outputs/tribe_finetune_manifest.csv)%8 \
  slurm/run_array.sbatch outputs/tribe_finetune_manifest.csv)
transfer=$(sbatch --parsable --array=0-$(last_row outputs/transfer_manifest.csv)%8 \
  --dependency=afterok:"${tribe}" \
  slurm/run_array.sbatch outputs/transfer_manifest.csv)

echo "linear=${linear}  tribe=${tribe}  transfer=${transfer}"
echo "When all three finish:  ./reproduce.sh --analyse"
