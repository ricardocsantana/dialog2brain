#!/bin/bash
# Recompute every number and figure for the paper from the per-run outputs, on CPU.
# Measured target + C4 denoised targets (motion6 = method as described; m24cc5 = stronger),
# plus the old published denoised target for reference. Nothing under outputs/ is overwritten:
# all new files go to outputs/paper and outputs/tables.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; CODE=${CODE:-$ROOT}; PY=${PY:-python}
cd "$ROOT"
export PYTHONPATH="$CODE:$CODE/paper" MPLBACKEND=Agg
TB=outputs/tables; OUT=outputs/paper; POOLED=outputs/tribe_finetune/_pooled3
mkdir -p "$TB" "$OUT"
step() { echo; echo "=================== $* ($(date +%H:%M:%S))"; }

step "1. aggregate per-run metrics -> per-participant tables"
for spec in linear_ridge:linear linear_ridge_motion6:linear_motion6 linear_ridge_c4_motion6:linear_c4_motion6 \
            linear_ridge_c4_m24cc5:linear_c4_m24cc5 tribe_finetune:tribe transfer:transfer; do
  $PY -m dialog2brain.aggregate --input-dir "outputs/${spec%%:*}" --output-dir "$TB" --prefix "${spec##*:}"
done

step "2. every p-value (release families + Holm), per denoised recipe"
for r in c4_motion6 c4_m24cc5 old; do $PY "$CODE/paper/pvalues_c4.py" --recipe $r --tables "$TB"; done

step "3. Table 1"
$PY "$CODE/paper/table1.py" --tables "$TB"

step "4. Paper numbers on all targets"
$PY "$CODE/paper/numbers_b.py"

step "5. state-only / full TRIBE vs every ridge"
$PY "$CODE/paper/state_vs_ridge_all.py"

step "6. C1 Marseille clock ladder (measured + C4)"
$PY "$CODE/paper/c1_all.py"

step "7. C3 held-out participants (measured only)"
$PY "$CODE/c3_summary.py" | tee "$OUT/c3_loso.txt"

step "8. seed-pooled subject maps and gain-over-floor figures"
for T in "" _c4_motion6 _c4_m24cc5 _motion6; do
  for C in dual_audio_tribe_init speaker_state_only speaker_state_only_wide; do
    $PY -m dialog2brain.subject_vertex_maps \
      --condition-dir "outputs/tribe_finetune/$C$T" "outputs/tribe_finetune/$C${T}_seed34" "outputs/tribe_finetune/$C${T}_seed35" \
      --output "$POOLED/$C$T/subject_vertex_maps.npz"
  done
  for F in speaker_state_only:narrow speaker_state_only_wide:wide; do
    $PY -m dialog2brain.plot_encoding_figure --condition-dir "$POOLED/dual_audio_tribe_init$T" \
      --floor-dir "$POOLED/${F%%:*}$T" --output-dir "$POOLED/figure${T:-_measured}_${F##*:}_floor" > /dev/null
  done
done

step "9. map statistics across targets and floors"
$PY "$CODE/paper/maps_compare.py" --pooled "$POOLED"

step "done"
