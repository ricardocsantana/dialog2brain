"""Run the release's build_pvalues.py (unchanged families, tests and Holm correction) with the
denoised arm pointed at a C4 target instead of the published motion6 target.

The measured-target families (main, above_chance, speaker_state, margin) are identical for every
recipe; only the `denoised` and `margin_denoised` families change. Run from the outputs root:

    python paper/pvalues_c4.py --recipe c4_motion6     # the paper's denoised target from now on
    python paper/pvalues_c4.py --recipe c4_m24cc5      # stronger denoising (24 motion + 5 aCompCor)
    python paper/pvalues_c4.py --recipe old            # the published (uint8, no high-pass) target
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import build_pvalues as bp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--recipe", choices=("c4_motion6", "c4_m24cc5", "old"), required=True)
ap.add_argument("--tables", type=Path, default=Path("outputs/tables"))
args = ap.parse_args(ARGV)


def remap(x, rec):
    if isinstance(x, tuple):
        return tuple(remap(v, rec) for v in x)
    if not isinstance(x, str) or rec == "old":
        return x
    return {
        "dialog2brain_motion6": f"dialog2brain_{rec}",
        "marseille_denoised": f"marseille_{rec}",
        "tribe_weights_train_marseille_denoised": f"tribe_weights_train_marseille_{rec}",
        "best_weights_finetune_marseille_denoised": f"best_weights_finetune_marseille_{rec}",
    }.get(x, x)


if args.recipe != "old":
    bp.SOURCES = {**bp.SOURCES, "linear_motion6": f"linear_{args.recipe}_subject_means.csv"}
    bp.COMPARISONS = remap(bp.COMPARISONS, args.recipe)
    bp.MARGINS = remap(bp.MARGINS, args.recipe)

out = args.tables / f"paper_pvalues_{args.recipe}.csv"
sys.argv = [sys.argv[0], "--tables", str(args.tables), "--output", str(out)]
bp.main()
