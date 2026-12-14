"""Appendix numbers for the gain-over-floor maps, across targets and floors (3 seeds pooled).

Uses the release's own gain_over_floor (paired two-sided t on Fisher-z difference, BH-FDR over
tested cortex). For every (target, floor): % of tested cortex significant, % favouring each side,
17-network mean-delta profile. Across targets: network-profile r, vertex-map r over vertices tested
in both, and the share of one target's significant vertices that are also significant in the other.

    python paper/maps_compare.py --pooled outputs/tribe_finetune/_pooled3
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from dialog2brain.config import load_config
from dialog2brain.plot_encoding_figure import YEO17_LABELS, gain_over_floor
from dialog2brain.tribe_finetune import _load_network_ids

ap = argparse.ArgumentParser()
ap.add_argument("--pooled", type=Path, required=True)
ap.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
args = ap.parse_args()

net = _load_network_ids(load_config(args.config))
cortex = net != 0
SUF = {"measured": "", "c4_motion6": "_c4_motion6", "c4_m24cc5": "_c4_m24cc5", "old_denoised": "_motion6"}
FLOORS = {"narrow": "speaker_state_only", "wide": "speaker_state_only_wide"}


def load(cond):
    p = args.pooled / cond / "subject_vertex_maps.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    return d["corr__all"], d["subjects"]


res, out = {}, {"per_map": {}, "across_targets": {}}
for tgt, suf in SUF.items():
    full = load(f"dual_audio_tribe_init{suf}")
    if full is None:
        continue
    for fl, fcond in FLOORS.items():
        floor = load(f"{fcond}{suf}")
        if floor is None:
            continue
        assert (full[1] == floor[1]).all(), "subject order differs"
        g = gain_over_floor(full[0], floor[0], cortex=cortex, alpha=0.05, fdr_method="bh")
        tested = g.tested
        sig = g.significant & tested
        # per-network mean Fisher-z gain, participant mean, over tested vertices of each network
        dz = np.arctanh(np.clip(full[0], -.999999, .999999)) - np.arctanh(np.clip(floor[0], -.999999, .999999))
        mdz = np.nanmean(dz, axis=0)
        prof = np.array([np.nanmean(mdz[(net == k) & tested]) for k in range(1, 18)])
        res[(tgt, fl)] = dict(sig=sig, tested=tested, mdz=mdz, prof=prof, mean=g.mean_value)
        out["per_map"][f"{tgt}/{fl}"] = {
            "n_subjects": int(full[0].shape[0]),
            "vertices_tested": int(tested.sum()),
            "vertices_significant": int(sig.sum()),
            "pct_significant": round(100 * sig.sum() / tested.sum(), 2),
            "pct_full_beats_floor": round(100 * (sig & (g.mean_value > 0)).sum() / tested.sum(), 2),
            "pct_floor_beats_full": round(100 * (sig & (g.mean_value < 0)).sum() / tested.sum(), 2),
            "networks_with_positive_mean_gain": int((prof > 0).sum()),
            "network_ranking": [YEO17_LABELS[i] for i in np.argsort(-prof)],
            "network_mean_dz": {YEO17_LABELS[i]: round(float(prof[i]), 5) for i in range(17)},
        }

for (a, b) in itertools.combinations(list(res), 2):
    if a[1] != b[1] and a[0] != b[0]:
        continue  # compare targets at fixed floor, or floors at fixed target
    A, B = res[a], res[b]
    both = A["tested"] & B["tested"]
    pos_a, pos_b = A["sig"] & (A["mean"] > 0), B["sig"] & (B["mean"] > 0)
    out["across_targets"][f"{a[0]}/{a[1]} vs {b[0]}/{b[1]}"] = {
        "network_profile_r": round(float(np.corrcoef(A["prof"], B["prof"])[0, 1]), 3),
        "map_r_over_common_tested": round(float(np.corrcoef(A["mdz"][both], B["mdz"][both])[0, 1]), 3),
        "vertices_tested_both": int(both.sum()),
        "pct_of_A_positive_sig_also_sig_in_B": round(100 * (pos_a & pos_b).sum() / max(pos_a.sum(), 1), 1),
        "pct_of_B_positive_sig_also_sig_in_A": round(100 * (pos_a & pos_b).sum() / max(pos_b.sum(), 1), 1),
    }

dst = args.pooled / "maps_compare.json"
dst.write_text(json.dumps(out, indent=2) + "\n")
for k, v in out["per_map"].items():
    print(f"{k:24s} tested {v['vertices_tested']:5d}  sig {v['pct_significant']:5.2f}%  (+{v['pct_full_beats_floor']:.2f} / -{v['pct_floor_beats_full']:.2f})  "
          f"nets>0 {v['networks_with_positive_mean_gain']}/17  top {v['network_ranking'][:3]}")
for k, v in out["across_targets"].items():
    print(f"{k:48s} prof r {v['network_profile_r']:.3f}  map r {v['map_r_over_common_tested']:.3f}  "
          f"nest A->B {v['pct_of_A_positive_sig_also_sig_in_B']}%  B->A {v['pct_of_B_positive_sig_also_sig_in_A']}%")
print("wrote", dst)
