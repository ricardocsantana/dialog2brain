"""Table 2 of the paper: every control margin, on the measured target and both C4 targets.

Each cell is a paired participant-level Fisher-z difference (condition - control), tested with the
paper's two-sided sign-flip permutation test (499,999 resamples). Holm correction runs across every
test in the table (one family: "does the adapted model add something beyond each control?").
Run from the repository root:  python paper/table2.py
"""
from __future__ import annotations

import glob
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dialog2brain.compare_conditions import _holm

OUT = Path("outputs/paper"); OUT.mkdir(parents=True, exist_ok=True)
SUF = {"measured": "", "c4_motion6": "_c4_motion6", "c4_m24cc5": "_c4_m24cc5"}
MSUF = {"measured": "marseille", "c4_motion6": "marseille_c4_motion6", "c4_m24cc5": "marseille_c4_m24cc5"}
SEEDS = ("", "_seed34", "_seed35")
z = lambda r: np.arctanh(np.clip(r, -.999999, .999999))


def metrics(files, state="all", dataset=None):
    if not files:
        return None
    m = pd.concat([pd.read_csv(f) for f in files])
    if dataset is not None:
        m = m[m.dataset == dataset]
    m = m[(m.metric == "vertexwise_correlation") & (m.network.astype(str) == "all") & (m.eval_state == state)]
    return z(m.value).groupby(m.subject).mean()


def tribe(cond, t, root="outputs/tribe_finetune"):
    return metrics([f for s in SEEDS for f in glob.glob(f"{root}/{cond}{SUF[t]}{s}/fold-*/metrics.csv")])


def scans(prefix, t, roi="all", col="z_all", root="outputs/tribe_nested_fused"):
    fs = [f for s in (33, 34, 35) for f in glob.glob(f"{root}/{prefix}{SUF[t]}_seed{s}/fold-*/scan_scores.csv")]
    if not fs:
        return None
    m = pd.concat([pd.read_csv(f) for f in fs])
    m = m[(m.k == 2) & (m.roi == roi)]
    if col == "z_clean":
        m = m[m.n_clean >= 30]
    return m.groupby("subject")[col].mean()


def mscans(cond, t, col="z_all", roi="all", root="outputs/tribe_nested_fused_marseille"):
    # Marseille nested models use the NeuroEngage fused design (state merged into the text slot, text kept);
    # the clock-only model has every input withheld and comes from the clock ladder (tribe_nested_marseille).
    fs = [f for s in (33, 34, 35) for f in glob.glob(f"{root}/{cond}_{MSUF[t]}_seed{s}/fold-*/scan_scores.csv")]
    m = pd.concat([pd.read_csv(f) for f in fs]); m = m[m.roi == roi]
    # no minimum-TR filter: Marseille blocks are ~60 TRs, as in c1_contrasts.py
    return m.groupby("subject")[col].mean()


def transfer(cond, t):
    c = cond if t == "measured" else f"{cond}{SUF[t]}"
    return metrics(glob.glob(f"outputs/transfer/{c}/fold-*/metrics.csv"), dataset=MSUF[t]) if glob.glob(f"outputs/transfer/{c}") else None


def mstate(t):
    return metrics(glob.glob(f"outputs/tribe_finetune/speaker_state_only_{MSUF[t]}/fold-*/metrics.csv"), dataset=MSUF[t])


# (section, label, function t -> (condition vector, control vector))
ROWS = [
    ("NeuroEngage: beyond speaker state", None, None),
    ("", "Full $-$ state-only (separate fit)", lambda t: (tribe("dual_audio_tribe_init", t), tribe("speaker_state_only", t))),
    ("", "Full $-$ state-only, MLP state projector", lambda t: (tribe("dual_audio_tribe_init", t), tribe("speaker_state_only_wide", t))),
    ("", "State+stimuli $-$ state, one model", lambda t: (scans("fuse_state_all", t), scans("fuse_state_only", t))),
    ("", "\\quad silent scans, whole cortex", lambda t: (scans("fuse_state_all", t, col="z_clean"), scans("fuse_state_only", t, col="z_clean"))),
    ("", "\\quad silent scans, auditory", lambda t: (scans("fuse_state_all", t, "aud_4", "z_clean"), scans("fuse_state_only", t, "aud_4", "z_clean"))),
    ("", "\\quad silent scans, language", lambda t: (scans("fuse_state_all", t, "lang_15_17", "z_clean"), scans("fuse_state_only", t, "lang_15_17", "z_clean"))),
    # The confederate's stream alone (words, audio, video) on silent scans: the paper cites it in the
    # text, so it is corrected with the rest of the table.
    ("", "\\quad silent scans, auditory, confederate stream only", lambda t: (scans("fuse_confall", t, "aud_4", "z_clean", root="outputs/tribe_nested_conf"), scans("fuse_state_only", t, "aud_4", "z_clean"))),
    ("", "Full $-$ state-only, unseen participants", lambda t: (tribe("dual_audio_tribe_init_loso", t, "outputs/tribe_loso"), tribe("speaker_state_only_loso", t, "outputs/tribe_loso")) if t == "measured" else (None, None)),
    ("", "Ridge: audio $-$ state-only", lambda t: (metrics(glob.glob(f"outputs/linear_ridge{SUF[t]}/audio_operator+audio_participant/fold-*/metrics.csv")),
                                                  metrics(glob.glob(f"outputs/linear_ridge{SUF[t]}/speaker_state/fold-*/metrics.csv")))),
    ("", "Ridge: audio $-$ state, nested", lambda t: (metrics(glob.glob(f"outputs/linear_ridge_nested_single{SUF[t]}/speaker_state+audio_operator+audio_participant/fold-*/metrics.csv")),
                                                     metrics(glob.glob(f"outputs/linear_ridge{SUF[t]}/speaker_state/fold-*/metrics.csv")))),
    ("NeuroEngage: what adaptation updates", None, None),
    ("", "Fine-tuned $-$ frozen pretrained weights", lambda t: (tribe("dual_audio_tribe_init", t),
                                                               metrics([f for s in (33, 34, 35) for f in glob.glob(f"outputs/tribe_frozen/dual_audio_tribe_init_frozen{SUF[t]}_seed{s}/fold-*/metrics.csv")]))),
    ("Marseille", None, None),
    ("", "Our-init fine-tune $-$ state-only", lambda t: (transfer("best_weights_finetune_marseille", t), mstate(t))),
    ("", "TRIBE-init fine-tune $-$ state-only", lambda t: (transfer("tribe_weights_train_marseille", t), mstate(t))),
    ("", "State $-$ clock only", lambda t: (mscans("fuse_state_only", t), mscans("slot_clock_only", t, root="outputs/tribe_nested_marseille"))),
    ("", "State+stimuli $-$ state, one model", lambda t: (mscans("fuse_state_all", t), mscans("fuse_state_only", t))),
    ("", "\\quad silent scans, whole cortex", lambda t: (mscans("fuse_state_all", t, "z_clean"), mscans("fuse_state_only", t, "z_clean"))),
    ("", "\\quad silent scans, auditory", lambda t: (mscans("fuse_state_all", t, "z_clean", "aud_4"), mscans("fuse_state_only", t, "z_clean", "aud_4"))),
    ("", "\\quad silent scans, language", lambda t: (mscans("fuse_state_all", t, "z_clean", "lang_15_17"), mscans("fuse_state_only", t, "z_clean", "lang_15_17"))),
]

recs = []
section = ""
for sec, label, fn in ROWS:
    if fn is None:
        section = sec
        continue
    for t in SUF:
        a, b = fn(t)
        if a is None or b is None:
            continue
        a, b = a.align(b, join="inner")
        d = (a - b).values
        p = stats.permutation_test((d,), lambda x, axis: np.mean(x, axis=axis), permutation_type="samples",
                                   n_resamples=499_999, alternative="two-sided",
                                   random_state=zlib.crc32(f"{label}{t}".encode()) % 9973).pvalue
        recs.append(dict(section=section, row=label, target=t, dz=d.mean(), pos=int((d > 0).sum()), n=len(d), p=p))
R = pd.DataFrame(recs)
R["p_holm"] = _holm(list(R.p))
R["stars"] = R.p_holm.map(lambda q: "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "")
R.to_csv(OUT / "table2.csv", index=False)

lines = []
for sec, label, fn in ROWS:
    if fn is None:
        section = sec
        lines += ([r"\midrule"] if lines else []) + [rf"\multicolumn{{4}}{{l}}{{\textit{{{sec}}}}} \\"]
        continue
    cells = []
    for t in SUF:
        r = R[(R.section == section) & (R.row == label) & (R.target == t)]
        cells.append("---" if r.empty else f"${r.dz.iloc[0]:+.3f}${r.stars.iloc[0]}")
    lines.append(f"{label} & " + " & ".join(cells) + r" \\")
(OUT / "table2_body.tex").write_text("\n".join(lines) + "\n")
pd.set_option("display.width", 200)
print(R.assign(dz=R.dz.round(4), p=R.p.map("{:.2g}".format), p_holm=R.p_holm.map("{:.2g}".format)).to_string(index=False))
print(f"\n{len(R)} tests, Holm over all")
