"""Context-matched state baselines (paper: "Speaker State Alone" and "Stimulus Gains Beyond Speaker State").

With a 41 s FIR window, does a linear speaker-state model match the TRIBE state model, and do
linear stimuli then add anything beyond state? Participant-level Fisher-z means (TRIBE: 3 seeds
pooled; ridge is deterministic), two-sided paired sign-flip test, 499,999 resamples, uncorrected.
Run from the repository root:  python paper/context_matched.py
"""
from __future__ import annotations

import glob
import zlib

import numpy as np
import pandas as pd
from scipy import stats

SUF = {"measured": "", "c4_motion6": "_c4_motion6", "c4_m24cc5": "_c4_m24cc5"}
SEEDS = ("", "_seed34", "_seed35")
z = lambda r: np.arctanh(np.clip(r, -.999999, .999999))


def metrics(files):
    m = pd.concat([pd.read_csv(f) for f in files])
    m = m[(m.metric == "vertexwise_correlation") & (m.network.astype(str) == "all") & (m.eval_state == "all")]
    return z(m.value).groupby(m.subject).mean()


def ridge(window, cond, t):
    return metrics(glob.glob(f"outputs/linear_ridge{window}{SUF[t]}/{cond}/fold-*/metrics.csv"))


def tribe(cond, t):
    return metrics([f for s in SEEDS for f in glob.glob(f"outputs/tribe_finetune/{cond}{SUF[t]}{s}/fold-*/metrics.csv")])


def test(label, a, b):
    a, b = a.align(b, join="inner")
    d = (a - b).values
    p = stats.permutation_test((d,), lambda x, axis: np.mean(x, axis=axis), permutation_type="samples",
                               n_resamples=499_999, alternative="two-sided",
                               random_state=zlib.crc32(label.encode()) % 9973).pvalue
    return dict(contrast=label, dz=d.mean(), pos=int((d > 0).sum()), n=len(d), p=p)


AUDIO, STATE, ALL = "audio_operator+audio_participant", "speaker_state", "audio_operator+audio_participant+text_without_tags+video"
rows = []
for t in SUF:
    st41 = ridge("_fir41", STATE, t)
    rows.append(dict(target=t, **test(f"TRIBE state - ridge state, 41 s [{t}]", tribe("speaker_state_only", t), st41)))
    rows.append(dict(target=t, **test(f"ridge audio - ridge state, 41 s [{t}]", ridge("_fir41", AUDIO, t), st41)))
    if t == "measured":
        rows.append(dict(target=t, **test(f"ridge all - ridge state, 41 s [{t}]", ridge("_fir41", ALL, t), st41)))
    rows.append(dict(target=t, **test(f"TRIBE full - TRIBE state [{t}]", tribe("dual_audio_tribe_init", t), tribe("speaker_state_only", t))))
R = pd.DataFrame(rows)
print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
