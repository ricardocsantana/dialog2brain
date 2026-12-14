"""Clock-only control. Marseille nested ladder, measured target, 3 seeds x 10 folds.
Participant-level Fisher-z mean of whole-brain per-scan correlation (scan_scores.csv, roi=all), paired sign-flip."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(0); md = []
def say(s=""): print(s); md.append(s)
def signflip(d, n=100000):
    f = rng.choice([-1, 1], size=(n, len(d)))
    return ((np.abs((f * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1)
ps = lambda p: "<.001" if p < .001 else f"{p:.3f}"
O = "outputs/tribe_nested_marseille"
TGT = {"measured": "marseille", "c4_motion6": "marseille_c4_motion6", "c4_m24cc5": "marseille_c4_m24cc5"}
def load(cond, col, tgt):
    fs = [f for s in (33, 34, 35) for f in glob.glob(f"{O}/{cond}_{TGT[tgt]}_seed{s}/fold-*/scan_scores.csv")]
    m = pd.concat([pd.read_csv(f) for f in fs]); m = m[m.roi == "all"]
    return len(fs), m.groupby("subject")[col].mean()
C = ["slot_clock_only", "slot_state_only", "slot_av_nostate", "slot_state_av", "slot_state_confederate"]
PAIRS = [("slot_state_only", "slot_clock_only"), ("slot_av_nostate", "slot_clock_only"), ("slot_state_av", "slot_clock_only"),
         ("slot_state_av", "slot_av_nostate"), ("slot_state_av", "slot_state_only"), ("slot_state_confederate", "slot_state_only")]
rows = []
for tgt in TGT:
  for col, lab in (("z_all", "all TRs"), ("z_clean", "silent-scan (clean) TRs")):
    say(f"## Marseille {tgt}, {lab}\n")
    S = {}
    for c in C:
        n, S[c] = load(c, col, tgt); say(f"- {c}: r={np.tanh(S[c].mean()):.4f} (n_sub={len(S[c])}, folds-files={n})")
    say()
    for a, b in PAIRS:
        x, y = S[a].align(S[b], join="inner"); d = (x - y).values; p = signflip(d)
        rows.append(dict(target=tgt, trs=col, a=a, b=b, r_a=np.tanh(x.mean()), r_b=np.tanh(y.mean()), dz=d.mean(), d_z=d.mean()/d.std(ddof=1), pos=int((d>0).sum()), n=len(d), p=p))
        say(f"- {a} − {b}: Δz {d.mean():+.4f}, d_z={d.mean()/d.std(ddof=1):.2f}, {(d>0).sum()}/{len(d)}, p={ps(p)}")
    say()
pd.DataFrame(rows).to_csv("outputs/paper/c1_clock.csv", index=False)
Path("outputs/paper/C1_CLOCK.md").write_text("# Clock-only control (Marseille; measured, C4 motion6, C4 m24cc5)\n\n" + "\n".join(md) + "\n")
