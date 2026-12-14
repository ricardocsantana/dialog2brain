"""Speaker-state-only TRIBE vs every ridge baseline, and full TRIBE vs every ridge.
Participant-level Fisher-z mean (3 TRIBE seeds pooled; ridge is deterministic), paired two-sided sign-flip."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
rng = np.random.default_rng(0); T = "outputs/tribe_finetune"; md = []
def say(s=""): print(s); md.append(s)
def signflip(d, n=100000):
    flips = rng.choice([-1, 1], size=(n, len(d)))
    return ((np.abs((flips * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1)
def z(files):
    m = pd.concat([pd.read_csv(f) for f in files])
    m = m[(m.metric == "vertexwise_correlation") & (m.network.astype(str) == "all") & (m.eval_state == "all")]
    return np.arctanh(m.value.clip(-.999999, .999999)).groupby(m.subject).mean()
SUF = {"measured": "", "old_denoised": "_motion6", "c4_motion6": "_c4_motion6", "c4_m24cc5": "_c4_m24cc5"}
def tribe(name, ds):
    suf = SUF[ds]
    return z([f for s in ("", "_seed34", "_seed35") for f in glob.glob(f"{T}/{name}{suf}{s}/fold-*/metrics.csv")])
rows = []
say("# State-only TRIBE and full TRIBE vs ridge baselines (whole brain, all TRs)\n")
for ds in ("measured", "c4_motion6", "c4_m24cc5", "old_denoised"):
    rdir = f"outputs/linear_ridge{SUF[ds]}"
    say(f"## {ds}  (ridge dir {rdir})")
    for mname in ("speaker_state_only", "dual_audio_tribe_init"):
        a = tribe(mname, ds)
        for c in sorted(p for p in Path(rdir).iterdir() if p.is_dir()):
            fs = glob.glob(f"{c}/fold-*/metrics.csv")
            if not fs: continue
            x, y = a.align(z(fs), join="inner"); d = (x - y).values
            ci = stats.t.interval(.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)); p = signflip(d)
            rows.append(dict(target=ds, tribe=mname, ridge=c.name, r_tribe=np.tanh(x.mean()), r_ridge=np.tanh(y.mean()),
                             dz_mean=d.mean(), lo=ci[0], hi=ci[1], d_z=d.mean() / d.std(ddof=1), pos=int((d > 0).sum()), n=len(d), p=p))
            say(f"- {mname} − ridge[{c.name}]: r {np.tanh(x.mean()):.4f} vs {np.tanh(y.mean()):.4f}, Δz {d.mean():+.4f} "
                f"CI [{ci[0]:+.4f},{ci[1]:+.4f}], d_z={d.mean()/d.std(ddof=1):.2f}, {(d>0).sum()}/{len(d)}, p={'<.001' if p<.001 else f'{p:.3f}'}")
pd.DataFrame(rows).to_csv("outputs/paper/state_vs_ridge.csv", index=False)
Path("outputs/paper/STATE_VS_RIDGE.md").write_text("\n".join(md) + "\n")
