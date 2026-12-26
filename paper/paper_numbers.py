"""Rebuild the paper's in-text numbers from the per-run outputs.
Unit everywhere: participant-level Fisher-z mean over runs/folds/seeds; paired two-sided sign-flip.
Writes outputs/paper/*.csv and outputs/paper/PAPER_NUMBERS.md. Run from the repository root."""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from dialog2brain.compare_conditions import paired_permutation

OUT = Path("outputs/paper"); OUT.mkdir(exist_ok=True)
SUF = {"measured": "", "old_denoised": "_motion6", "c4_motion6": "_c4_motion6", "c4_m24cc5": "_c4_m24cc5"}
TARGETS = ("measured", "c4_motion6", "c4_m24cc5", "old_denoised")
REF = Path("../berzelius_reference/dialog2brain-release/scratch/full/table_full.csv")
md = []
def say(s=""): print(s); md.append(s)
rng = np.random.default_rng(0)

def signflip(d, n=100000):
    d = np.asarray(d); flips = rng.choice([-1, 1], size=(n, len(d)))
    return ((np.abs((flips * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1)

def describe(x):
    x = np.asarray(x); ci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return dict(n=len(x), mean=x.mean(), median=np.median(x), lo=ci[0], hi=ci[1],
                dz=x.mean() / x.std(ddof=1), pos=int((x > 0).sum()), p=signflip(x))
fmt = lambda r: (f"{r['mean']:+.4f} (median {r['median']:+.4f}, CI [{r['lo']:+.4f}, {r['hi']:+.4f}], "
                 f"d_z={r['dz']:.2f}, {r['pos']}/{r['n']}, p={'<.001' if r['p'] < .001 else f'{r[chr(112)]:.3f}'})")

# ---------- per-subject z from raw metrics.csv (any output dir), seeds pooled ----------
def subj_z(globpat, eval_state="all", metric="vertexwise_correlation", network="all"):
    fs = glob.glob(globpat)
    if not fs: return None
    m = pd.concat([pd.read_csv(f) for f in fs])
    m = m[(m.metric == metric) & (m.network.astype(str) == str(network)) & (m.eval_state == eval_state)]
    return np.arctanh(m.value.clip(-.999999, .999999)).groupby(m.subject).mean()

def contrast(a, b, label, out):
    a, b = a.align(b, join="inner"); r = describe((a - b).values)
    r.update(label=label, r_a=np.tanh(a.mean()), r_b=np.tanh(b.mean())); out.append(r)
    say(f"- {label}: r {r['r_a']:.4f} vs {r['r_b']:.4f}, Δz {fmt(r)}")
    return r

T = "outputs/tribe_finetune"
full = {"measured": f"{T}/dual_audio_tribe_init*/fold-*/metrics.csv"}
def cond(name, ds):  # 3 seeds: name, name_seed34, name_seed35 ; motion6 variants
    return f"{T}/{name}{SUF[ds]}{{,_seed34,_seed35}}/fold-*/metrics.csv"
def g(name, ds, **kw):
    suf = SUF[ds]
    fs = [f for s in ("", "_seed34", "_seed35") for f in glob.glob(f"{T}/{name}{suf}{s}/fold-*/metrics.csv")]
    m = pd.concat([pd.read_csv(f) for f in fs])
    es, met, net = kw.get("eval_state", "all"), kw.get("metric", "vertexwise_correlation"), str(kw.get("network", "all"))
    m = m[(m.metric == met) & (m.network.astype(str) == net) & (m.eval_state == es)]
    return np.arctanh(m.value.clip(-.999999, .999999)).groupby(m.subject).mean()

rows = []
say("# Paper numbers on measured, C4 motion6, C4 m24cc5 and the old published denoised target (2026-12-06)\n")
say("## B1. Full model − speaker-state-only TRIBE (3 seeds, whole brain)")
for ds in TARGETS:
    contrast(g("dual_audio_tribe_init", ds), g("speaker_state_only", ds), f"{ds}: full − state", rows)

say("\n## B2. Full − state by network group (Yeo-17 network averages)")
GROUPS = {"visual {1,2}": [1, 2], "auditory {4}": [4], "visual+auditory {1,2,4}": [1, 2, 4],
          "language {14,17}": [14, 17], "lang/DMN/control {11-17}": list(range(11, 18))}
for ds in TARGETS:
    say(f"\n{ds}:")
    for name, nets in GROUPS.items():
        f = sum(np.tanh(g("dual_audio_tribe_init", ds, metric="yeo17_network_average_correlation", network=k)) for k in nets) / len(nets)
        s = sum(np.tanh(g("speaker_state_only", ds, metric="yeo17_network_average_correlation", network=k)) for k in nets) / len(nets)
        contrast(np.arctanh(f), np.arctanh(s), f"{ds} {name}", rows)

say("\n## B3. Dual vs merged audio (TRIBE init, 3 seeds)")
for ds in TARGETS:
    for es in ("all", "comprehension", "production"):
        contrast(g("dual_audio_tribe_init", ds, eval_state=es), g("merged_audio_tribe_init", ds, eval_state=es), f"{ds} [{es}] dual − merged", rows)

say("\n## B4. MLP state floor (speaker_state_only_wide)")
for ds in TARGETS:
    contrast(g("dual_audio_tribe_init", ds), g("speaker_state_only_wide", ds), f"{ds}: full − wide-MLP state", rows)

say("\n## B5. Frozen backbone (projectors+readout trained, trunk frozen; 3 seeds)")
for ds in TARGETS:
    suf = SUF[ds]
    fr = subj_z(f"outputs/tribe_frozen/dual_audio_tribe_init_frozen{suf}_seed*/fold-*/metrics.csv")
    contrast(g("dual_audio_tribe_init", ds), fr, f"{ds}: fine-tuned − frozen", rows)
    contrast(fr, g("speaker_state_only", ds), f"{ds}: frozen − state", rows)

say("\n## B6. Long-context FIR ridge")
for ds in TARGETS:
    tag = SUF[ds]
    for lag in ("fir41", "fir101"):
        for c in sorted(Path(f"outputs/linear_ridge_{lag}{tag}").glob("*")):
            z = subj_z(f"{c}/fold-*/metrics.csv")
            if z is None: continue
            base = subj_z(f"outputs/linear_ridge{tag}/{c.name}/fold-*/metrics.csv")
            contrast(g("dual_audio_tribe_init", ds), z, f"{ds}: TRIBE full − {lag} ridge [{c.name}]", rows)
            if base is not None: contrast(z, base, f"{ds}: {lag} − standard ridge [{c.name}]", rows)

pd.DataFrame(rows).to_csv(OUT / "contrasts.csv", index=False)

# ---------- nested / silent-scan table from scan_scores.csv ----------
say("\n## B7. Nested controls (fused design, 3 seeds), all TRs and silent-scan TRs")
MODEL = {"fuse_state_only": "state", "fuse_state_text": "state+text", "fuse_state_all": "state+all",
         "fuse_conftext": "state+conftext", "fuse_confall": "state+confall", "fuse_parttext": "state+parttext"}
recs = []
for f in [f for f in glob.glob("outputs/tribe_nested_*/*/fold-*/scan_scores.csv") if "marseille" not in f]:
    run = Path(f).parts[-3]; m = re.match(r"(.+?)(_c4_motion6|_c4_m24cc5|_motion6)?_seed(\d+)$", run)
    s = pd.read_csv(f); s["model"] = MODEL[m.group(1)]; s["target"] = {v: k for k, v in SUF.items()}[m.group(2) or ""]; s["seed"] = int(m.group(3))
    recs.append(s)
S = pd.concat(recs, ignore_index=True)
# "language" is Yeo ids {14, 17} (TempPar, DefaultB) and exists only for the state and state+all models
# on the measured and C4 targets.
# "nets_15_17" (DefaultC, DefaultB) is the region an earlier version mislabelled as language.
S["roi"] = S.roi.map({"all": "whole", "lang_14_17": "language", "lang_15_17": "nets_15_17", "aud_4": "auditory"})
S.loc[S.n_clean < 30, "z_clean"] = np.nan
long = pd.concat([S[S.k == 2].assign(mask="all", z=S.z_all), S[S.k == 2].assign(mask="silent2", z=S.z_clean),
                  S[S.k == 3].assign(mask="silent3", z=S.z_clean)])
say(f"seeds per model: {long.groupby('model').seed.unique().map(sorted).to_dict()}")
sub = long.groupby(["target", "mask", "roi", "model", "subject"]).z.mean()
CON = [("state+text", "state"), ("state+all", "state"), ("state+all", "state+text"), ("state+conftext", "state"),
       ("state+confall", "state"), ("state+parttext", "state"), ("state+parttext", "state+conftext")]
HAVE = set(sub.index.droplevel("subject"))
nest = []
for t in TARGETS:
    for roi in ("whole", "language", "nets_15_17", "auditory"):
        for mk in ("all", "silent2", "silent3"):
            for a, b in CON:
                if not {(t, mk, roi, a), (t, mk, roi, b)} <= HAVE:
                    continue
                d = (sub.loc[(t, mk, roi, a)] - sub.loc[(t, mk, roi, b)]).dropna()
                nest.append(dict(target=t, roi=roi, mask=mk, contrast=f"{a} - {b}", diff=d.mean(), pos=f"{(d > 0).sum()}/{len(d)}", p=signflip(d.values)))
N = pd.DataFrame(nest); N.to_csv(OUT / "nested_table.csv", index=False)
# the reference table predates the label fix: its "language" is networks {15, 17}
ref = pd.read_csv(REF).replace({"roi": {"language": "nets_15_17"}}).set_index(["target", "roi", "mask", "contrast"]) if REF.exists() else None
cell = lambda r: f"{r['diff']:+.4f} ({r['pos']}, {'p<.001' if r['p'] < .001 else f'p={r[chr(112)]:.3f}'})"
flips = []
for t in TARGETS:
    for roi in ("whole", "language", "nets_15_17", "auditory"):
        have = dict.fromkeys(N[(N.target == t) & (N.roi == roi)].contrast)
        if not have:
            continue
        say(f"\n**{t} / {roi}** (new; October value in brackets)\n\n| contrast | all TRs | silent ±2 s | silent ±3 s |\n|---|---|---|---|")
        for c in have:
            cells = []
            for mk in ("all", "silent2", "silent3"):
                r = N[(N.target == t) & (N.roi == roi) & (N["mask"] == mk) & (N.contrast == c)].iloc[0]
                s = cell(r)
                if ref is not None and (t, roi, mk, c) in ref.index:
                    o = ref.loc[(t, roi, mk, c)]; s += f" [{o['diff']:+.4f}, p={o['p']:.3f}]"
                    if (o["p"] < .05) != (r["p"] < .05): flips.append(f"{t}/{roi}/{mk}: {c}: {o['p']:.3f} -> {r['p']:.3f}")
                cells.append(s)
            say(f"| {c} | " + " | ".join(cells) + " |")
say("\nSignificance changes vs October (p<.05 crossing):"); [say(f"- {x}") for x in flips] or say("- none")
(OUT / "NUMBERS_B.md").write_text("\n".join(md) + "\n")
