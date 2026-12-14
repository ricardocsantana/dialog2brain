"""Clock floor: is there a schedule/clock floor in NeuroEngage? Marseille is the positive control.

Four routes, applied to the paper's own model
(dual_audio_tribe_init, seed 33, 10-fold run CV) and data:
  A. empty input  -- the fitted model with every modality's PROJECTED token zeroed (exactly what
                     training-time modality dropout feeds), so only positional/readout structure is left.
  B. mismatched   -- run i's full-model prediction scored against run j's BOLD (same participant,
                     aligned by TR index). Captures whatever the model gets from structure common to runs.
  C. stereotypy   -- model-free: a run's BOLD vs the mean of that participant's other runs, aligned
                     by TR index (NE also by position within the 100-TR window).
  D. clock-only   -- ridge on a raised-cosine basis over position-in-window, no stimulus at all,
                     same CV folds as the paper.
A and B need the NE checkpoints (kept for this); C and D run on both corpora.
Equivalence (NE): TOST, H0 |floor| >= 0.02 Fisher-z, participant level.
Usage: python c2_floor.py            (from dialog2brain-release/, on a GPU node)
Writes outputs/c2_floor/{per_run.csv, summary.md}. Nothing else is written; no predictions kept."""
from __future__ import annotations
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import stats
from torch.utils.data import DataLoader
import dialog2brain.tribe_finetune as tf
from dialog2brain.config import load_config
from dialog2brain.linear_ridge import _load_split
from dialog2brain.metrics import vertex_correlations

OUT = Path("outputs/c2_floor"); OUT.mkdir(parents=True, exist_ok=True)
config = load_config(Path("configs/paper.yaml"))
DUR = int(config["tribe"].get("window_trs", 100))
CLIP = 0.999999
rows = []

def zmean(y, p):
    r = vertex_correlations(y, p); r = r[np.isfinite(r)]
    return float(np.mean(np.arctanh(np.clip(r, -CLIP, CLIP))))

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------------- A + B: NeuroEngage model floors ----------------
spec = tf._condition(config, "dual_audio_tribe_init")
modalities = list(spec["modalities"]); model_modalities = [tf._model_name(m) for m in modalities]
orig_project = tf._project_modality
def zero_project(model, batch, modality, width, reference):
    return torch.zeros_like(orig_project(model, batch, modality, width, reference))

ne_pred, ne_y = defaultdict(dict), defaultdict(dict)   # subject -> run -> array (valid TRs only)
for fold in range(10):
    ckpt = Path(f"outputs/tribe_finetune/dual_audio_tribe_init/fold-{fold}/best.ckpt")
    split = _load_split(tf._split_file(config, "dialog2brain", None), fold)
    subjects = {s: i for i, s in enumerate(sorted({k.subject for keys in split.values() for k in keys}))}
    test = tf._pad_runs(tf.load_runs(config, "dialog2brain", split["test"], modalities), DUR)
    ds = tf.WindowDataset(test, tf.make_windows(test, DUR, int(config["tribe"].get("stride_trs", DUR))), subjects, DUR, 0)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, collate_fn=tf.collate)
    model = tf.build_model(model_modalities, test[0].y.shape[1], DUR, len(subjects), audio_fusion=spec.get("audio_fusion"))
    module = tf.lightning_module(model, lr=1e-4, total_steps=1, train_state="all")
    tf.load_checkpoint_strict(module, ckpt); module.to("cuda")
    full = tf.predict_runs(module, loader, test)
    tf._project_modality = zero_project
    try:
        empty = tf.predict_runs(module, loader, test)
    finally:
        tf._project_modality = orig_project
    ref = pd.read_csv(ckpt.parent / "metrics.csv")
    ref = ref[(ref.metric == "vertexwise_correlation") & (ref.network.astype(str) == "all") & (ref.eval_state == "all")].set_index("run").value
    for run, pf, pe in zip(test, full, empty):
        v = run.valid[: run.n_timepoints]; y = run.y[: run.n_timepoints][v]
        zf, ze = zmean(y, pf[v]), zmean(y, pe[v])
        rows.append(dict(corpus="NE", route="full", subject=run.key.subject, run=run.key.id, z=zf, check_vs_metrics=float(np.tanh(zf) - ref.get(run.key.id, np.nan))))
        rows.append(dict(corpus="NE", route="A_empty", subject=run.key.subject, run=run.key.id, z=ze))
        ne_pred[run.key.subject][run.key.id] = pf[v].astype(np.float16); ne_y[run.key.subject][run.key.id] = y.astype(np.float32)
    log(f"fold {fold}: {len(test)} runs, max |r - metrics.csv| = {np.nanmax([abs(r['check_vs_metrics']) for r in rows if r['route']=='full']):.2e}")
    del module, model; torch.cuda.empty_cache()

for s in ne_pred:
    ids = sorted(ne_pred[s])
    for i in ids:
        zs = []
        for j in ids:
            if i == j: continue
            n = min(len(ne_pred[s][i]), len(ne_y[s][j]))
            zs.append(zmean(ne_y[s][j][:n], ne_pred[s][i][:n].astype(np.float32)))
        if zs: rows.append(dict(corpus="NE", route="B_mismatched", subject=s, run=i, z=float(np.mean(zs))))
del ne_pred
log("A/B done")

# ---------------- C + D: model-free routes, both corpora ----------------
def all_runs(dataset):
    split = _load_split(tf._split_file(config, dataset, None), 0)
    keys = split["train"] + split["validation"] + split["test"]
    return {r.key.id: r for r in tf.load_runs(config, dataset, keys, [])}

def cosine_basis(pos, length, n=12):
    centers = np.linspace(0, length - 1, n); width = 2 * (length - 1) / (n - 1)
    d = np.abs(pos[:, None] - centers[None]) / width * np.pi * 2
    return np.where(d < np.pi, (np.cos(d) + 1) / 2, 0.0)

for corpus, dataset in (("NE", "dialog2brain"), ("MAR", "marseille")):
    runs = all_runs(dataset)
    by_subj = defaultdict(list)
    for rid, r in runs.items(): by_subj[r.key.subject].append(rid)
    get = lambda rid: (runs[rid].y[: runs[rid].n_timepoints], runs[rid].valid[: runs[rid].n_timepoints])
    # C. stereotypy, aligned by TR index within run
    for s, ids in by_subj.items():
        for i in ids:
            others = [get(j)[0] for j in ids if j != i]
            if not others: continue
            yi, vi = get(i); n = min([len(yi)] + [len(o) for o in others])
            rows.append(dict(corpus=corpus, route="C_stereotypy_run", subject=s, run=i, z=zmean(yi[:n][vi[:n]], np.mean([o[:n] for o in others], 0)[vi[:n]])))
    if corpus == "NE":  # also by position within the model's 100-TR window
        for s, ids in by_subj.items():
            segs = [(i, k, get(i)[0][k * DUR:(k + 1) * DUR]) for i in ids for k in range(len(get(i)[0]) // DUR)]
            for a, (i, k, seg) in enumerate(segs):
                rest = np.mean([sg for b, (_, _, sg) in enumerate(segs) if b != a], 0)
                rows.append(dict(corpus=corpus, route="C_stereotypy_window", subject=s, run=f"{i}#{k}", z=zmean(seg, rest)))
    # D. clock-only ridge over position-in-window, paper folds
    for fold in range(10):
        split = _load_split(tf._split_file(config, dataset, None), fold)
        def design(ids):
            X, Y = [], []
            for k in ids:
                y, v = get(k.id); pos = np.arange(len(y)) % DUR
                X.append(cosine_basis(pos, DUR)[v]); Y.append(y[v])
            return X, Y
        Xtr, Ytr = design(split["train"] + split["validation"]); X = np.vstack(Xtr); Y = np.vstack(Ytr)
        X1 = np.column_stack([X, np.ones(len(X))]); lam = 1.0 * np.eye(X1.shape[1]); lam[-1, -1] = 0
        W = np.linalg.solve(X1.T @ X1 + lam, X1.T @ Y)
        for k in split["test"]:
            y, v = get(k.id); pos = np.arange(len(y)) % DUR
            p = np.column_stack([cosine_basis(pos, DUR), np.ones(len(y))]) @ W
            rows.append(dict(corpus=corpus, route="D_clock_only", subject=k.subject, run=k.id, z=zmean(y[v], p[v])))
    log(f"{corpus}: C/D done")

df = pd.DataFrame(rows); df.to_csv(OUT / "per_run.csv", index=False)
subj = df.groupby(["corpus", "route", "subject"]).z.mean()
lines = ["# C2 clock/schedule floor (participant-level Fisher z; r = tanh of the mean)\n",
         "| corpus | route | n | floor r | 95% CI (z) | floor / full | TOST p (|z|<0.02) | p(z>0.02) |", "|---|---|---|---|---|---|---|---|"]
full_ne = subj.loc[("NE", "full")]
for (corpus, route), s in subj.groupby(level=[0, 1]):
    x = s.values; n = len(x); se = x.std(ddof=1) / np.sqrt(n); m = x.mean()
    lo, hi = m - stats.t.ppf(.975, n - 1) * se, m + stats.t.ppf(.975, n - 1) * se
    p_up = stats.t.cdf((m - 0.02) / se, n - 1); p_lo = 1 - stats.t.cdf((m + 0.02) / se, n - 1)
    share = f"{m / full_ne.mean():.1%}" if corpus == "NE" and route != "full" else ""
    lines.append(f"| {corpus} | {route} | {n} | {np.tanh(m):.4f} | [{lo:+.4f}, {hi:+.4f}] | {share} | {max(p_up, p_lo):.2g} | {1 - stats.t.cdf((m - 0.02) / se, n - 1):.2g} |")
e = (full_ne - subj.loc[("NE", "A_empty")]).values
lines.append(f"\nNE full - empty: {e.mean():+.4f} z (CI ±{stats.t.ppf(.975, len(e)-1) * e.std(ddof=1) / np.sqrt(len(e)):.4f}), full = {np.tanh(full_ne.mean()):.4f}")
lines.append(f"max |full r - metrics.csv| over runs: {df.check_vs_metrics.abs().max():.2e}")
(OUT / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
