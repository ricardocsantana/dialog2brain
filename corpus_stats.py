"""Comparable corpus statistics for NeuroEngage and Marseille (2026-12-11).

Per participant: runs/blocks, usable minutes (non-padded target TRs), share of
time in each speaker state, turns per minute (paper definition: a turn is a
maximal stretch in which one speaker holds the floor in the 2 Hz speaker-state
labels, ignoring silence and overlap), and median turn length.
Reported as mean +- SD across participants.
"""
import numpy as np
import pandas as pd

from dialog2brain.config import load_config
from dialog2brain.data import discover_runs, feature_path, read_parquet_matrix
from dialog2brain.metrics import STATE_TO_ID

from pathlib import Path
cfg = load_config(Path("configs/paper.yaml"))
P, C = STATE_TO_ID["production"], STATE_TO_ID["comprehension"]
rows = []
for corpus, ds in [("NeuroEngage", "dialog2brain"), ("Marseille", "marseille")]:
    keys = discover_runs(cfg, ds)
    if corpus == "Marseille":  # human-human blocks only: the ones in the paper's split
        import json
        sp = json.load(open("splits/marseille_transfer_10fold.json"))
        hh = {i for f in sp["folds"] for k in ("train", "validation", "test") for i in f[k]}
        keys = [k for k in keys if k.id in hh]
    for key in keys:
        # padded rows are all-zero; checking 64 vertex columns is enough and keeps memory low
        import pyarrow.parquet as pq
        bp = feature_path(cfg, ds, key, "brain")
        cols = [c for c in pq.read_schema(bp).names if c != "time"][:64]
        y = pq.read_table(bp, columns=cols).to_pandas().to_numpy(np.float32)
        usable = int((~(y == 0).all(axis=1)).sum())  # 1 s grid
        raw = pd.read_parquet(feature_path(cfg, ds, key, "speaker_state"))
        t = raw["time"].to_numpy() if "time" in raw else None
        oh = raw.drop(columns=[c for c in ["time"] if c in raw]).to_numpy(np.float32)
        hz = 1.0 / np.median(np.diff(t)) if t is not None and len(t) > 1 else 2.0
        lab = oh[:, :4].argmax(1)
        lab[oh[:, :4].sum(1) == 0] = STATE_TO_ID["none"]
        dur_min = len(lab) / hz / 60.0
        holder = [s for s in lab if s in (P, C)]  # ignore silence and overlap
        turns = 1 + int(np.sum(np.diff(holder) != 0)) if holder else 0
        rows.append(dict(corpus=corpus, subject=key.subject, run=key.id, usable_min=usable / 60.0,
                         label_min=dur_min, hz=hz, turns=turns,
                         **{f"share_{n}": float(np.mean(lab == i)) for n, i in STATE_TO_ID.items()}))

d = pd.DataFrame(rows)
d.to_csv("outputs/corpus_stats_2026-12-11_runs.csv", index=False)
print("label grid Hz:", d.groupby("corpus")["hz"].median().to_dict())
s = d.groupby(["corpus", "subject"]).agg(
    runs=("run", "count"), usable_min=("usable_min", "sum"), label_min=("label_min", "sum"), turns=("turns", "sum"),
    **{c: (c, "mean") for c in d.columns if c.startswith("share_")})
s["turns_per_min"] = s["turns"] / s["label_min"]
s["mean_turn_s"] = 60.0 * s[[c for c in s.columns if c in ("share_production", "share_comprehension")]].sum(axis=1) / s["turns_per_min"]
for corpus, g in s.groupby(level=0):
    print(f"\n== {corpus}: {len(g)} participants, {int(g['runs'].sum())} runs/blocks")
    for c in g.columns:
        print(f"  {c:22s} {g[c].mean():8.3f} +- {g[c].std():.3f}   (total {g[c].sum():.1f})")
