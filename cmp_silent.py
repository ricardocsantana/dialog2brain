"""Old (October, Berzelius) vs new (Arrhenius) silent-scan scores, per model x mask x roi, matched runs."""
import glob, re
import numpy as np, pandas as pd
from pathlib import Path
old = pd.concat([pd.read_csv(f) for f in glob.glob("../berzelius_reference/dialog2brain-release/scratch/full/scan_full_seed*.csv")])
MODEL = {"fuse_state_only": "state", "fuse_state_text": "state+text", "fuse_state_all": "state+all",
         "fuse_conftext": "state+conftext", "fuse_confall": "state+confall", "fuse_parttext": "state+parttext"}
recs = []
for f in glob.glob("outputs/tribe_nested_*/*/fold-*/scan_scores.csv"):
    run = Path(f).parts[-3]; m = re.match(r"(.+?)(_motion6)?_seed(\d+)$", run)
    s = pd.read_csv(f); s["model"] = MODEL[m.group(1)]; s["target"] = "denoised" if m.group(2) else "measured"; s["seed"] = int(m.group(3)); recs.append(s)
S = pd.concat(recs, ignore_index=True)
S["roi"] = S.roi.map({"all": "whole", "lang_15_17": "language", "aud_4": "auditory"})
new = pd.concat([S[S.k == 2].assign(mask="all", z=S[S.k == 2].z_all, n=S[S.k == 2].n_all),
                 S[S.k == 2].assign(mask="silent2", z=S[S.k == 2].z_clean, n=S[S.k == 2].n_clean),
                 S[S.k == 3].assign(mask="silent3", z=S[S.k == 3].z_clean, n=S[S.k == 3].n_clean)], ignore_index=True)
new = new[new.n >= 30]
k = ["seed", "target", "model", "run", "mask", "roi"]
j = old.merge(new[k + ["z", "n"]], on=k, suffixes=("_old", "_new"))
print("matched rows", len(j), "of old", len(old), "| n_TR identical:", (j.n_old == j.n_new).mean().round(3))
g = j.groupby(["target", "mask", "roi", "model"]).apply(lambda d: pd.Series(dict(
    old=d.z_old.mean(), new=d.z_new.mean(), diff=(d.z_new - d.z_old).mean(), run_corr=np.corrcoef(d.z_old, d.z_new)[0, 1])))
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(g.round(4).loc[(slice(None), slice(None), ["whole", "language"]), :])
