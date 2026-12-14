"""Summarize zada_ridge fold CSVs: per-participant means and paired sign-flip tests."""
import glob
import sys

import numpy as np
import pandas as pd

d = pd.concat(pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/fold-*.csv"))
# value is a Fisher-z mean already; average over runs within participant
d = d[d["n"] > 0].dropna(subset=["value"])
d["wv"] = d["value"] * d["n"]
p = d.groupby(["target", "arm", "model", "eval", "region", "subject"])[["wv", "n"]].sum().reset_index()
p["value"] = p["wv"] / p["n"]  # TR-weighted mean over runs


def signflip(x, n=100000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    obs = x.mean()
    s = rng.choice([-1, 1], size=(n, len(x)))
    null = (s * x).mean(1)
    return (np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1)


rows = []
for (t, a, e, reg), g in p.groupby(["target", "arm", "eval", "region"]):
    w = g.pivot(index="subject", columns="model", values="value")
    for m in w.columns:
        rows.append(dict(target=t, arm=a, eval=e, region=reg, what=m, mean=w[m].mean(), pos="", p=np.nan, n=w[m].notna().sum()))
    for hi, lo in [("state41+text_split", "state41"), ("state41+text_split_single", "state41")]:
        if hi in w and lo in w:
            diff = (w[hi] - w[lo]).dropna()
            rows.append(dict(target=t, arm=a, eval=e, region=reg, what=f"{hi} - {lo}", mean=diff.mean(),
                             pos=f"{(diff > 0).sum()}/{len(diff)}", p=signflip(diff), n=len(diff)))
    if "text_split" in w:
        x = w["text_split"].dropna()
        rows.append(dict(target=t, arm=a, eval=e, region=reg, what="text_split vs 0", mean=x.mean(),
                         pos=f"{(x > 0).sum()}/{len(x)}", p=signflip(x), n=len(x)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_rows", 1000)
out.to_csv(sys.argv[1] + "/summary.csv", index=False)
for (t, a), g in out.groupby(["target", "arm"]):
    print(f"\n===== target={t} arm={a}")
    print(g.drop(columns=["target", "arm"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
