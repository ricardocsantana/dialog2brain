import glob, sys
import numpy as np, pandas as pd
base = sys.argv[1]
d = pd.concat(pd.read_csv(f) for k in ["zada_ridge", "zada_ridge9", "zada_stepwise"] for f in glob.glob(f"{base}/{k}_2026-12-11/fold-*.csv"))
d = d[d.n > 0].dropna(subset=["value"]); d["wv"] = d.value * d.n
p = d.groupby(["target", "arm", "model", "eval", "region", "subject"])[["wv", "n"]].sum().reset_index()
p["value"] = p.wv / p.n
def sf(x, n=100000):
    x = np.asarray(x); s = np.random.default_rng(0).choice([-1, 1], size=(n, len(x)))
    return (np.sum(np.abs((s * x).mean(1)) >= abs(x.mean())) + 1) / (n + 1)
def get(t, a, m, e, r):
    return p[(p.target == t) & (p.arm == a) & (p.model == m) & (p["eval"] == e) & (p.region == r)].set_index("subject").value
rows = []
for t in ["measured", "motion6"]:
  for e in ["all", "production", "comprehension", "pure_production", "pure_comprehension"]:
    for r in ["whole", "auditory", "language"]:
      def add(name, x):
          x = x.dropna(); rows.append(dict(target=t, eval=e, region=r, what=name, mean=x.mean(), pos=f"{(x>0).sum()}/{len(x)}", p=sf(x)))
      add("plain: state9+text - state9", get(t,"plain","state9+text_split",e,r) - get(t,"plain","state9",e,r))
      add("plain: state41+text - state41", get(t,"plain","state41+text_split",e,r) - get(t,"plain","state41",e,r))
      add("plain: state41 - state9", get(t,"plain","state41",e,r) - get(t,"plain","state9",e,r))
      add("stepwise: text | res state6", get(t,"stepwise","text_split|res_state6",e,r))
      add("stepwise: text | res state41", get(t,"stepwise","text_split|res_state41",e,r))
      add("stepwise: (res6) - (res41)", get(t,"stepwise","text_split|res_state6",e,r) - get(t,"stepwise","text_split|res_state41",e,r))
out = pd.DataFrame(rows); out.to_csv(f"{base}/zada_window_summary_2026-12-11.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 500)
print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
