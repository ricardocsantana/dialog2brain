"""C3: held-out participants (5-fold LOSO, generic readout) vs the paper's run-CV models."""
import glob
import numpy as np, pandas as pd
from scipy import stats
rng = np.random.default_rng(0)
def subj(pat, es="all"):
    m = pd.concat([pd.read_csv(f) for f in glob.glob(pat)])
    m = m[(m.metric == "vertexwise_correlation") & (m.network.astype(str) == "all") & (m.eval_state == es)]
    return np.arctanh(m.value.clip(-.999999, .999999)).groupby(m.subject).mean()
def test(a, b, lab):
    a, b = a.align(b, join="inner"); d = (a - b).values
    p = ((np.abs((rng.choice([-1, 1], size=(100000, len(d))) * d).mean(1)) >= abs(d.mean())).sum() + 1) / 100001
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"{lab:58s} r {np.tanh(a.mean()):.4f} vs {np.tanh(b.mean()):.4f}  Δz {d.mean():+.4f} [{d.mean()-2.06*se:+.4f},{d.mean()+2.06*se:+.4f}] {int((d>0).sum())}/{len(d)} p={p:.4f}")
L = "outputs/tribe_loso"; T = "outputs/tribe_finetune"
cv = lambda c: f"{T}/{c}{{,_seed34,_seed35}}/fold-*/metrics.csv"
def g(pat_list): return subj_multi(pat_list)
def subj_multi(pats, es="all"):
    m = pd.concat([pd.read_csv(f) for p in pats for f in glob.glob(p)])
    m = m[(m.metric == "vertexwise_correlation") & (m.network.astype(str) == "all") & (m.eval_state == es)]
    return np.arctanh(m.value.clip(-.999999, .999999)).groupby(m.subject).mean()
seeds = ["", "_seed34", "_seed35"]
for es in ("all", "comprehension", "production"):
    print(f"\n== eval_state {es}")
    lf = subj_multi([f"{L}/dual_audio_tribe_init_loso{s}/fold-*/metrics.csv" for s in seeds], es)
    ls = subj_multi([f"{L}/speaker_state_only_loso{s}/fold-*/metrics.csv" for s in seeds], es)
    cf = subj_multi([f"{T}/dual_audio_tribe_init{s}/fold-*/metrics.csv" for s in seeds], es)
    cs = subj_multi([f"{T}/speaker_state_only{s}/fold-*/metrics.csv" for s in seeds], es)
    gen = subj_multi(["outputs/transfer/best_average_subject_dialog2brain/fold-*/metrics.csv"], es)
    print(f"n subjects LOSO full {len(lf)}, state {len(ls)}")
    test(lf, ls, "LOSO: full - state-only (held-out participants)")
    test(cf, lf, "personal readout (run CV) - LOSO, full model")
    test(cs, ls, "personal readout (run CV) - LOSO, state-only")
    test(gen, lf, "generic row, trunk saw participant - LOSO (full)")
    test(lf, subj_multi(["outputs/transfer/tribe_zeroshot_dialog2brain/fold-*/metrics.csv"], es), "LOSO full - raw TRIBE zero-shot")
    if es == "all":
        for s in seeds:
            print(f"   seed{s or '_33'}: LOSO full r={np.tanh(subj_multi([f'{L}/dual_audio_tribe_init_loso{s}/fold-*/metrics.csv']).mean()):.4f}  state r={np.tanh(subj_multi([f'{L}/speaker_state_only_loso{s}/fold-*/metrics.csv']).mean()):.4f}")
