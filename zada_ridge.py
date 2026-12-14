"""Linear 'beyond speaker state' test with speaker-split text (2026-12-11).

Question: do linear encoders find content signal beyond speaker state in
NeuroEngage once text is given the setup the conversational precedents use
(Zada et al. 2026; Yamashita et al. 2025)?

  * text split by speaker (text_participant / text_operator), zero when that
    speaker is silent -> a state x content interaction a linear model can use
  * text reduced by PCA (fit on the participant's training rows only), so the
    band is not 6144 x delays wide
  * text gets its own penalty (banded ridge)
  * the state model gets the strong 41 s FIR window (our best linear state model)

Two arms, each on the measured and the c4_motion6 target:

  'plain'  target as in the paper; models scored on all TRs and within states.
  'zada'   target residualized per run on HRF-convolved production /
           comprehension / overlap boxcars (Zada-style cleaning; the motion part
           is the c4_motion6 target itself), scored also on 'pure' TRs whose
           state is constant over the whole hemodynamic window.

Writes one CSV per fold; nothing existing is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dialog2brain.config import load_config
from dialog2brain.data import load_run, resolve_path
from dialog2brain.linear_ridge import _delay_matrix, _load_split
from dialog2brain.metrics import STATE_TO_ID, fisher_mean, vertex_correlations
from dialog2brain.ridge import kernel_ridge_fit_predict

D_STATE = list(range(-20, 21))  # 41 s, as configs/fir41.yaml
D_STATE6 = list(range(-3, 3))  # 2-7 s hemodynamic lag, as Yamashita et al. (delays 2-7 TRs at TR 1 s)
D_STATE9 = list(range(-5, 4))  # 9 s, the paper's standard window (~Zada 0-7.5 s)
D_TEXT = list(range(-5, 4))  # 9 s, as the paper's standard ridge
PROD, COMP, OVER = STATE_TO_ID["production"], STATE_TO_ID["comprehension"], STATE_TO_ID["overlap"]
TARGETS = {"measured": "dialog2brain", "motion6": "dialog2brain_c4_motion6"}


def glover_hrf(tr: float = 1.0, length: float = 32.0) -> np.ndarray:
    from scipy.stats import gamma

    t = np.arange(0, length, tr)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0  # canonical double gamma
    return h / h.sum()


def zada_residualize(y: np.ndarray, states: np.ndarray, offset: int = 5) -> np.ndarray:
    """Regress HRF-convolved state boxcars (+ intercept) out of one run.

    Rows of y carry a +offset s HRF shift (row t = BOLD at t+offset), so the
    regressor for row t is the convolved boxcar at t+offset.
    """
    hrf = glover_hrf()
    n = len(y)
    cols = [np.ones(n)]
    for sid in (PROD, COMP, OVER):
        box = (states == sid).astype(float)
        conv = np.convolve(box, hrf)[: n + offset]
        cols.append(conv[offset : offset + n])
    x = np.stack(cols, 1)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return (y - x @ beta).astype(np.float32)


def pure_mask(states: np.ndarray, sid: int, lo: int = -5, hi: int = 5) -> np.ndarray:
    """TRs whose stimulus-time state is sid throughout [t+lo, t+hi]."""
    n = len(states)
    ok = np.zeros(n, bool)
    for t in range(n):
        a, b = max(0, t + lo), min(n, t + hi + 1)
        ok[t] = (b - a == hi - lo + 1) and bool((states[a:b] == sid).all())
    return ok


class TextPCA:
    """PCA on training rows with words; rows without words stay exactly zero."""

    def __init__(self, k: int):
        self.k = k

    def fit(self, x: np.ndarray) -> "TextPCA":
        rows = x[np.abs(x).sum(1) > 0]
        self.mean = rows.mean(0)
        _, _, vt = np.linalg.svd(rows - self.mean, full_matrices=False)
        self.w = vt[: self.k].T.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.mean) @ self.w).astype(np.float32)
        z[np.abs(x).sum(1) == 0] = 0.0
        return z


MODELS = {
    # name: (bands, banded?)
    "state41": (["state"], False),
    "text_split": (["text_p", "text_o"], True),
    "state41+text_split": (["state", "text_p", "text_o"], True),
    "state41+text_split_single": (["state", "text_p", "text_o"], False),
    "state9": (["state9"], False),
    "state9+text_split": (["state9", "text_p", "text_o"], True),
}


def network_means(r: np.ndarray, net: np.ndarray | None) -> dict[str, float]:
    out = {"whole": fisher_mean(r)}
    if net is not None:
        out["auditory"] = fisher_mean(r[np.isin(net, [4])])
        out["language"] = fisher_mean(r[np.isin(net, [15, 17])])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--config", default="configs/fir41.yaml")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--stepwise", action="store_true")
    ap.add_argument("--out", default="outputs/zada_ridge_2026-12-11")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    for ds in TARGETS.values():
        cfg["datasets"][ds]["modality_dirs"].update(text_participant="text_participant", text_operator="text_operator")
    lin = cfg["linear"]
    bcfg = lin.get("banded", {})
    net_path = resolve_path(cfg, cfg["paths"]["yeo17_network_ids"])
    net = np.load(net_path) if net_path.exists() else None
    if net is not None:
        print("yeo17 ids:", np.unique(net), flush=True)

    split = _load_split(resolve_path(cfg, cfg["splits"]["output_dir"]) / "dialog2brain_tribe_10fold.json", args.fold)
    keys = sorted({k.id: k for ks in split.values() for k in ks}.values())
    test_ids = {k.id for k in split["test"]}
    out_dir = resolve_path(cfg, args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    mods = ["speaker_state", "text_participant", "text_operator"]

    for tname, ds in TARGETS.items():
        runs = {k.id: load_run(cfg, ds, k, mods) for k in keys}
        by_sub: dict[str, list] = {}
        for run in runs.values():
            by_sub.setdefault(run.key.subject, []).append(run)
        for sub, sruns in sorted(by_sub.items()):
            tests = [r for r in sruns if r.key.id in test_ids]
            train = [r for r in sruns if r.key.id not in test_ids]
            if not tests or not train:
                continue
            test = tests[0]

            def keep(run):
                m = ~(run.y == 0).all(axis=1)
                return m & run.valid if run.valid is not None else m

            pca_p = TextPCA(args.k).fit(np.concatenate([r.features["text_participant"][keep(r)] for r in train]))
            pca_o = TextPCA(args.k).fit(np.concatenate([r.features["text_operator"][keep(r)] for r in train]))

            def bands(run):
                return {
                    "state": _delay_matrix(run.features["speaker_state"], D_STATE),
                    "state9": _delay_matrix(run.features["speaker_state"], D_STATE9),
                    "state6": _delay_matrix(run.features["speaker_state"], D_STATE6),
                    "text_p": _delay_matrix(pca_p.transform(run.features["text_participant"]), D_TEXT),
                    "text_o": _delay_matrix(pca_o.transform(run.features["text_operator"]), D_TEXT),
                }

            tr_b = [bands(r) for r in train]
            te_b = bands(test)
            masks = [keep(r) for r in train]
            run_ids = np.concatenate([np.full(m.sum(), i, np.int32) for i, m in enumerate(masks)])
            def fit_predict(x_tr, y_tr, x_te, sizes, banded):
                return kernel_ridge_fit_predict(
                    x_tr, y_tr, x_te,
                    group_sizes=sizes if banded else [sum(sizes)],
                    run_ids=run_ids,
                    alphas=[float(a) for a in lin["ridge_alphas"]],
                    n_iter=int(bcfg.get("n_iter", 20)),
                    n_targets_batch=int(bcfg.get("n_targets_batch", 500)),
                    max_cv_splits=int(bcfg.get("max_cv_splits", 5)),
                    random_state=0,
                    two_stage=True,
                    perc_top_voxels=float(bcfg.get("perc_top_voxels", 60.0)),
                    hg_max_iter=int(bcfg.get("hg_max_iter", 10)),
                    stage2_cv=int(bcfg.get("stage2_cv", 5)),
                    backend_name=str(lin.get("backend", "torch_cuda")),
                )[0]

            def stack(bnames):
                x_tr = np.concatenate([np.concatenate([b[n] for n in bnames], 1)[m] for b, m in zip(tr_b, masks)])
                x_te = np.concatenate([te_b[n] for n in bnames], 1)
                return x_tr, x_te, [te_b[n].shape[1] for n in bnames]

            def score(y_te, pred, arm, mname):
                base = keep(test)
                evals = {
                    "all": base,
                    "production": base & (test.states == PROD),
                    "comprehension": base & (test.states == COMP),
                    "pure_production": base & pure_mask(test.states, PROD),
                    "pure_comprehension": base & pure_mask(test.states, COMP),
                }
                for ename, m in evals.items():
                    if m.sum() < 20:
                        continue
                    r = vertex_correlations(y_te[m], pred[m])
                    for region, v in network_means(r, net).items():
                        rows.append(dict(fold=args.fold, subject=sub, run=test.key.id, target=tname, arm=arm,
                                         model=mname, eval=ename, region=region, n=int(m.sum()), value=v))

            if args.stepwise:
                # Yamashita-style: fit state, subtract its prediction (in-sample on train, held-out on test),
                # z-score, then fit speaker-split text to the residual and score on the held-out residual.
                y_tr = np.concatenate([r.y[m] for r, m in zip(train, masks)])
                y_te = test.y
                xt_tr, xt_te, t_sizes = stack(["text_p", "text_o"])
                for sname in ("state6", "state"):
                    xs_tr, xs_te, s_sizes = stack([sname])
                    both = fit_predict(xs_tr, y_tr, np.concatenate([xs_tr, xs_te]), s_sizes, False)
                    p_tr, p_te = both[: len(xs_tr)], both[len(xs_tr):]
                    tag = "state6" if sname == "state6" else "state41"
                    score(y_te, p_te, "stepwise", tag)

                    def z(a):
                        sd = a.std(0)
                        sd[sd == 0] = 1.0
                        return ((a - a.mean(0)) / sd).astype(np.float32)

                    r_tr = z(y_tr - p_tr)
                    r_te = z(y_te - p_te)
                    p_text = fit_predict(xt_tr, r_tr, xt_te, t_sizes, True)
                    score(r_te, p_text, "stepwise", f"text_split|res_{tag}")
                print(f"fold {args.fold} {tname} {sub} stepwise done", flush=True)
                continue

            for arm in ("plain", "zada"):
                if arm == "plain":
                    y_tr = np.concatenate([r.y[m] for r, m in zip(train, masks)])
                    y_te = test.y
                else:
                    y_tr = np.concatenate([zada_residualize(r.y, r.states)[m] for r, m in zip(train, masks)])
                    y_te = zada_residualize(test.y, test.states)
                for mname, (bnames, banded) in MODELS.items():
                    if args.models and mname not in args.models:
                        continue
                    x_tr = np.concatenate([np.concatenate([b[n] for n in bnames], 1)[m] for b, m in zip(tr_b, masks)])
                    x_te = np.concatenate([te_b[n] for n in bnames], 1)
                    sizes = [te_b[n].shape[1] for n in bnames]
                    pred, _ = kernel_ridge_fit_predict(
                        x_tr, y_tr, x_te,
                        group_sizes=sizes if banded else [sum(sizes)],
                        run_ids=run_ids,
                        alphas=[float(a) for a in lin["ridge_alphas"]],
                        n_iter=int(bcfg.get("n_iter", 20)),
                        n_targets_batch=int(bcfg.get("n_targets_batch", 500)),
                        max_cv_splits=int(bcfg.get("max_cv_splits", 5)),
                        random_state=0,
                        two_stage=True,
                        perc_top_voxels=float(bcfg.get("perc_top_voxels", 60.0)),
                        hg_max_iter=int(bcfg.get("hg_max_iter", 10)),
                        stage2_cv=int(bcfg.get("stage2_cv", 5)),
                        backend_name=str(lin.get("backend", "torch_cuda")),
                    )
                    base = keep(test)
                    evals = {
                        "all": base,
                        "production": base & (test.states == PROD),
                        "comprehension": base & (test.states == COMP),
                        "pure_production": base & pure_mask(test.states, PROD),
                        "pure_comprehension": base & pure_mask(test.states, COMP),
                    }
                    for ename, m in evals.items():
                        if m.sum() < 20:
                            continue
                        r = vertex_correlations(y_te[m], pred[m])
                        for region, v in network_means(r, net).items():
                            rows.append(dict(fold=args.fold, subject=sub, run=test.key.id, target=tname, arm=arm,
                                             model=mname, eval=ename, region=region, n=int(m.sum()), value=v))
                print(f"fold {args.fold} {tname} {sub} {arm} done", flush=True)

    path = out_dir / f"fold-{args.fold}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"fold": args.fold, "rows": len(rows), "out": str(path)}))


if __name__ == "__main__":
    main()
