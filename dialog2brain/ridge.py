"""The ridge estimator behind every linear baseline in the paper.

One function, ``kernel_ridge_fit_predict``, fit independently per participant.
It is himalaya's kernelized ridge with the regularization strength optimized
**per vertex**, in two stages (the recipe from Nunez-Elizalde et al.'s banded
ridge work, as used by Yamashita et al.):

1. **Random search** over per-band log-scalings with a *run-grouped* inner CV
   (``GroupKFold`` over ``run_ids``), so no inner fold validates on TRs from a
   run it was trained on.
2. **Hyper-gradient refinement** warm-started from stage 1, applied to the top
   ``perc_top_voxels``% of vertices by stage-1 CV score. This is what turns the
   discrete alpha grid into a continuous per-vertex solution; stage-1 values are
   kept for the remaining vertices.

``group_sizes`` declares the feature bands. The paper passes a **single** band
covering all features (``linear.banded.single_group: true`` in the config): with
one band there is no relative group weighting left to learn, so the estimator
reduces to plain ridge with a continuous per-vertex alpha. The multi-band path
is the same code; the returned ``deltas`` are the log-scalings, one row per band.

Features are standardized inside the fitted pipeline (statistics from the
training rows only), so ``x_test`` must be passed unstandardized.
"""
from __future__ import annotations

import numpy as np


def kernel_ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    group_sizes: list[int],
    run_ids: np.ndarray,
    alphas: list[float],
    n_iter: int = 20,
    n_targets_batch: int = 500,
    max_cv_splits: int = 5,
    random_state: int = 0,
    two_stage: bool = True,
    perc_top_voxels: float = 60.0,
    hg_max_iter: int = 10,
    stage2_cv: int = 5,
    backend_name: str = "numpy",
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (prediction (n_test, V), deltas (n_groups, V) log band scalings)."""
    from himalaya.backend import set_backend
    from himalaya.kernel_ridge import (
        ColumnKernelizer,
        Kernelizer,
        MultipleKernelRidgeCV,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    backend = set_backend(backend_name, on_error="warn")

    starts = np.concatenate([[0], np.cumsum(group_sizes)])
    slices = [slice(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:])]
    preprocess = make_pipeline(
        StandardScaler(with_mean=True, with_std=True), Kernelizer(kernel="linear")
    )
    column_kernelizer = ColumnKernelizer(
        [(f"g{i}", preprocess, sl) for i, sl in enumerate(slices)]
    )

    run_ids = np.asarray(run_ids)
    n_runs = len(np.unique(run_ids))
    if n_runs >= 2:
        n_splits = int(min(max_cv_splits, n_runs))
        cv = list(
            GroupKFold(n_splits=n_splits).split(np.zeros(len(run_ids)), groups=run_ids)
        )
    else:  # a single training run left -> plain KFold fallback
        cv = 2

    solver_params = dict(
        n_iter=n_iter,
        alphas=np.asarray(alphas, dtype=np.float64),
        n_targets_batch=n_targets_batch,
        n_alphas_batch=5,
        n_targets_batch_refit=n_targets_batch,
        diagonalize_method="svd",
    )
    model = MultipleKernelRidgeCV(
        kernels="precomputed",
        solver="random_search",
        solver_params=solver_params,
        cv=cv,
        random_state=random_state,
    )
    pipeline = make_pipeline(column_kernelizer, model)
    x_train32 = x_train.astype(np.float32)
    y_train32 = y_train.astype(np.float32)
    x_test32 = x_test.astype(np.float32)

    pipeline.fit(x_train32, y_train32)
    prediction = np.array(
        backend.to_numpy(pipeline.predict(x_test32)), dtype=np.float32, copy=True
    )
    deltas = np.array(backend.to_numpy(model.deltas_), dtype=np.float32, copy=True)

    if two_stage:
        # cv_scores_ is (n_iter, n_targets): best score per vertex over the search.
        cv_scores = np.asarray(backend.to_numpy(model.cv_scores_))
        best_cv = cv_scores.max(axis=0)
        threshold = np.percentile(best_cv, 100.0 - perc_top_voxels)
        mask = best_cv > threshold
        if mask.any():
            solver_params_2 = dict(
                max_iter=hg_max_iter,
                hyper_gradient_method="direct",
                max_iter_inner_hyper=10,
                initial_deltas=backend.asarray(
                    np.asarray(backend.to_numpy(model.deltas_))[:, mask]
                ),
            )
            # Stage 2 uses himalaya's default plain k-fold rather than stage 1's
            # run-grouped CV, matching the reference implementation. With ~2
            # training runs per participant a run-grouped inner split leaves a
            # single run per fold, which is ill-conditioned enough to make the
            # hyper-gradient diverge. The cost is that stage 2's inner folds are
            # temporally autocorrelated; stage 1, which does the coarse
            # selection, keeps proper run grouping.
            model_2 = MultipleKernelRidgeCV(
                kernels="precomputed",
                solver="hyper_gradient",
                solver_params=solver_params_2,
                cv=stage2_cv,
                random_state=random_state,
            )
            pipeline_2 = make_pipeline(column_kernelizer, model_2)
            pipeline_2.fit(x_train32, y_train32[:, mask])
            prediction[:, mask] = np.asarray(
                backend.to_numpy(pipeline_2.predict(x_test32)), dtype=np.float32
            )
            deltas[:, mask] = np.asarray(
                backend.to_numpy(model_2.deltas_), dtype=np.float32
            )
    return prediction, deltas
