"""The two statistical tests used in the paper.

Everything reported rests on subject-level values: one number per participant per
condition, produced by ``aggregate.subject_means`` (Fisher-z averaged over
vertices within participant, then over that participant's runs/folds). The
participant is therefore the unit of replication, which is what makes the
inference generalize to the population rather than to this sample's runs.

**Test A -- paired sign-flip permutation test** (``paired_permutation``).
Compares two models. Both are evaluated on the same participants and the same
held-out folds, so the comparison is paired, and sign-flipping the per-subject
differences is exactly the exchangeability that pairing licenses. Pairing removes
the dominant variance component (between-participant SNR), and the permutation
null avoids assuming normality of the difference at n=26. Two-sided throughout:
conservative, and it keeps every row in the table on one footing.

**Test B -- one-sample t-test against zero** (``ttest_vs_zero``).
Asks whether a correlation is reliably above chance. Applied here to the
whole-brain scalar (one number per participant, nothing to correct). The
*identical* procedure applied at every vertex, with BH-FDR across vertices, is
``vertex_stats.vertex_group_ttest`` -- same statistic, same null, same unit,
differing only in how many places it is evaluated. It is one test, not two.

Multiplicity: Holm across a family, via ``_holm``. Holm is valid under arbitrary
dependence between tests, which matters because the eval states are nested (the
all-timepoint score contains the comprehension and production TRs) and the
conditions share training data. It is conservative, never anti-conservative.

Note on Test B and autocorrelation: each participant's r is estimated from
temporally autocorrelated BOLD, so its effective degrees of freedom are far below
the number of TRs. That inflates the noise in each participant's estimate but
does not bias the group test, because the standard error comes from the empirical
across-participant spread, not from the within-participant time series.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from .aggregate import _write_rows  # noqa: F401  (re-exported for callers)

_CLIP = 0.999999  # matches metrics.fisher_mean so edge cases agree


def _read_subject_means(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _fisher_z(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -_CLIP, _CLIP))


def _holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values: max_{j<=k} min(1, (m-j+1) p_(j))."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running_max
    return adjusted


def _paired_statistic(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.mean(a - b, axis=axis)


def paired_permutation(
    r_condition: np.ndarray,
    r_baseline: np.ndarray,
    *,
    n_resamples: int = 499_999,
    seed: int = 0,
) -> dict[str, Any]:
    """Test A. Paired sign-flip permutation test on Fisher-z subject values.

    ``r_condition`` and ``r_baseline`` must be aligned by participant. With n
    participants there are 2**n possible sign flips, so above ~16 participants
    this is a Monte Carlo test; scipy returns the bias-corrected
    ``(#{|T*| >= |T|} + 1) / (n_resamples + 1)``, whose floor is 1/(n+1).

    ``n_resamples`` must leave room for the multiplicity correction, or the
    resampling resolution -- not the evidence -- decides the reported tier. The
    two-sided floor is 2/(n_resamples+1) = 4e-6 here; Holm over 25 tests puts the
    strongest attainable adjusted p at 1e-4, comfortably inside p < .001. At the
    old 49,999 the floor was 4e-5, Holm-adjusted to exactly 0.001, which fails a
    ``p < .001`` threshold and silently capped every result at two stars.
    """
    z_condition, z_baseline = _fisher_z(r_condition), _fisher_z(r_baseline)
    perm = stats.permutation_test(
        (z_condition, z_baseline),
        _paired_statistic,
        permutation_type="samples",
        n_resamples=n_resamples,
        alternative="two-sided",
        random_state=seed,
    )
    return {
        "test": "paired_sign_flip_permutation",
        "n_subjects": int(len(r_condition)),
        "mean_r_baseline": float(np.mean(r_baseline)),
        "mean_r_condition": float(np.mean(r_condition)),
        "mean_r_diff": float(np.mean(r_condition) - np.mean(r_baseline)),
        "mean_z_diff": float(perm.statistic),
        "p_value": float(perm.pvalue),
    }


def ttest_vs_zero(r: np.ndarray) -> dict[str, Any]:
    """Test B, scalar form. One-sample t across participants on Fisher-z, r > 0.

    One-sided: a negative encoding correlation is not a finding. The vertex-wise
    form of this same test lives in ``vertex_stats.vertex_group_ttest``.
    """
    z = _fisher_z(np.asarray(r, dtype=np.float64))
    res = stats.ttest_1samp(z, 0.0, alternative="greater")
    return {
        "test": "one_sample_t_vs_zero",
        "n_subjects": int(len(z)),
        "mean_r_condition": float(np.mean(r)),
        "mean_z": float(np.mean(z)),
        "t": float(res.statistic),
        "df": int(len(z) - 1),
        "p_value": float(res.pvalue),
    }
