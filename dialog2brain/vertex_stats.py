"""Vertex-wise group significance for brain maps.

This is the *random-effects* counterpart to the scalar, per-network Holm test in
``compare_conditions.py``: instead of one number per (network, condition), it
tests every cortical vertex of a group map. For each vertex it asks whether the
across-subject mean is reliably non-zero, then controls the false discovery rate
across the vertices actually tested.

Two maps use it:

* **Encoding performance** — per-subject held-out vertex correlations. Set
  ``correlations=True`` (Fisher-z the r values first) and ``alternative="greater"``
  (r > 0 is the only interesting direction). Yields the FDR-thresholded encoding
  map for the top panels.
* **Production/comprehension contrast** — per-subject ``comprehension - production``
  vertex differences (already a signed contrast, so ``correlations=False``) with
  ``alternative="two-sided"``. A one-sample t of the per-subject difference against
  zero *is* the paired test, so the same function serves the GT contrast panel.

Design choices, all deliberate:

* The unit of analysis is the **subject**, not the fold or the run: ``values`` is
  ``(n_subjects, n_vertices)``. This is what makes the inference generalize to the
  population rather than to this sample's runs. (It does not model within-subject
  temporal autocorrelation; that was the job of the retired block-permutation
  test, which is a within-subject fixed-effects check and answers a different
  question.)
* Correlations are Fisher-z transformed (``arctanh``) before the t-test, with the
  same clip bounds as ``metrics.fisher_mean`` so the two agree on edge cases.
* Multiple comparisons are corrected **only over the vertices actually tested**
  (inside ``mask`` and finite for every subject). Including medial-wall / zero
  vertices would inflate the test count and make BH-FDR needlessly conservative.
* Default correction is Benjamini-Hochberg (``"bh"``); pass ``"by"`` for the
  dependence-valid Benjamini-Yekutieli variant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# Same bounds as metrics.fisher_mean, so arctanh never blows up on r = ±1.
_CLIP = 0.999999


def _fisher_z(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -_CLIP, _CLIP))


@dataclass
class VertexTestResult:
    """Full-length (n_vertices,) arrays; untested vertices are NaN / False.

    mean_value  : across-subject mean (back-transformed to r when correlations=True)
    t           : t-statistic per vertex
    p           : uncorrected p-value per vertex
    q           : FDR-adjusted p-value per vertex (over tested vertices)
    significant : q < alpha
    tested      : boolean mask of vertices that entered the test
    """

    mean_value: np.ndarray
    t: np.ndarray
    p: np.ndarray
    q: np.ndarray
    significant: np.ndarray
    tested: np.ndarray

    @property
    def n_significant(self) -> int:
        return int(self.significant.sum())


def vertex_group_ttest(
    values: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    correlations: bool = True,
    alternative: str = "greater",
    method: str = "bh",
    alpha: float = 0.05,
) -> VertexTestResult:
    """One-sample t-test across subjects at every vertex, FDR-corrected.

    Parameters
    ----------
    values : (n_subjects, n_vertices)
        Per-subject vertex map. Correlations (encoding r) or signed differences
        (the comp-prod contrast); set ``correlations`` accordingly.
    mask : (n_vertices,) bool, optional
        Cortex / foreground mask. Vertices outside it are never tested (e.g. pass
        ``network_ids != 0`` to drop the Yeo medial-wall label). If ``None``, all
        vertices finite for every subject are tested.
    correlations : bool
        Fisher-z the values before testing. True for encoding r, False for the
        already-signed contrast.
    alternative : {"greater", "less", "two-sided"}
        "greater" for encoding r (one-sided r > 0); "two-sided" for the contrast.
    method : {"bh", "by"}
        FDR procedure passed to ``scipy.stats.false_discovery_control``.
    alpha : float
        Significance threshold on the FDR-adjusted p-values.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"values must be (n_subjects, n_vertices), got {values.shape}")
    n_subjects, n_vertices = values.shape
    if n_subjects < 3:
        raise ValueError(f"need >= 3 subjects for a group t-test, got {n_subjects}")

    z = _fisher_z(values) if correlations else values

    tested = np.isfinite(z).all(axis=0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (n_vertices,):
            raise ValueError(f"mask must be ({n_vertices},), got {mask.shape}")
        tested &= mask

    t = np.full(n_vertices, np.nan)
    p = np.full(n_vertices, np.nan)
    q = np.full(n_vertices, np.nan)
    significant = np.zeros(n_vertices, dtype=bool)

    if tested.any():
        res = stats.ttest_1samp(z[:, tested], 0.0, axis=0, alternative=alternative)
        t[tested] = res.statistic
        p[tested] = res.pvalue
        # A zero-variance vertex yields a NaN p, and false_discovery_control
        # propagates that NaN to *every* q (argsort puts NaN last, then the
        # reversed minimum.accumulate carries it down the whole array), which
        # would silently blank the significance map. Drop those vertices from the
        # test instead.
        tested &= np.isfinite(p)
        # FDR only over the vertices we actually tested.
        q_tested = stats.false_discovery_control(p[tested], method=method)
        q[tested] = q_tested
        significant[tested] = q_tested < alpha

    mean_z = z.mean(axis=0)
    mean_value = np.tanh(mean_z) if correlations else mean_z

    return VertexTestResult(
        mean_value=mean_value,
        t=t,
        p=p,
        q=q,
        significant=significant,
        tested=tested,
    )
