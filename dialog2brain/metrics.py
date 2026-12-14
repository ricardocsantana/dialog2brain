from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


STATE_NAMES = ("none", "production", "comprehension", "overlap")
STATE_TO_ID = {name: index for index, name in enumerate(STATE_NAMES)}
EVAL_ROW_FIELDS = (
    "family",
    "condition",
    "dataset",
    "subject",
    "run",
    "fold",
    "seed",
    "eval_state",
    "metric",
    "network",
    "value",
    "n_timepoints",
    "n_vertices",
)


def state_mask(states: np.ndarray | None, state: str, *, include_overlap: bool = False) -> np.ndarray:
    if states is None:
        if state != "all":
            raise ValueError(f"State {state!r} requires speaker-state labels")
        return np.array([], dtype=bool)
    states = np.asarray(states)
    state = state.lower()
    if state == "all":
        return np.ones(states.shape[0], dtype=bool)
    if state not in STATE_TO_ID:
        raise ValueError(f"Unknown state {state!r}; choose from all or {STATE_NAMES}")
    mask = states == STATE_TO_ID[state]
    if include_overlap and state in {"production", "comprehension"}:
        mask |= states == STATE_TO_ID["overlap"]
    return mask


def vertex_correlations(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true={true.shape}, y_pred={pred.shape}")
    true = true - true.mean(axis=0, keepdims=True)
    pred = pred - pred.mean(axis=0, keepdims=True)
    numerator = np.sum(true * pred, axis=0)
    denominator = np.sqrt(np.sum(true**2, axis=0) * np.sum(pred**2, axis=0))
    out = np.full(true.shape[1], np.nan, dtype=np.float32)
    valid = denominator > 1e-12
    out[valid] = (numerator[valid] / denominator[valid]).astype(np.float32)
    return out


def fisher_mean(values: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan
    clipped = np.clip(arr, -0.999999, 0.999999)
    return float(np.tanh(np.nanmean(np.arctanh(clipped))))


def network_average_correlations(
    vertex_corr: np.ndarray, network_ids: np.ndarray, *, exclude_network: int | None = 0
) -> list[dict[str, Any]]:
    corr = np.asarray(vertex_corr, dtype=np.float64)
    networks = np.asarray(network_ids)
    if corr.shape[0] != networks.shape[0]:
        raise ValueError("network_ids must have one label per vertex")
    rows = []
    for network in sorted(np.unique(networks).tolist()):
        if exclude_network is not None and int(network) == exclude_network:
            continue
        mask = networks == network
        rows.append(
            {
                "network": int(network),
                "metric": "yeo17_network_average_correlation",
                "value": fisher_mean(corr[mask]),
                "n_vertices": int(mask.sum()),
            }
        )
    return rows


def _one_corr(a: np.ndarray, b: np.ndarray) -> float:
    values = vertex_correlations(a[:, None], b[:, None])
    return float(values[0])


def network_signal_correlations(
    y_true: np.ndarray, y_pred: np.ndarray, network_ids: np.ndarray, *, exclude_network: int | None = 0
) -> list[dict[str, Any]]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    networks = np.asarray(network_ids)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true={true.shape}, y_pred={pred.shape}")
    if true.shape[1] != networks.shape[0]:
        raise ValueError("network_ids must have one label per vertex")
    rows = []
    for network in sorted(np.unique(networks).tolist()):
        if exclude_network is not None and int(network) == exclude_network:
            continue
        mask = networks == network
        rows.append(
            {
                "network": int(network),
                "metric": "yeo17_network_average_signal_correlation",
                "value": _one_corr(true[:, mask].mean(axis=1), pred[:, mask].mean(axis=1)),
                "n_vertices": int(mask.sum()),
            }
        )
    return rows


def _eval_state_mask(
    states: np.ndarray | None, state: str, valid: np.ndarray | None, n_timepoints: int
) -> np.ndarray:
    """Boolean TR mask for one eval state, shared by scalar and map scoring.

    Single source of truth for masking so a saved per-run vertex map scores the
    exact TRs its scalar summary did: state selection, then the optional validity
    mask (used to drop TRs that were zero-padded up to the model's window length;
    None keeps every TR).
    """
    if states is None:
        if state != "all":
            raise ValueError(f"State {state!r} requires speaker-state labels")
        mask = np.ones(n_timepoints, dtype=bool)
    else:
        mask = state_mask(states, state)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    return mask


def state_vertex_maps(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    states: np.ndarray | None,
    eval_states: Iterable[str],
    valid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-run held-out vertex-correlation map for each eval state.

    Same masking and correlation as ``evaluate_prediction``, but keeps the full
    ``(n_vertices,)`` map instead of collapsing it to a Fisher-mean scalar. These
    per-run maps are the raw material for per-subject group maps: Fisher-average a
    subject's runs to recover one map per subject, the unit the vertex-wise group
    t-test (``vertex_stats.vertex_group_ttest``) consumes. States with < 2 valid
    TRs are all-NaN.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_vertices = int(y_true.shape[1])
    maps: dict[str, np.ndarray] = {}
    for state in eval_states:
        mask = _eval_state_mask(states, state, valid, len(y_true))
        if int(mask.sum()) >= 2:
            maps[state] = vertex_correlations(y_true[mask], y_pred[mask]).astype(np.float32)
        else:
            maps[state] = np.full(n_vertices, np.nan, dtype=np.float32)
    return maps


def state_contrast_map(
    values: np.ndarray,
    *,
    states: np.ndarray | None,
    valid: np.ndarray | None = None,
    positive: str = "comprehension",
    negative: str = "production",
) -> np.ndarray:
    """Signed positive-minus-negative mean map for one run (default comp - prod).

    Model-free when ``values`` is the true BOLD (the GT contrast panel); pass a
    prediction to get the predicted contrast. NaN if either state has no TRs.
    """
    values = np.asarray(values, dtype=np.float64)
    n_vertices = int(values.shape[1])
    pos = _eval_state_mask(states, positive, valid, len(values))
    neg = _eval_state_mask(states, negative, valid, len(values))
    if pos.sum() == 0 or neg.sum() == 0:
        return np.full(n_vertices, np.nan, dtype=np.float32)
    return (values[pos].mean(axis=0) - values[neg].mean(axis=0)).astype(np.float32)


def evaluate_prediction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    states: np.ndarray | None,
    eval_states: Iterable[str],
    network_ids: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    valid: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    meta = metadata or {}
    for state in eval_states:
        mask = _eval_state_mask(states, state, valid, len(y_true))
        true_state = np.asarray(y_true)[mask]
        pred_state = np.asarray(y_pred)[mask]
        n_timepoints = int(mask.sum())
        n_vertices = int(np.asarray(y_true).shape[1])
        vertex_corr = vertex_correlations(true_state, pred_state) if n_timepoints >= 2 else np.full(n_vertices, np.nan)
        base = {**meta, "eval_state": state, "n_timepoints": n_timepoints, "n_vertices": n_vertices}
        rows.append({**base, "metric": "vertexwise_correlation", "network": "all", "value": fisher_mean(vertex_corr)})
        if network_ids is None:
            continue
        network_avg = network_average_correlations(vertex_corr, network_ids)
        network_signal = network_signal_correlations(true_state, pred_state, network_ids) if n_timepoints >= 2 else []
        for item in [*network_avg, *network_signal]:
            rows.append({**base, **item})
        rows.append(
            {
                **base,
                "metric": "yeo17_network_average_correlation",
                "network": "all",
                "value": fisher_mean([item["value"] for item in network_avg]),
            }
        )
        rows.append(
            {
                **base,
                "metric": "yeo17_network_average_signal_correlation",
                "network": "all",
                "value": fisher_mean([item["value"] for item in network_signal]),
            }
        )
    return rows


def write_eval_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({key for row in rows for key in row} - set(EVAL_ROW_FIELDS))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*EVAL_ROW_FIELDS, *extra])
        writer.writeheader()
        writer.writerows(rows)
