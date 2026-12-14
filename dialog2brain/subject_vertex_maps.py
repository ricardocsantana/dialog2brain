"""Aggregate per-fold, per-run vertex maps into per-subject group maps.

``tribe_finetune.run_condition`` saves one ``vertex_maps.npz`` per fold holding
the per-run held-out vertex-correlation maps (one row per test run) plus the true
and predicted comprehension-minus-production contrast maps. A subject's runs are
scattered across folds (each run held out once), so this collapses across
fold/run within a subject to a single map per subject:

* **correlations** (``corr__<state>``) are combined by Fisher mean (arctanh →
  mean → tanh), exactly matching ``aggregate.subject_means`` for the scalars, so
  the group map and the ROI barplot rest on the same per-run numbers.
* **contrasts** (comp - prod) are signed BOLD differences, not correlations, so
  they are combined by a plain (NaN-aware) mean.

Output ``subject_vertex_maps.npz`` has, for every state, a ``corr__<state>`` array
of shape ``(n_subjects, n_vertices)`` — feed it straight to
``vertex_stats.vertex_group_ttest`` (``correlations=True, alternative="greater"``)
— plus ``true_comp_minus_prod`` / ``predicted_comp_minus_prod`` of the same shape
for the contrast panel (``correlations=False, alternative="two-sided"``). The
``subjects`` array gives the row order.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

_CLIP = 0.999999  # matches metrics.fisher_mean


def _fisher_mean_maps(maps: np.ndarray) -> np.ndarray:
    """Fisher mean of stacked (k, n_vertices) correlation maps, NaN-aware."""
    z = np.arctanh(np.clip(maps, -_CLIP, _CLIP))
    with np.errstate(invalid="ignore"):
        mean_z = np.nanmean(z, axis=0)  # all-NaN column -> NaN (untested vertex)
    return np.tanh(mean_z)


def _mean_maps(maps: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nanmean(maps, axis=0)


def _load_fold_files(condition_dirs: Path | list[Path]) -> list[Path]:
    dirs = [condition_dirs] if isinstance(condition_dirs, Path) else list(condition_dirs)
    files = [path for directory in dirs for path in sorted(directory.glob("fold-*/vertex_maps.npz"))]
    if not files:
        raise FileNotFoundError(f"No fold-*/vertex_maps.npz under {', '.join(str(d) for d in dirs)}")
    return files


def aggregate_subject_vertex_maps(condition_dir: Path | list[Path]) -> dict[str, np.ndarray]:
    """Pass several directories to pool seeds: a subject's maps are Fisher-averaged
    over every (fold, run, seed) found across them, matching how
    ``aggregate.subject_means`` builds the scalars the tables report. One
    directory reproduces the single-seed behaviour the figures have always used.
    """
    corr_states: list[str] | None = None
    # subject -> key -> list of per-run maps
    corr_by_subject: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    true_by_subject: dict[str, list[np.ndarray]] = defaultdict(list)
    pred_by_subject: dict[str, list[np.ndarray]] = defaultdict(list)

    for path in _load_fold_files(condition_dir):
        data = np.load(path, allow_pickle=False)
        subjects = data["subjects"].astype(str)
        states = [s for s in data["eval_states"].astype(str)]
        if corr_states is None:
            corr_states = states
        elif corr_states != states:
            raise ValueError(f"eval_states mismatch in {path}: {states} vs {corr_states}")
        for state in states:
            arr = data[f"corr__{state}"]
            for subject, row in zip(subjects, arr):
                corr_by_subject[subject][state].append(row)
        for subject, row in zip(subjects, data["true_comp_minus_prod"]):
            true_by_subject[subject].append(row)
        for subject, row in zip(subjects, data["predicted_comp_minus_prod"]):
            pred_by_subject[subject].append(row)

    assert corr_states is not None
    subjects_sorted = sorted(corr_by_subject)
    out: dict[str, np.ndarray] = {"subjects": np.array(subjects_sorted)}
    for state in corr_states:
        out[f"corr__{state}"] = np.stack(
            [_fisher_mean_maps(np.stack(corr_by_subject[s][state])) for s in subjects_sorted]
        ).astype(np.float32)
    out["true_comp_minus_prod"] = np.stack(
        [_mean_maps(np.stack(true_by_subject[s])) for s in subjects_sorted]
    ).astype(np.float32)
    out["predicted_comp_minus_prod"] = np.stack(
        [_mean_maps(np.stack(pred_by_subject[s])) for s in subjects_sorted]
    ).astype(np.float32)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-subject vertex group maps from per-fold eval outputs.")
    parser.add_argument("--condition-dir", type=Path, required=True, nargs="+",
                        help="e.g. outputs/tribe_finetune/<condition>. Several dirs pool their seeds into one map per subject.")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to <first condition-dir>/subject_vertex_maps.npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = aggregate_subject_vertex_maps(args.condition_dir)
    output = args.output or args.condition_dir[0] / "subject_vertex_maps.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)
    n_subjects = len(out["subjects"])
    states = [k[len("corr__"):] for k in out if k.startswith("corr__")]
    print(f"wrote {output}  subjects={n_subjects}  states={states}  vertices={out[f'corr__{states[0]}'].shape[1]}")


if __name__ == "__main__":
    main()
