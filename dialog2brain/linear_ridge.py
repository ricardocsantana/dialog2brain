"""Linear encoding baselines: one condition x one fold per invocation.

The model is deliberately simple, and is the same for every condition -- only
the input modalities change:

* Concatenate the selected modality embeddings, each expanded by an **FIR
  delay bank** (``linear.delays``, in seconds on the 1 Hz export grid). The
  delays are built on the full contiguous run *before* any TR is dropped, so a
  lagged feature never crosses a run boundary or a gap left by masking.
* Fit **one ridge per participant** on that participant's non-test runs, with a
  per-vertex regularization strength (see ``ridge.kernel_ridge_fit_predict``).
  Participants are never pooled: each has their own vertex space in practice,
  and pooling would confound between-participant differences with the fit.
* Predict the held-out run and score it in every eval state.

The test runs of a fold are held out from everything above -- no alpha, band
weight, or feature statistic is ever computed on them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .data import RunData, RunKey, load_run, resolve_path
from .metrics import evaluate_prediction, write_eval_rows
from .ridge import kernel_ridge_fit_predict


def _parse_key(run_id: str) -> RunKey:
    subject = run_id.split("_", 1)[0]
    return RunKey(subject=subject, stem=run_id)


def _load_split(path: Path, fold: int) -> dict[str, list[RunKey]]:
    manifest = json.loads(path.read_text())
    row = next(item for item in manifest["folds"] if int(item["fold"]) == fold)
    return {name: [_parse_key(run_id) for run_id in row[name]] for name in ("train", "validation", "test")}


def _delay_matrix(x: np.ndarray, delays: list[int] | None) -> np.ndarray:
    """FIR delays for ONE contiguous run: (T, D) -> (T, D * n_delays).

    Same construction as himalaya's ``Delayer``. Delays are in samples on the
    1 Hz export grid, i.e. in seconds; the target already carries a 5 s HRF
    shift, so the window is centred near zero.
    """
    if not delays:
        return x
    n_samples, n_features = x.shape
    out = np.zeros((n_samples, n_features * len(delays)), dtype=x.dtype)
    for index, delay in enumerate(delays):
        beg, end = index * n_features, (index + 1) * n_features
        if delay == 0:
            out[:, beg:end] = x
        elif delay > 0:
            out[delay:, beg:end] = x[:-delay]
        else:
            out[: -abs(delay), beg:end] = x[abs(delay) :]
    return out


def _concat_features(run: RunData, modalities: list[str], delays: list[int] | None) -> np.ndarray:
    # Delay within each modality so its column block stays contiguous, which is
    # what the ColumnKernelizer band slices assume.
    return np.concatenate([_delay_matrix(run.features[name], delays) for name in modalities], axis=1)


def _group_sizes(run: RunData, modalities: list[str], delays: list[int] | None) -> list[int]:
    scale = len(delays) if delays else 1
    return [int(run.features[name].shape[1]) * scale for name in modalities]


def _xy_runid(
    run: RunData, modalities: list[str], run_index: int, delays: list[int] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, run-index) for one run; the run index groups the inner CV folds."""
    # Delays are applied to the full contiguous run inside _concat_features, then
    # the mask selects rows -- never the other way round.
    mask = ~(run.y == 0).all(axis=1)
    if run.valid is not None:  # FD mask, where the dataset ships one
        mask &= run.valid
    x = _concat_features(run, modalities, delays)[mask]
    return x, run.y[mask], np.full(x.shape[0], run_index, dtype=np.int32)


def _load_network_ids(config: dict[str, Any]) -> np.ndarray | None:
    raw = config.get("paths", {}).get("yeo17_network_ids")
    if not raw:
        return None
    path = resolve_path(config, raw)
    return np.load(path) if path.exists() else None


def run_condition(config: dict[str, Any], *, condition: str, fold: int, output_dir: Path, dataset: str = "dialog2brain") -> dict[str, Any]:
    modalities = condition.split("+")
    # Linear baselines use the same 10 folds as TRIBE fine-tuning, so a linear
    # row and a TRIBE row are always scored on the same held-out runs.
    split_path = resolve_path(config, config["splits"]["output_dir"]) / "dialog2brain_tribe_10fold.json"
    split = _load_split(split_path, fold)
    all_keys = sorted({key.id: key for keys in split.values() for key in keys}.values())
    runs = {key.id: load_run(config, dataset, key, modalities) for key in all_keys}
    test_ids = {key.id for key in split["test"]}
    by_subject: dict[str, list[RunData]] = {}
    for run in runs.values():
        by_subject.setdefault(run.key.subject, []).append(run)

    linear = config["linear"]
    banded_cfg = linear.get("banded", {})
    ridge_alphas = [float(value) for value in linear["ridge_alphas"]]
    backend_name = str(linear.get("backend", "numpy"))
    delays = [int(value) for value in linear.get("delays") or []] or None
    # One band over all features -> no group weighting to learn, so the fit is
    # plain ridge with a continuous per-vertex alpha. See ridge.py.
    single_group = bool(banded_cfg.get("single_group", False))

    rows = []
    network_ids = _load_network_ids(config)
    run_dir = output_dir / condition / f"fold-{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)

    for subject, subject_runs in by_subject.items():
        tests = [run for run in subject_runs if run.key.id in test_ids]
        train = [run for run in subject_runs if run.key.id not in test_ids]
        if not tests or not train:
            continue
        parts = [_xy_runid(run, modalities, index, delays) for index, run in enumerate(train)]
        x_train = np.concatenate([part[0] for part in parts])
        y_train = np.concatenate([part[1] for part in parts])
        run_ids = np.concatenate([part[2] for part in parts])
        # Standardization happens inside the fitted pipeline, so the test
        # features are handed over raw.
        x_test = _concat_features(tests[0], modalities, delays)
        group_sizes = _group_sizes(tests[0], modalities, delays)
        if single_group:
            group_sizes = [sum(group_sizes)]
        prediction, deltas = kernel_ridge_fit_predict(
            x_train,
            y_train,
            x_test,
            group_sizes=group_sizes,
            run_ids=run_ids,
            alphas=ridge_alphas,
            n_iter=int(banded_cfg.get("n_iter", 20)),
            n_targets_batch=int(banded_cfg.get("n_targets_batch", 500)),
            max_cv_splits=int(banded_cfg.get("max_cv_splits", 5)),
            random_state=int(banded_cfg.get("random_state", 0)),
            two_stage=bool(banded_cfg.get("two_stage", True)),
            perc_top_voxels=float(banded_cfg.get("perc_top_voxels", 60.0)),
            hg_max_iter=int(banded_cfg.get("hg_max_iter", 10)),
            stage2_cv=int(banded_cfg.get("stage2_cv", 5)),
            backend_name=backend_name,
        )
        np.save(run_dir / f"{tests[0].key.id}_deltas.npy", deltas)
        if linear.get("save_predictions", False):
            np.save(run_dir / f"{tests[0].key.id}_prediction.npy", prediction)
        rows.extend(
            evaluate_prediction(
                tests[0].y,
                prediction,
                states=tests[0].states,
                eval_states=config["evaluation"]["eval_states"],
                network_ids=network_ids,
                valid=tests[0].valid,
                metadata={
                    "family": "linear_ridge",
                    "condition": condition,
                    "dataset": dataset,
                    "subject": subject,
                    "run": tests[0].key.id,
                    "fold": fold,
                    "seed": "",
                    "modalities": ",".join(modalities),
                },
            )
        )
    write_eval_rows(run_dir / "metrics.csv", rows)
    return {"condition": condition, "fold": fold, "rows": len(rows), "output": str(run_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one linear ridge baseline fold.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", required=True, help="'+'-joined modality names, e.g. audio_operator+audio_participant")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/linear_ridge"))
    parser.add_argument("--backend", default=None, choices=["numpy", "torch", "torch_cuda"], help="Override linear.backend (himalaya backend).")
    parser.add_argument("--delays", default=None, help="Override linear.delays, e.g. '-5,-4,-3,-2,-1,0,1,2,3'; 'none' disables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.backend is not None:
        config["linear"]["backend"] = args.backend
    if args.delays is not None:
        config["linear"]["delays"] = (
            [] if args.delays.strip().lower() in ("none", "") else [int(v) for v in args.delays.split(",")]
        )
    output_dir = resolve_path(config, args.output_dir)
    print(json.dumps(run_condition(config, condition=args.condition, fold=args.fold, output_dir=output_dir, dataset=args.dataset), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
