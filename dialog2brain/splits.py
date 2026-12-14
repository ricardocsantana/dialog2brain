from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .data import RunKey, discover_runs, resolve_path


def _ids(keys: list[RunKey]) -> list[str]:
    return [key.id for key in sorted(keys)]


def _hash_manifest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_kfold_manifest(
    runs: list[RunKey], *, dataset: str, n_folds: int, seed: int, n_validation_runs: int
) -> dict[str, Any]:
    if n_folds < 2:
        raise ValueError("Cross-validation requires at least two folds")
    if len(runs) < n_folds:
        raise ValueError(f"Cannot split {len(runs)} runs into {n_folds} folds")

    rng = random.Random(seed)
    by_subject: dict[str, list[RunKey]] = {}
    for key in runs:
        by_subject.setdefault(key.subject, []).append(key)

    test_by_fold: list[list[RunKey]] = [[] for _ in range(n_folds)]
    subjects = sorted(by_subject)
    rng.shuffle(subjects)
    for subject in subjects:
        keys = sorted(by_subject[subject])
        rng.shuffle(keys)
        available = list(range(n_folds))
        for key in keys:
            if not available:
                available = list(range(n_folds))
            min_size = min(len(test_by_fold[index]) for index in available)
            choices = [index for index in available if len(test_by_fold[index]) == min_size]
            fold = rng.choice(choices)
            test_by_fold[fold].append(key)
            available.remove(fold)

    folds = []
    all_ids = {key.id for key in runs}
    tested: list[str] = []
    for fold, test in enumerate(test_by_fold):
        fold_rng = random.Random(seed + 10_000 + fold)
        test_ids = {key.id for key in test}
        candidates = [key for key in runs if key.id not in test_ids]
        fold_rng.shuffle(candidates)
        validation: list[RunKey] = []
        used_subjects: set[str] = set()
        for key in candidates:
            if key.subject in used_subjects:
                continue
            validation.append(key)
            used_subjects.add(key.subject)
            if len(validation) == min(n_validation_runs, len(candidates)):
                break
        if len(validation) < min(n_validation_runs, len(candidates)):
            validation_ids = {key.id for key in validation}
            for key in candidates:
                if key.id in validation_ids:
                    continue
                validation.append(key)
                if len(validation) == min(n_validation_runs, len(candidates)):
                    break
        validation_ids = {key.id for key in validation}
        train = [key for key in runs if key.id not in test_ids and key.id not in validation_ids]
        if test_ids & validation_ids or test_ids & {key.id for key in train} or validation_ids & {key.id for key in train}:
            raise AssertionError(f"Split leakage in fold {fold}")
        tested.extend(key.id for key in test)
        folds.append({"fold": fold, "train": _ids(train), "validation": _ids(validation), "test": _ids(test)})

    if set(tested) != all_ids or len(tested) != len(all_ids):
        raise AssertionError("Every run must appear in exactly one test fold")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": dataset,
        "strategy": "subject_balanced_run_kfold",
        "seed": seed,
        "n_folds": n_folds,
        "n_validation_runs": n_validation_runs,
        "n_runs": len(runs),
        "n_subjects": len({key.subject for key in runs}),
        "folds": folds,
    }
    manifest["split_hash"] = _hash_manifest(manifest)
    return manifest


def build_default_manifests(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    # Linear ridge now uses the same seed/dataset/fold count as TRIBE fine-tuning
    # (both 10-fold), so it reuses dialog2brain_tribe_10fold directly instead of
    # generating its own byte-identical split file.
    seed = int(config["splits"]["seed"])
    n_validation_runs = int(config["splits"]["validation_runs"])
    return {
        "dialog2brain_tribe_10fold": build_kfold_manifest(
            discover_runs(config, "dialog2brain"),
            dataset="dialog2brain",
            n_folds=int(config["tribe"]["folds"]),
            seed=seed,
            n_validation_runs=n_validation_runs,
        ),
        "marseille_transfer_10fold": build_kfold_manifest(
            discover_runs(config, "marseille"),
            dataset="marseille",
            n_folds=int(config["transfer"]["folds"]),
            seed=seed,
            n_validation_runs=n_validation_runs,
        ),
    }


def write_manifests(config: dict[str, Any], manifests: dict[str, dict[str, Any]]) -> list[Path]:
    output_dir = resolve_path(config, config["splits"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, manifest in sorted(manifests.items()):
        path = output_dir / f"{name}.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths
