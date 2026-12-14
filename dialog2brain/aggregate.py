"""Collapse per-run metric rows into the tables the paper reports.

Each run writes one ``metrics.csv`` row per (eval state, metric, network). This
collapses them two different ways, and the difference matters:

* ``subject_means`` -> **one value per participant**, Fisher-z averaged over that
  participant's runs, folds *and* seeds. This is what the paper's tables and all
  significance tests use: the participant is the unit of replication, so the
  inference generalizes to the population rather than to this sample's runs. For
  the multi-seed conditions it also means a participant's number is the average
  over the three training seeds, not one arbitrary seed.
* ``fold_means`` -> one value per (fold, seed), averaged over participants. Kept
  because it is the natural unit for asking how much a run varies with the
  train/test partition, but it is *not* what the tables report.

``summarize_*`` then reduce those to mean/SD/SEM over whichever unit was chosen.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from .config import load_config
from .data import resolve_path
from .metrics import fisher_mean


GROUP_KEYS = ("family", "condition", "dataset", "eval_state", "metric", "network")


def _read_metrics(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob("*/fold-*/metrics.csv")):
        # Retired runs are parked under a dot-prefixed directory. They still
        # declare their original condition/dataset/seed, so including them would
        # silently pool a superseded variant into the live condition's mean.
        if path.parts[len(root.parts)].startswith("."):
            continue
        with path.open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No metrics.csv files found under {root}")
    return rows


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return math.nan
    return sum(finite) / len(finite)


def _std(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if len(finite) < 2:
        return 0.0
    mean = _mean(finite)
    return math.sqrt(sum((value - mean) ** 2 for value in finite) / (len(finite) - 1))


def fold_means(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    key_names = (*GROUP_KEYS, "fold", "seed")
    for row in rows:
        key = tuple(row.get(name, "") for name in key_names)
        grouped[key].append(float(row["value"]))
    return [
        {**dict(zip(key_names, key)), "value": _mean(values), "n_rows": len(values)}
        for key, values in sorted(grouped.items())
    ]


def subject_means(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """One Fisher-z-averaged value per (subject, condition, metric, network, ...).

    Collapses across fold/run/seed within a subject, unlike fold_means which
    collapses across subjects within a fold. This is the unit of replication
    for paired condition-vs-condition significance testing across subjects.
    """
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in (*GROUP_KEYS, "subject"))
        grouped[key].append(float(row["value"]))
    return [
        {**dict(zip((*GROUP_KEYS, "subject"), key)), "value": fisher_mean(values), "n_rows": len(values)}
        for key, values in sorted(grouped.items())
    ]


def summarize_folds(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[name]) for name in GROUP_KEYS)
        grouped[key].append(float(row["value"]))
    summary = []
    for key, values in sorted(grouped.items()):
        std = _std(values)
        summary.append(
            {
                **dict(zip(GROUP_KEYS, key)),
                "mean": _mean(values),
                "std": std,
                "sem": std / math.sqrt(len(values)),
                "n_folds": len(values),
            }
        )
    return summary


def summarize_subjects(subject_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Mean +/- SEM over subjects (n = subjects). The honest unit for the
    per-subject linear baseline: each subject's 3 runs are held out once across
    the 10 folds, so ``subject_means`` already gives per-subject LORO scores;
    this collapses those across subjects. Matches the pairing unit used by the
    Holm model-comparison tests.
    """
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in subject_rows:
        key = tuple(str(row[name]) for name in GROUP_KEYS)
        grouped[key].append(float(row["value"]))
    summary = []
    for key, values in sorted(grouped.items()):
        std = _std(values)
        summary.append(
            {
                **dict(zip(GROUP_KEYS, key)),
                "mean": _mean(values),
                "std": std,
                "sem": std / math.sqrt(len(values)) if values else math.nan,
                "n_subjects": len(values),
            }
        )
    return summary


def aggregate(input_dir: Path, output_dir: Path, prefix: str = "linear") -> dict[str, object]:
    rows = _read_metrics(input_dir)
    per_fold = fold_means(rows)
    summary = summarize_folds(per_fold)
    per_subject = subject_means(rows)
    subject_summary = summarize_subjects(per_subject)
    _write_rows(output_dir / f"{prefix}_all_metrics.csv", rows)
    _write_rows(output_dir / f"{prefix}_fold_means.csv", per_fold)
    _write_rows(output_dir / f"{prefix}_summary.csv", summary)
    _write_rows(output_dir / f"{prefix}_subject_means.csv", per_subject)
    _write_rows(output_dir / f"{prefix}_subject_summary.csv", subject_summary)
    return {
        "input": str(input_dir),
        "output": str(output_dir),
        "metric_rows": len(rows),
        "fold_rows": len(per_fold),
        "summary_rows": len(summary),
        "subject_rows": len(per_subject),
        "subject_summary_rows": len(subject_summary),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate dialog2brain metric CSVs.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/linear_ridge"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--prefix", default="linear", help="Filename prefix for the written tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = aggregate(
        resolve_path(config, args.input_dir),
        resolve_path(config, args.output_dir),
        prefix=args.prefix,
    )
    print(result)


if __name__ == "__main__":
    main()
