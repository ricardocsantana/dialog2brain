"""Expand the config into a flat job list -- one row per (condition, fold).

Every row is one Slurm array task. Keeping the expansion in one place means the
set of jobs that ran is always exactly what the config declares, and a manifest
CSV is a readable record of it: the reviewer can diff the manifest against the
directories under ``outputs/`` and see that nothing extra was run and nothing
was quietly dropped.

    python -m dialog2brain.manifest --family linear_ridge --output outputs/linear_manifest.csv
    python -m dialog2brain.manifest --family tribe_finetune --output outputs/tribe_manifest.csv
    python -m dialog2brain.manifest --family transfer --output outputs/transfer_manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .config import load_config


COLUMNS = ("family", "condition", "fold", "seed", "train_dataset", "eval_dataset", "run_name", "output_dir", "set")


def _rows_for_folds(base: dict[str, Any], n_folds: int) -> list[dict[str, Any]]:
    return [{**base, "fold": fold} for fold in range(int(n_folds))]


def build_manifest(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    default_seed = int(config["tribe"]["seed"])

    # --- Linear baselines: every condition x every fold ---------------------
    # `confound_conditions` are the same estimator against the motion-denoised
    # target; they carry their own train_dataset and output_dir.
    linear_items = [*config["linear"]["paper_conditions"], *(config["linear"].get("confound_conditions") or [])]
    for item in linear_items:
        dataset = item.get("train_dataset", "dialog2brain")
        base: dict[str, Any] = {
            "family": "linear_ridge",
            "condition": item["name"],
            "train_dataset": dataset,
            "eval_dataset": dataset,
        }
        if item.get("output_dir") is not None:
            base["output_dir"] = item["output_dir"]
        rows.extend(_rows_for_folds(base, config["linear"]["folds"]))

    # --- TRIBE fine-tuning: one entry per (condition, seed) -----------------
    known = {item["name"] for item in config["tribe"]["finetune_conditions"]}
    for item in config["tribe"]["manifest_conditions"]:
        name = item["condition"]
        if name not in known:
            raise KeyError(f"manifest_conditions references unknown TRIBE condition {name!r}")
        dataset = item.get("train_dataset", "dialog2brain")
        base = {
            "family": "tribe_finetune",
            "condition": name,
            "seed": int(item.get("seed", default_seed)),
            "train_dataset": dataset,
            "eval_dataset": dataset,
        }
        for key in ("run_name", "output_dir", "set"):
            if item.get(key) is not None:
                base[key] = item[key]
        rows.extend(_rows_for_folds(base, config["tribe"]["folds"]))

    # --- Cross-corpus transfer ----------------------------------------------
    for item in config["transfer"]["conditions"]:
        eval_dataset = item["eval_dataset"]
        base = {
            "family": "transfer",
            "condition": item["name"],
            "seed": default_seed,
            "train_dataset": item.get("train_dataset", "none"),
            "eval_dataset": eval_dataset if isinstance(eval_dataset, str) else "+".join(eval_dataset),
        }
        if item.get("set") is not None:
            base["set"] = item["set"]
        rows.extend(_rows_for_folds(base, config["transfer"]["folds"]))

    return rows


def write_manifest(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dialog2brain job manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/job_manifest.csv"))
    parser.add_argument("--family", action="append", default=[], choices=["linear_ridge", "tribe_finetune", "transfer"], help="Keep only this job family; may be repeated.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_manifest(load_config(args.config, args.set))
    if args.family:
        rows = [row for row in rows if row["family"] in set(args.family)]
    write_manifest(rows, args.output)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["family"]] = counts.get(row["family"], 0) + 1
    print(json.dumps({"output": str(args.output), "n_jobs": len(rows), "array": f"0-{len(rows) - 1}", "families": counts}, indent=2))


if __name__ == "__main__":
    main()
