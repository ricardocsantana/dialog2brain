#!/usr/bin/env python
"""Run one row of a manifest -- the entry point every Slurm array task calls.

    python run_manifest_row.py outputs/tribe_manifest.csv --row 7

With no ``--row`` the row index comes from ``$SLURM_ARRAY_TASK_ID``, so a single
``sbatch --array=0-N`` covers a whole manifest.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


MODULE = {
    "linear_ridge": "dialog2brain.linear_ridge",
    "tribe_finetune": "dialog2brain.tribe_finetune",
    "transfer": "dialog2brain.transfer",
}


def build_command(row: dict[str, str], *, config: str, eval_only: bool) -> list[str]:
    family = row["family"]
    if family not in MODULE:
        raise ValueError(f"Unsupported job family {family!r}")
    command = [sys.executable, "-m", MODULE[family], "--condition", row["condition"], "--fold", row["fold"], "--config", config]
    if family != "transfer":
        command += ["--dataset", row.get("train_dataset") or "dialog2brain"]
    if row.get("output_dir"):
        command += [f"--output-dir={row['output_dir']}"]
    if family == "tribe_finetune" and row.get("run_name"):
        command += ["--run-name", row["run_name"]]
    if family != "linear_ridge":
        if eval_only:
            command += ["--eval-only"]
        for override in filter(None, (row.get("set") or "").split(";")):
            command += ["--set", override]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one dialog2brain manifest row.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--row", type=int, default=None, help="Defaults to $SLURM_ARRAY_TASK_ID.")
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--eval-only", action="store_true", help="Rescore existing checkpoints instead of retraining (tribe_finetune/transfer only).")
    args = parser.parse_args()

    row_index = args.row if args.row is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not 0 <= row_index < len(rows):
        raise IndexError(f"Manifest row {row_index} outside 0..{len(rows) - 1}")

    command = build_command(rows[row_index], config=args.config, eval_only=args.eval_only)
    print("Executing:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
