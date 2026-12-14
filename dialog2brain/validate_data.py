from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import load_config
from .data import discover_runs, feature_path, required_modalities


def validate_dataset(config: dict[str, Any], dataset: str) -> dict[str, Any]:
    runs = discover_runs(config, dataset)
    modalities = required_modalities(config)
    missing: list[dict[str, str]] = []
    for key in runs:
        for modality in modalities:
            path = feature_path(config, dataset, key, modality)
            if not path.exists():
                missing.append({"run": key.id, "modality": modality, "path": str(path)})
    subjects = sorted({key.subject for key in runs})
    return {
        "dataset": dataset,
        "n_subjects": len(subjects),
        "n_runs": len(runs),
        "subjects": subjects,
        "modalities": modalities,
        "n_missing": len(missing),
        "missing_examples": missing[:20],
        "status": "pass" if not missing and runs else "fail",
    }


def validate_all(config: dict[str, Any]) -> dict[str, Any]:
    return {dataset: validate_dataset(config, dataset) for dataset in config["datasets"]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate configured extracted embedding files.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    print(json.dumps(validate_all(config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
