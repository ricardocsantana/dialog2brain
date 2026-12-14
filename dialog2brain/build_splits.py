"""Regenerate the cross-validation split manifests, or check the tracked ones.

The split files in ``splits/`` are committed to the repository, because a
reproduction that silently reshuffles the folds is not a reproduction. This
script rebuilds them from the config and, by default, only *verifies* that the
result matches what is tracked (comparing the content hash). Pass ``--write`` to
actually overwrite them.

    python -m dialog2brain.build_splits           # verify
    python -m dialog2brain.build_splits --write   # regenerate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .data import resolve_path
from .splits import build_default_manifests, write_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or verify deterministic CV split manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--write", action="store_true", help="Overwrite the tracked split files instead of verifying them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    manifests = build_default_manifests(config)
    split_dir = resolve_path(config, config["splits"]["output_dir"])

    summary = {}
    mismatched = []
    for name, manifest in manifests.items():
        tracked_path = split_dir / f"{name}.json"
        tracked_hash = None
        if tracked_path.exists():
            tracked_hash = json.loads(tracked_path.read_text()).get("split_hash")
        matches = tracked_hash == manifest["split_hash"]
        if not matches and not args.write:
            mismatched.append(name)
        summary[name] = {
            "dataset": manifest["dataset"],
            "n_folds": manifest["n_folds"],
            "n_runs": manifest["n_runs"],
            "n_subjects": manifest["n_subjects"],
            "test_sizes": [len(fold["test"]) for fold in manifest["folds"]],
            "split_hash": manifest["split_hash"],
            "tracked_hash": tracked_hash,
            "matches_tracked": matches,
        }

    if args.write:
        summary["written"] = [str(path) for path in write_manifests(config, manifests)]
    print(json.dumps(summary, indent=2, sort_keys=True))
    if mismatched:
        print(
            f"\nERROR: regenerated splits differ from the tracked ones: {mismatched}. "
            "The available runs or the split config must have changed; results are not "
            "comparable to the paper's until this is resolved.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
