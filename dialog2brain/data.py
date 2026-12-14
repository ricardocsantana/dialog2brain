from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import STATE_TO_ID


@dataclass(frozen=True, order=True)
class RunKey:
    subject: str
    stem: str

    @property
    def id(self) -> str:
        return self.stem


@dataclass(frozen=True)
class RunData:
    key: RunKey
    y: np.ndarray
    features: dict[str, np.ndarray]
    states: np.ndarray
    # Per-TR validity (True = keep). None for datasets with no `fd_mask`
    # modality, in which case no TR is dropped.
    valid: np.ndarray | None = None


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    config_path = Path(config.get("_config_path", "configs/paper.yaml")).resolve()
    return (config_path.parent.parent / path).resolve()


def dataset_root(config: dict[str, Any], dataset: str) -> Path:
    path_key = config["datasets"][dataset]["embeddings"]
    return resolve_path(config, config["paths"][path_key])


def modality_dir(config: dict[str, Any], dataset: str, modality: str) -> str:
    try:
        return str(config["datasets"][dataset]["modality_dirs"][modality])
    except KeyError as error:
        raise KeyError(f"No modality mapping for {dataset}.{modality}") from error


def parse_brain_file(path: Path) -> RunKey:
    subject = next(part for part in path.parts if re.fullmatch(r"sub-\d+", part))
    suffix = "_brain.parquet"
    if not path.name.endswith(suffix):
        raise ValueError(f"Not a brain parquet: {path}")
    return RunKey(subject=subject, stem=path.name[: -len(suffix)])


def discover_runs(config: dict[str, Any], dataset: str) -> list[RunKey]:
    root = dataset_root(config, dataset)
    brain = modality_dir(config, dataset, "brain")
    return sorted(parse_brain_file(path) for path in root.glob(f"sub-*/{brain}/*_brain.parquet"))


def feature_path(config: dict[str, Any], dataset: str, key: RunKey, modality: str) -> Path:
    root = dataset_root(config, dataset)
    folder = modality_dir(config, dataset, modality)
    suffix = "brain" if modality == "brain" else folder
    return root / key.subject / folder / f"{key.id}_{suffix}.parquet"


def required_modalities(config: dict[str, Any]) -> list[str]:
    """Every modality any declared experiment reads, plus the brain target."""
    features = {"brain"}
    for condition in config["linear"]["paper_conditions"]:
        features.update(condition["modalities"])
    for condition in config["tribe"]["finetune_conditions"]:
        features.update(condition["modalities"])
    features.add("speaker_state")  # always read, for the eval-state labels
    return sorted(features)


def read_parquet_matrix(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "time" in frame:
        frame = frame.drop(columns=["time"])
    return np.nan_to_num(frame.to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _pool_bounds(n_source: int, n_rows: int, index: int) -> tuple[int, int]:
    start = int(np.floor(index * n_source / n_rows))
    stop = int(np.ceil((index + 1) * n_source / n_rows))
    return start, max(start + 1, stop)


def adaptive_pool_rows(values: np.ndarray, n_rows: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] == n_rows:
        return values
    if values.shape[0] == 0 or n_rows <= 0:
        raise ValueError("Cannot pool empty arrays")
    out = np.empty((n_rows, values.shape[1]), dtype=np.float32)
    for index in range(n_rows):
        start, stop = _pool_bounds(values.shape[0], n_rows, index)
        out[index] = values[start:stop].mean(axis=0)
    return out


def speaker_state_ids(one_hot: np.ndarray) -> np.ndarray:
    """Merge pooled speaker labels with explicit dialogue-state precedence."""
    values = np.asarray(one_hot, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError(f"speaker_state must have at least four columns, got {values.shape}")
    none = values[:, STATE_TO_ID["none"]] > 0
    production = values[:, STATE_TO_ID["production"]] > 0
    comprehension = values[:, STATE_TO_ID["comprehension"]] > 0
    overlap = values[:, STATE_TO_ID["overlap"]] > 0

    states = np.full(values.shape[0], STATE_TO_ID["none"], dtype=np.int8)
    states[comprehension & ~production] = STATE_TO_ID["comprehension"]
    states[production & ~comprehension] = STATE_TO_ID["production"]
    states[overlap | (production & comprehension)] = STATE_TO_ID["overlap"]
    states[none & production & ~comprehension & ~overlap] = STATE_TO_ID["production"]
    states[none & comprehension & ~production & ~overlap] = STATE_TO_ID["comprehension"]
    return states


def speaker_states(config: dict[str, Any], dataset: str, key: RunKey, n_rows: int) -> np.ndarray:
    one_hot = adaptive_pool_rows(read_parquet_matrix(feature_path(config, dataset, key, "speaker_state")), n_rows)
    return speaker_state_ids(one_hot)


def fd_valid(config: dict[str, Any], dataset: str, key: RunKey, n_rows: int) -> np.ndarray | None:
    """Per-TR framewise-displacement validity, for datasets that ship a mask.

    Returns ``None`` when the dataset declares no ``fd_mask`` modality, so the
    measured-target conditions are unaffected. Where a mask exists it is applied
    the same way the conversational-state masks are: flagged TRs are excluded
    from the training loss and from every metric, rather than interpolated.
    If the mask is on a finer grid than the target, an output TR is valid only
    when every source sample pooled into it is valid.
    """
    try:
        folder = modality_dir(config, dataset, "fd_mask")
    except KeyError:
        return None
    path = dataset_root(config, dataset) / key.subject / folder / f"{key.id}_fdmask.parquet"
    if not path.exists():
        raise FileNotFoundError(f"fd_mask is configured for {dataset} but missing: {path}")
    valid = pd.read_parquet(path, columns=["valid"])["valid"].to_numpy(dtype=bool)
    if len(valid) == n_rows:
        return valid
    if len(valid) < n_rows:
        raise ValueError(f"fd_mask {path.name} has {len(valid)} rows < target {n_rows}")
    out = np.ones(n_rows, dtype=bool)
    for index in range(n_rows):
        start, stop = _pool_bounds(len(valid), n_rows, index)
        out[index] = bool(valid[start:stop].all())
    return out


def load_run(config: dict[str, Any], dataset: str, key: RunKey, modalities: list[str]) -> RunData:
    y = read_parquet_matrix(feature_path(config, dataset, key, "brain"))
    features = {
        modality: adaptive_pool_rows(read_parquet_matrix(feature_path(config, dataset, key, modality)), len(y))
        for modality in modalities
    }
    return RunData(
        key=key,
        y=y,
        features=features,
        states=speaker_states(config, dataset, key, len(y)),
        valid=fd_valid(config, dataset, key, len(y)),
    )
