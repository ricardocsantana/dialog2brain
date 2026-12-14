"""TRIBE fine-tuning: one condition x one fold per invocation.

The backbone is the public TRIBE v2 encoder (``tribev2.model.FmriEncoder``),
initialized from its released checkpoint and fine-tuned end-to-end to predict
fsaverage5 BOLD from conversation embeddings. Conditions differ only in what
this file does to that backbone, all declared in ``tribe.finetune_conditions``:

* **modalities** -- which embedding streams are fed in. TRIBE was pretrained on
  a single mixed audio stream; the dual-audio conditions instead feed the two
  speakers separately and merge them back into the pretrained audio slot with a
  learned linear layer (``apply_audio_projection_adapter``), which is what keeps
  the pretrained audio projector loadable.
* **pretrained** -- ``false`` starts from random weights, isolating what the
  pretrained initialization is worth.
* **masks** -- restricts the *training loss* (never the input) to one
  conversational state.
* **projector_hidden_sizes** -- widens the input projector into an MLP,
  single-modality conditions only. Used for the capacity-matched floor: it asks
  whether the speaker-state condition scores low because its projector is the
  one layer with no pretrained counterpart, or simply because four input
  dimensions is all it has.
* **absent_modalities** -- the nested controls. The speaker state takes the
  text slot (its own 4->384 projector, never modality-dropped), so the audio
  and video projectors, audio merge, trunk and readout all load pretrained, and
  the listed inputs are withheld (fed as zeros). State-only, state+audio/video
  and state+confederate-only models therefore share one architecture and
  differ only in what they are fed.
* **state_injection: additive** -- the alternative nested design that keeps
  text: the state is added to every trunk token (``apply_state_injection``)
  instead of taking a slot, so state-only, state+text and state+all models
  share one architecture with every pretrained projector loaded.
* **freeze_backbone** -- every tensor loaded from TRIBE (projectors, trunk)
  stays fixed; only the participant readout and the layers with no pretrained
  counterpart (the dual-audio merge) train. Separates adapting the shared
  representation from learning participant-specific readouts.

Every condition is trained on the fold's train runs, model-selected on its
validation runs by whole-window validation loss, and scored once on its held-out
test runs. Nothing about the test runs enters training or model selection.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import load_config
from .data import RunKey, fd_valid, feature_path, read_parquet_matrix, resolve_path, speaker_states
from .linear_ridge import _load_split
from .metrics import evaluate_prediction, state_contrast_map, state_vertex_maps, write_eval_rows


# (n_layers, width) of each modality's exported embedding. The four sensory
# modalities are the last-two-layer activations of their respective encoders;
# `speaker_state` is not an embedding at all but the 4-way one-hot of who is
# speaking, used only by the speaker-state-only baseline.
FEATURE_SHAPES = {
    "text": (2, 3072),
    "audio": (2, 1024),
    "audio_operator": (2, 1024),
    "audio_participant": (2, 1024),
    "video": (2, 1408),
    "speaker_state": (1, 4),
}

def _dual_audio_widths(model_modalities: list[str], hidden: int) -> dict[str, int]:
    # Splits hidden evenly across modality "groups" -- each non-audio modality is
    # its own group, and the two audio streams together form one more group (so
    # a text+video+dual-audio model gets three 384-wide groups, matching the
    # original hardcoded widths; dropping a modality just widens the remaining
    # groups instead of leaving the projector-width sum short of hidden).
    audio_names = {"audio_operator", "audio_participant"}
    non_audio = [name for name in model_modalities if name not in audio_names]
    n_groups = len(non_audio) + 1
    share = hidden // n_groups
    widths = {name: share for name in non_audio}
    widths["audio_operator"] = share // 2
    widths["audio_participant"] = share - widths["audio_operator"]
    return widths

MODEL_MODALITY = {"text_without_tags": "text"}

DEFAULT_BRAIN_CONFIG = {
    "low_rank_head": 2048,
    "hidden": 1152,
    "extractor_aggregation": "cat",
    "layer_aggregation": "cat",
    "combiner": None,
    "encoder": {"depth": 8},
    "subject_layers": {"subject_dropout": 0.1},
    "subject_embedding": False,
    "modality_dropout": 0.3,
}


@dataclass(frozen=True)
class NeuralRun:
    key: RunKey
    y: np.ndarray
    states: np.ndarray
    features: dict[str, np.ndarray]
    n_timepoints: int
    # Per-TR validity. False only for TRs that were zero-padded to reach the
    # model's window length (Marseille runs are shorter than one window); those
    # are excluded from the loss and from every metric.
    valid: np.ndarray = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Window:
    run_index: int
    start: int


def _condition(config: dict[str, Any], name: str) -> dict[str, Any]:
    for item in config["tribe"]["finetune_conditions"]:
        if item["name"] == name:
            return dict(item)
    if config["tribe"]["best_architecture"]["name"] == name:
        return dict(config["tribe"]["best_architecture"])
    raise KeyError(f"Unknown TRIBE condition {name!r}")


def _model_name(modality: str) -> str:
    return MODEL_MODALITY.get(modality, modality)


def _split_file(config: dict[str, Any], dataset: str, split_name: str | None) -> Path:
    if split_name is None:
        split_name = (config["splits"].get("dataset_split") or {}).get(dataset)
    if split_name is None:
        split_name = "dialog2brain_tribe_10fold" if dataset.startswith("dialog2brain") else "marseille_transfer_10fold"
    return resolve_path(config, config["splits"]["output_dir"]) / f"{split_name}.json"


def _load_network_ids(config: dict[str, Any]) -> np.ndarray | None:
    raw = config.get("paths", {}).get("yeo17_network_ids")
    if not raw:
        return None
    path = resolve_path(config, raw)
    return np.load(path) if path.exists() else None


def _parquet_shape(path: Path) -> tuple[int, int]:
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    columns = meta.num_columns - (1 if "time" in pq.ParquetFile(path).schema.names else 0)
    return meta.num_rows, columns


def _dry_run_summary(config: dict[str, Any], dataset: str, split: dict[str, list[RunKey]], modalities: list[str], model_modalities: list[str]) -> dict[str, Any]:
    sample = next(iter(split["train"] or split["validation"] or split["test"]))
    shapes = {"brain": _parquet_shape(feature_path(config, dataset, sample, "brain"))}
    for modality in modalities:
        shapes[modality] = _parquet_shape(feature_path(config, dataset, sample, modality))
    return {
        "dataset": dataset,
        "modalities": modalities,
        "model_modalities": model_modalities,
        "sample_run": sample.id,
        "split_runs": {name: len(keys) for name, keys in split.items()},
        "subjects": len({key.subject for keys in split.values() for key in keys}),
        "sample_shapes": shapes,
    }


def _read_feature(config: dict[str, Any], dataset: str, key: RunKey, source: str) -> tuple[str, np.ndarray]:
    model_name = _model_name(source)
    values = read_parquet_matrix(feature_path(config, dataset, key, source))
    layers, dim = FEATURE_SHAPES[model_name]
    expected = layers * dim
    if values.shape[1] != expected:
        raise ValueError(f"{key.id}/{source}: got {values.shape[1]} columns, expected {expected}")
    return model_name, values.reshape(values.shape[0], layers, dim)


def load_runs(config: dict[str, Any], dataset: str, keys: list[RunKey], modalities: list[str]) -> list[NeuralRun]:
    runs = []
    for key in keys:
        y = read_parquet_matrix(feature_path(config, dataset, key, "brain"))
        features: dict[str, np.ndarray] = {}
        for source in modalities:
            name, values = _read_feature(config, dataset, key, source)
            if name in features:
                raise ValueError(f"Condition maps multiple sources to model modality {name!r}")
            features[name] = values
        states = speaker_states(config, dataset, key, len(y))
        valid = fd_valid(config, dataset, key, len(y))
        if valid is None:
            valid = np.ones(len(y), dtype=bool)
        runs.append(NeuralRun(key=key, y=y, states=states, features=features, n_timepoints=len(y), valid=valid))
    return runs


def _pad_runs(runs: list[NeuralRun], duration: int) -> list[NeuralRun]:
    padded = []
    for run in runs:
        if len(run.y) >= duration:
            padded.append(run)
            continue
        missing = duration - len(run.y)
        y = np.pad(run.y, ((0, missing), (0, 0)))
        states = np.pad(run.states, (0, missing))
        valid = np.pad(run.valid, (0, missing))  # padded TRs -> invalid (False)
        features = {}
        for name, values in run.features.items():
            target = max(len(values), int(np.ceil(duration * len(values) / max(len(run.y), 1))))
            features[name] = np.pad(values, ((0, target - len(values)), (0, 0), (0, 0)))
        padded.append(NeuralRun(key=run.key, y=y, states=states, features=features, n_timepoints=run.n_timepoints, valid=valid))
    return padded


def make_windows(runs: list[NeuralRun], duration: int, stride: int) -> list[Window]:
    windows = []
    for run_index, run in enumerate(runs):
        final = max(0, len(run.y) - duration)
        starts = list(range(0, final + 1, stride)) or [0]
        if starts[-1] != final:
            starts.append(final)
        windows.extend(Window(run_index, start) for start in starts)
    return windows


class WindowDataset(Dataset):
    def __init__(self, runs: list[NeuralRun], windows: list[Window], subjects: dict[str, int], duration: int, jitter: int = 0) -> None:
        self.runs = runs
        self.windows = windows
        self.subjects = subjects
        self.duration = duration
        self.jitter = jitter

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.windows[index]
        run = self.runs[ref.run_index]
        start = ref.start
        if self.jitter:
            start = min(max(0, start + random.randint(-self.jitter, self.jitter)), max(0, len(run.y) - self.duration))
        stop = start + self.duration
        item: dict[str, Any] = {
            "fmri": torch.from_numpy(run.y[start:stop].T.copy()),
            "state_ids": torch.from_numpy(run.states[start:stop].copy()).long(),
            "valid_ids": torch.from_numpy(run.valid[start:stop].copy()).bool(),
            "subject_id": torch.tensor(self.subjects[run.key.subject], dtype=torch.long),
            "run_index": torch.tensor(ref.run_index),
            "start": torch.tensor(start),
        }
        for name, values in run.features.items():
            ratio = len(values) / max(len(run.y), 1)
            target_rows = max(1, int(round(self.duration * ratio)))
            f_start = int(round(start * ratio))
            f_stop = min(f_start + target_rows, len(values))
            window = values[f_start:f_stop]
            if len(window) < target_rows:
                window = np.pad(window, ((0, target_rows - len(window)), (0, 0), (0, 0)))
            item[name] = torch.from_numpy(np.moveaxis(window[:target_rows], 0, -1).copy())
        return item


def collate(batch: list[dict[str, Any]]) -> Any:
    from neuralset.dataloader import SegmentData
    from neuralset.segments import Segment

    data = {key: torch.stack([item[key] for item in batch]) for key in batch[0] if key not in {"run_index", "start"}}
    segments = [Segment(start=float(item["start"]), duration=float(item["fmri"].shape[-1]), timeline=str(int(item["run_index"]))) for item in batch]
    return SegmentData(segments=segments, data=data)


def _project_modality(model: nn.Module, batch: Any, modality: str, width: int, reference: torch.Tensor) -> torch.Tensor:
    batch_size, timesteps = reference.shape[0], reference.shape[-1]
    if modality not in batch.data:
        return torch.zeros(batch_size, timesteps, width, device=reference.device)
    data = batch.data[modality].float()
    if data.ndim == 3:
        data = data.unsqueeze(1)
    if model.config.layer_aggregation == "mean":
        data = data.mean(1)
    else:
        data = data.flatten(1, 2)
    data = model.projectors[modality](data.transpose(1, 2))
    # The speaker state is never modality-dropped, matching the
    # speaker-state-only baseline (which runs without modality dropout).
    if model.config.modality_dropout > 0 and model.training and modality != "speaker_state":
        mask = torch.rand(batch_size, device=data.device) < model.config.modality_dropout
        data[mask] = 0
    return data


def apply_audio_projection_adapter(model: nn.Module, widths: dict[str, int], pretrained_audio_width: int) -> None:
    audio_modalities = [name for name in ("audio_operator", "audio_participant") if name in model.feature_dims]
    if len(audio_modalities) != 2:
        raise ValueError("Audio projection adapter requires both audio streams")
    if sum(widths.values()) != model.config.hidden:
        raise ValueError(f"Projector widths must sum to hidden={model.config.hidden}")
    projectors = nn.ModuleDict()
    for modality, (layers, dim) in model.feature_dims.items():
        input_dim = layers * dim if model.config.layer_aggregation == "cat" else dim
        output_dim = pretrained_audio_width if modality in audio_modalities else widths[modality]
        projectors[modality] = model.config.projector.build(input_dim, output_dim)
    model.projectors = projectors
    model.audio_merge = nn.Linear(pretrained_audio_width * len(audio_modalities), sum(widths[name] for name in audio_modalities))
    model.combiner = nn.Identity()
    model._dialog2brain_audio_adapter = {"audio_modalities": audio_modalities, "widths": widths, "pretrained_audio_width": pretrained_audio_width}

    def aggregate(batch: Any) -> torch.Tensor:
        tensors = []
        audio_tensors = []
        # With every stimulus modality absent (the additive state-only control),
        # the speaker-state input is the only tensor that carries batch/time.
        reference = next((batch.data[name] for name in model.feature_dims if name in batch.data), batch.data.get("speaker_state"))
        if reference is None:
            # Every input withheld (C1 clock-only control): take batch/time from the target,
            # (batch, vertices, time), so all slots are zeros and only the time-position
            # embedding varies over the window.
            reference = batch.data["fmri"]
        for modality in model.feature_dims:
            if modality in audio_modalities:
                audio_tensors.append(_project_modality(model, batch, modality, pretrained_audio_width, reference))
            else:
                tensors.append(_project_modality(model, batch, modality, widths[modality], reference))
        insert_at = min(list(model.feature_dims).index(name) for name in audio_modalities)
        tensors.insert(insert_at, model.audio_merge(torch.cat(audio_tensors, dim=-1)))
        return torch.cat(tensors, dim=-1)

    model.aggregate_features = aggregate


def apply_state_injection(model: nn.Module) -> None:
    """Add the speaker state to every trunk token, keeping all three stimulus slots.

    The slot design gives the state the text slot, which removes text. To test
    linguistic content beyond state, the state instead enters as an additive
    embedding (like a positional or subject embedding), so every pretrained
    projector -- text included -- still loads. The layer is zero-initialized,
    so at step 0 a state+stimulus model computes exactly what the stimulus-only
    model does. The state is never modality-dropped.
    """
    model.state_proj = nn.Linear(FEATURE_SHAPES["speaker_state"][1], model.config.hidden)
    nn.init.zeros_(model.state_proj.weight)
    nn.init.zeros_(model.state_proj.bias)
    base_aggregate = model.aggregate_features

    def aggregate(batch: Any) -> torch.Tensor:
        state = batch.data["speaker_state"].float().flatten(1, 2).transpose(1, 2)  # B, T, 4
        return base_aggregate(batch) + model.state_proj(state)

    model.aggregate_features = aggregate


def apply_state_text_fusion(model: nn.Module) -> None:
    """Fuse the speaker state into the text slot with a learned merge.

    The additive design under-learns the state when text is present (a small
    zero-init addition is swamped by the pretrained text projection), so here
    the state gets its own projector and the two are merged back to the text
    slot's width by a new linear layer -- the same pattern as the dual-audio
    fusion. Audio and video slots, trunk and readout still load pretrained, and
    the text projector loads too; only the state projector and the merge start
    random. The state is never modality-dropped.
    """
    adapter = model._dialog2brain_audio_adapter
    if next(iter(model.feature_dims)) != "text":
        raise ValueError("text fusion expects text to be the first (slot-0) modality")
    width = adapter["widths"]["text"]
    model.state_proj = model.config.projector.build(FEATURE_SHAPES["speaker_state"][1], width)
    model.text_state_merge = nn.Linear(2 * width, width)
    base_aggregate = model.aggregate_features

    def aggregate(batch: Any) -> torch.Tensor:
        out = base_aggregate(batch)
        state = batch.data["speaker_state"].float().flatten(1, 2).transpose(1, 2)  # B, T, 4
        fused = model.text_state_merge(torch.cat([out[..., :width], model.state_proj(state)], dim=-1))
        return torch.cat([fused, out[..., width:]], dim=-1)

    model.aggregate_features = aggregate


def build_model(modalities: list[str], n_vertices: int, duration: int, n_subjects: int, *, audio_fusion: str | None = None, projector_hidden_sizes: list[int] | None = None, state_injection: str | None = None) -> nn.Module:
    from neuraltrain.models.common import SubjectLayers
    from tribev2.model import FmriEncoder

    config = FmriEncoder(**DEFAULT_BRAIN_CONFIG)
    if projector_hidden_sizes:
        # Capacity-matched floor: the input projector is the one layer the
        # speaker-state condition cannot load pretrained, so a reviewer can ask
        # whether its score is held down by that layer rather than by having
        # only four input dimensions. Widening it turns that into a test --- if
        # the floor does not move, it is input-limited, not capacity-limited.
        # Applied to every projector, so it is only meaningful (and only
        # allowed) for single-modality conditions.
        if len(modalities) != 1:
            raise ValueError("projector_hidden_sizes is only supported for single-modality conditions")
        config.projector = config.projector.model_copy(update={"hidden_sizes": list(projector_hidden_sizes)})
    if len(modalities) == 1:
        # TRIBE's modality dropout randomly zeroes whole modalities so the model
        # cannot lean on any single one. With only one modality that would zero
        # the entire input on 30% of training windows, which is not a robustness
        # penalty but a different (degenerate) task, so it is switched off for
        # the single-modality baselines.
        config.modality_dropout = 0.0
    assert config.subject_layers is not None
    config.subject_layers.n_subjects = n_subjects
    if isinstance(config.projector, SubjectLayers):
        config.projector.n_subjects = n_subjects
    model = config.build({name: FEATURE_SHAPES[name] for name in modalities}, n_vertices, duration)
    if audio_fusion == "linear" and {"audio_operator", "audio_participant"}.issubset(modalities):
        widths = _dual_audio_widths(modalities, config.hidden)
        apply_audio_projection_adapter(model, widths, pretrained_audio_width=config.hidden // 3)
    if state_injection == "additive":
        if not hasattr(model, "_dialog2brain_audio_adapter"):
            raise ValueError("state_injection requires the dual-audio adapter architecture")
        apply_state_injection(model)
    elif state_injection == "text_fusion":
        if not hasattr(model, "_dialog2brain_audio_adapter"):
            raise ValueError("state_injection requires the dual-audio adapter architecture")
        apply_state_text_fusion(model)
    elif state_injection is not None:
        raise ValueError(f"Unknown state_injection {state_injection!r}")
    return model


def _resize_subject_tensor(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
    if source.ndim < 1 or target.ndim < 1 or source.shape[1:] != target.shape[1:]:
        return None
    out = target.clone()
    fill = source.mean(dim=0, keepdim=True).to(dtype=target.dtype)
    out[:] = fill
    rows = min(source.shape[0], target.shape[0])
    out[:rows] = source[:rows].to(dtype=target.dtype)
    return out


def assert_pretrained_compatible(preload: dict[str, Any], *, checkpoint: Path, context: str, expect_random: tuple[str, ...] = ()) -> None:
    """Fail loudly if a 'pretrained' run silently left weights at random init.

    A tensor whose shape does not match the checkpoint is skipped by
    ``load_checkpoint_partial`` and stays random, which looks like a pretrained
    run but is not one. ``expect_random`` names the projectors that legitimately
    have no pretrained counterpart (the speaker-state input, which TRIBE was
    never pretrained with); everything else is an error.
    """
    def _expected(key: str) -> bool:
        return any(str(key).startswith(f"model.projectors.{name}.") for name in expect_random)

    skipped = [key for key in list(preload.get("skipped") or []) if not _expected(key)]
    dual_audio_skipped = list(preload.get("dual_audio_skipped") or [])
    if not skipped and not dual_audio_skipped:
        return
    raise RuntimeError(
        f"{context} requested pretrained checkpoint {checkpoint}, but some tensors had incompatible shapes. "
        f"skipped={skipped[:20]} dual_audio_skipped={dual_audio_skipped}. "
        "Use a checkpoint-compatible architecture (merged audio or audio_fusion='linear') or set pretrained:false."
    )


READOUT_PREFIXES = ("model.predictor.", "model.low_rank_head.")


def freeze_pretrained_backbone(module: nn.Module, preload: dict[str, Any]) -> dict[str, Any]:
    """Freeze every pretrained tensor except the participant readout.

    Tensors with no checkpoint counterpart (``preload["missing"]``, e.g. the
    dual-audio merge) stay trainable: freezing them would fix a random layer
    inside the network rather than keep the pretrained representation.
    """
    random_init = set(preload["missing"])
    trainable, frozen = [], 0
    for name, param in module.named_parameters():
        param.requires_grad = name.startswith(READOUT_PREFIXES) or name in random_init
        if param.requires_grad:
            trainable.append(name)
        else:
            frozen += param.numel()
    n_trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return {"frozen_backbone": True, "trainable_tensors": trainable, "trainable_params": n_trainable, "frozen_params": frozen}


def load_checkpoint_partial(module: nn.Module, path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    source = checkpoint.get("state_dict", checkpoint)
    target = module.state_dict()
    audio_copied, audio_skipped = [], []
    audio_weight = source.get("model.projectors.audio.weight")
    audio_bias = source.get("model.projectors.audio.bias")
    if audio_weight is not None and {"model.projectors.audio_operator.weight", "model.projectors.audio_participant.weight"}.issubset(target):
        rows = target["model.projectors.audio_operator.weight"].shape[0]
        if audio_weight.shape == target["model.projectors.audio_operator.weight"].shape:
            for name in ("audio_operator", "audio_participant"):
                target[f"model.projectors.{name}.weight"] = audio_weight.to(dtype=target[f"model.projectors.{name}.weight"].dtype)
                audio_copied.append(f"model.projectors.{name}.weight")
                if audio_bias is not None and f"model.projectors.{name}.bias" in target and audio_bias.shape == target[f"model.projectors.{name}.bias"].shape:
                    target[f"model.projectors.{name}.bias"] = audio_bias.to(dtype=target[f"model.projectors.{name}.bias"].dtype)
                    audio_copied.append(f"model.projectors.{name}.bias")
        else:
            audio_skipped.append({"source": tuple(audio_weight.shape), "target_rows": int(rows)})
    loaded, resized, skipped, missing = [], [], [], []
    for key, target_value in list(target.items()):
        if key in audio_copied:
            continue
        value = source.get(key)
        if value is None:
            # No counterpart in the checkpoint at all -> stays at random init.
            missing.append(key)
            continue
        if value.shape == target_value.shape:
            target[key] = value.to(dtype=target_value.dtype) if value.is_floating_point() else value
            loaded.append(key)
            continue
        if key in {"model.predictor.weights", "model.predictor.bias"}:
            candidate = _resize_subject_tensor(value, target_value)
            if candidate is not None:
                target[key] = candidate
                resized.append(key)
                continue
        skipped.append(key)
    module.load_state_dict(target)
    return {"loaded": len(loaded), "resized": resized, "dual_audio_copied": audio_copied, "dual_audio_skipped": audio_skipped, "skipped": skipped, "missing": missing}


def load_checkpoint_strict(module: nn.Module, path: Path) -> dict[str, Any]:
    """Load one of *our own* checkpoints, where every tensor must match.

    Used to restore the best-validation epoch after training and by
    ``--eval-only``. Any mismatch is a bug, not something to work around, so
    unlike ``load_checkpoint_partial`` (which adapts the foreign pretrained
    checkpoint to a new architecture) this refuses to load anything partial.
    """
    checkpoint = torch.load(path, map_location="cpu")
    source = checkpoint.get("state_dict", checkpoint)
    target = module.state_dict()
    for key, target_value in list(target.items()):
        value = source.get(key)
        if value is None:
            raise RuntimeError(f"Checkpoint {path} is missing required tensor {key!r}")
        if value.shape != target_value.shape:
            raise RuntimeError(f"Checkpoint {path} tensor {key!r} has shape {tuple(value.shape)}, expected {tuple(target_value.shape)}")
        target[key] = value.to(dtype=target_value.dtype) if value.is_floating_point() else value
    for key in source:
        if key not in target:
            raise RuntimeError(f"Checkpoint {path} contains unexpected tensor {key!r}")
    module.load_state_dict(target)
    return {"loaded": len(target)}


def _mask_loss(prediction: torch.Tensor, target: torch.Tensor, states: torch.Tensor, train_state: str, valid_ids: torch.Tensor | None = None) -> torch.Tensor:
    """MSE over the TRs this condition is allowed to learn from.

    ``train_state`` restricts the loss to one conversational state (the
    comprehension-/production-mask conditions); "all" keeps every TR. Masking
    the *loss* rather than the input is deliberate: the model still sees the
    full 100-TR window, so a masked run differs from the unmasked one only in
    what it is asked to predict.
    """
    mask = torch.ones_like(states, dtype=torch.bool) if train_state == "all" else states == {"none": 0, "production": 1, "comprehension": 2, "overlap": 3}[train_state]
    valid = ~((target == 0).all(dim=1))
    if valid_ids is not None:
        valid &= valid_ids.bool()
    mask &= valid
    if not mask.any():
        return torch.mean((prediction - target) ** 2)
    pred = prediction.transpose(1, 2)[mask]
    true = target.transpose(1, 2)[mask]
    return torch.mean((pred - true) ** 2)


def lightning_module(model: nn.Module, *, lr: float, total_steps: int, train_state: str) -> Any:
    import lightning.pytorch as pl

    class Module(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self.lr = lr
            self.total_steps = total_steps
            self.train_state = train_state

        def _hidden(self, batch: Any) -> torch.Tensor:
            hidden = self.model.aggregate_features(batch)
            if hasattr(self.model, "temporal_smoothing"):
                hidden = self.model.temporal_smoothing(hidden.transpose(1, 2)).transpose(1, 2)
            if not self.model.config.linear_baseline:
                hidden = self.model.transformer_forward(hidden, batch.data.get("subject_id"))
            return hidden

        def forward(self, batch: Any) -> torch.Tensor:
            hidden = self._hidden(batch)
            x = hidden.transpose(1, 2)
            if self.model.config.low_rank_head is not None:
                x = self.model.low_rank_head(x.transpose(1, 2)).transpose(1, 2)
            return self.model.pooler(self.model.predictor(x, batch.data.get("subject_id")))

        def _step(self, batch: Any, split: str) -> torch.Tensor:
            prediction = self(batch)
            # The state mask applies to training only: validation loss is always
            # measured on every TR, so the checkpoint selected as "best" is
            # comparable across conditions.
            loss = _mask_loss(
                prediction,
                batch.data["fmri"],
                batch.data["state_ids"],
                self.train_state if split == "train" else "all",
                valid_ids=batch.data.get("valid_ids"),
            )
            self.log(f"{split}/loss", loss, on_step=split == "train", on_epoch=True, prog_bar=True, batch_size=prediction.shape[0])
            return loss

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            return self._step(batch, "train")

        def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            return self._step(batch, "val")

        def configure_optimizers(self) -> Any:
            optimizer = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.lr)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, total_steps=max(1, self.total_steps), pct_start=0.1)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    return Module()


@torch.no_grad()
def predict_runs(module: Any, loader: DataLoader, runs: list[NeuralRun]) -> list[np.ndarray]:
    device = next(module.parameters()).device
    predictions = [np.zeros_like(run.y, dtype=np.float32) for run in runs]
    counts = [np.zeros((len(run.y), 1), dtype=np.float32) for run in runs]
    module.eval()
    for batch in loader:
        batch = batch.to(device)
        pred = module(batch)
        pred_np = pred.detach().cpu().numpy().transpose(0, 2, 1)
        for index, segment in enumerate(batch.segments):
            run_index, start = int(segment.timeline), int(segment.start)
            stop = min(start + pred_np.shape[1], len(runs[run_index].y))
            predictions[run_index][start:stop] += pred_np[index, : stop - start]
            counts[run_index][start:stop] += 1
    return [
        (prediction / np.maximum(count, 1))[: run.n_timepoints]
        for run, prediction, count in zip(runs, predictions, counts)
    ]


def run_condition(config: dict[str, Any], *, condition: str, fold: int, dataset: str, split_name: str | None, output_dir: Path, run_name: str | None = None, dry_run: bool = False, eval_only: bool = False) -> dict[str, Any]:
    spec = _condition(config, condition)
    modalities = list(spec["modalities"])
    model_modalities = [_model_name(name) for name in modalities]
    if len(model_modalities) != len(set(model_modalities)):
        raise ValueError(f"Duplicate model modalities after aliasing: {modalities}")
    # Nested controls build the full architecture (so every pretrained tensor
    # loads) but feed only some of its inputs: an absent modality reaches the
    # trunk as zeros, exactly as `_project_modality` handles a missing stream.
    absent = set(spec.get("absent_modalities") or [])
    if not absent.issubset(modalities):
        raise ValueError(f"absent_modalities {sorted(absent - set(modalities))} are not modalities of {condition}")
    state_injection = spec.get("state_injection")
    input_modalities = [name for name in modalities if name not in absent] + (["speaker_state"] if state_injection else [])
    split = _load_split(_split_file(config, dataset, split_name), fold)
    if dry_run:
        return {"condition": condition, "fold": fold, **_dry_run_summary(config, dataset, split, input_modalities, model_modalities)}
    import lightning.pytorch as pl

    pl.seed_everything(int(config["tribe"].get("seed", 33)), workers=True)
    partitions = {name: load_runs(config, dataset, keys, input_modalities) for name, keys in split.items()}
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))
    partitions = {name: _pad_runs(runs, duration) for name, runs in partitions.items()}
    subjects = {subject: index for index, subject in enumerate(sorted({run.key.subject for runs in partitions.values() for run in runs}))}
    datasets = {name: WindowDataset(runs, make_windows(runs, duration, stride), subjects, duration, int(config["tribe"].get("jitter_trs", 0)) if name == "train" else 0) for name, runs in partitions.items()}
    summary = {"condition": condition, "run_name": run_name or condition, "dataset": dataset, "fold": fold, "modalities": modalities, "model_modalities": model_modalities, "input_modalities": input_modalities, "runs": {k: len(v) for k, v in partitions.items()}, "windows": {k: len(v) for k, v in datasets.items()}, "subjects": len(subjects)}
    output = output_dir / (run_name or condition) / f"fold-{fold}"
    output.mkdir(parents=True, exist_ok=True)
    loaders = {name: DataLoader(ds, batch_size=int(config["tribe"].get("batch_size", 8)), shuffle=name == "train", num_workers=int(config["tribe"].get("num_workers", 4)), collate_fn=collate) for name, ds in datasets.items()}
    model = build_model(model_modalities, partitions["train"][0].y.shape[1], duration, len(subjects), audio_fusion=spec.get("audio_fusion"), projector_hidden_sizes=spec.get("projector_hidden_sizes"), state_injection=state_injection)
    steps = max(1, len(loaders["train"]) * int(config["tribe"].get("max_epochs", 15)))
    train_state = list(spec.get("masks") or ["all"])[0]
    module = lightning_module(model, lr=float(config["tribe"].get("lr", 1e-4)), total_steps=steps, train_state=train_state)

    if eval_only:
        # Rescore an already-trained checkpoint without spending GPU time
        # retraining a model we already have.
        existing_checkpoint = output / "best.ckpt"
        if not existing_checkpoint.exists():
            raise FileNotFoundError(f"--eval-only requires an existing checkpoint at {existing_checkpoint}")
        preload = {"eval_only": True, "checkpoint": str(existing_checkpoint), **load_checkpoint_strict(module, existing_checkpoint)}
        module.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        use_pretrained = bool(spec.get("pretrained", True))
        checkpoint = resolve_path(config, config["paths"]["pretrained_tribe_checkpoint"])
        if not use_pretrained:
            if spec.get("freeze_backbone"):
                raise ValueError(f"{condition}: freeze_backbone requires pretrained weights")
            preload = {"pretrained": False}
        elif checkpoint.exists():
            preload = load_checkpoint_partial(module, checkpoint)
            # `speaker_state` has no pretrained projector -- TRIBE was never
            # trained with that input -- so for that baseline the backbone is
            # pretrained and the input projector alone starts random.
            assert_pretrained_compatible(preload, checkpoint=checkpoint, context=f"{condition}/fold-{fold}", expect_random=("speaker_state",))
            if spec.get("freeze_backbone"):
                preload = {**preload, **freeze_pretrained_backbone(module, preload)}
        else:
            raise FileNotFoundError(f"{condition}/fold-{fold} needs the pretrained checkpoint at {checkpoint}")
        from lightning.pytorch.callbacks import ModelCheckpoint

        # Checkpointing is always on during training: the epoch with the best
        # validation loss is what gets evaluated, not the last one. Only the
        # conditions in `tribe.save_checkpoint_conditions` keep the file
        # afterwards (see below) -- the rest are deleted once scored.
        # With D2B_CKPT_DIR set (e.g. node-local scratch), the ~5 GB checkpoint of a run that nothing
        # keeps is written there and removed as soon as the best epoch is loaded, so many concurrent
        # runs do not fill a shared project disk. Results-neutral: the same best-val-loss epoch is scored.
        import os, shutil
        keep = (run_name or condition) in set(config["tribe"].get("save_checkpoint_conditions") or [])
        ckpt_dir = Path(os.environ["D2B_CKPT_DIR"]) / f"{output_dir.name}_{run_name or condition}_fold{fold}_{os.getpid()}" if os.environ.get("D2B_CKPT_DIR") and not keep else output
        callback = ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val/loss", mode="min", save_top_k=1, save_weights_only=True)
        trainer = pl.Trainer(accelerator=config["tribe"].get("accelerator", "auto"), devices=int(config["tribe"].get("devices", 1)), precision=config["tribe"].get("precision", "bf16-mixed"), max_epochs=int(config["tribe"].get("max_epochs", 15)), callbacks=[callback], logger=False, log_every_n_steps=5)
        trainer.fit(module, loaders["train"], loaders["validation"])
        if callback.best_model_path:
            load_checkpoint_strict(module, Path(callback.best_model_path))
        if ckpt_dir != output:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        module.to(trainer.strategy.root_device)

    # Held-out participants (leave-subjects-out splits) own a readout row that never
    # trained. Score them through the generic row that subject_dropout trains (the last
    # row), as zero-shot transfer does. No-op on the paper splits, where every test
    # participant also has training runs.
    heldout = sorted({run.key.subject for run in partitions["test"]} - {run.key.subject for run in partitions["train"]})
    if heldout:
        with torch.no_grad():
            predictor = module.model.predictor
            for subject in heldout:
                predictor.weights[subjects[subject]] = predictor.weights[-1]
                if getattr(predictor, "bias", None) is not None:
                    predictor.bias[subjects[subject]] = predictor.bias[-1]
        summary["heldout_generic_readout"] = heldout
    predictions = predict_runs(module, loaders["test"], partitions["test"])
    if config["tribe"].get("save_predictions"):
        # Per-TR predictions (float16, ~24 MB per NeuroEngage run) so new
        # evaluation masks -- e.g. scoring only TRs where the participant is
        # silent at scan time -- can be applied later without retraining.
        np.savez(output / "predictions.npz", **{run.key.id: prediction.astype(np.float16) for run, prediction in zip(partitions["test"], predictions)})
    network_ids = _load_network_ids(config)
    eval_states = list(config["evaluation"]["eval_states"])
    rows = []
    # Per-run vertex maps saved alongside the scalar metrics: aggregated by
    # dialog2brain.subject_vertex_maps into (n_subjects, n_vertices) group maps,
    # the input to the vertex-wise group t-test (vertex_stats). Same masking as
    # the scalars, so map and barplot agree. comp-prod contrast is model-free
    # (true) plus the model's predicted contrast, for the GT-contrast panel.
    subjects_out: list[str] = []
    runs_out: list[str] = []
    corr_maps: dict[str, list[np.ndarray]] = {state: [] for state in eval_states}
    true_contrasts: list[np.ndarray] = []
    pred_contrasts: list[np.ndarray] = []
    for run, prediction in zip(partitions["test"], predictions):
        y_true = run.y[: run.n_timepoints]
        run_states = run.states[: run.n_timepoints]
        valid = run.valid[: run.n_timepoints]
        rows.extend(evaluate_prediction(y_true, prediction, states=run_states, eval_states=eval_states, network_ids=network_ids, metadata={"family": "tribe_finetune", "condition": condition, "dataset": dataset, "subject": run.key.subject, "run": run.key.id, "fold": fold, "seed": config["tribe"].get("seed", 33), "modalities": ",".join(modalities), "train_state": train_state}, valid=valid))
        maps = state_vertex_maps(y_true, prediction, states=run_states, eval_states=eval_states, valid=valid)
        for state in eval_states:
            corr_maps[state].append(maps[state])
        true_contrasts.append(state_contrast_map(y_true, states=run_states, valid=valid))
        pred_contrasts.append(state_contrast_map(prediction, states=run_states, valid=valid))
        subjects_out.append(run.key.subject)
        runs_out.append(run.key.id)
    write_eval_rows(output / "metrics.csv", rows)
    np.savez_compressed(
        output / "vertex_maps.npz",
        subjects=np.array(subjects_out),
        runs=np.array(runs_out),
        eval_states=np.array(eval_states),
        true_comp_minus_prod=np.stack(true_contrasts).astype(np.float32),
        predicted_comp_minus_prod=np.stack(pred_contrasts).astype(np.float32),
        **{f"corr__{state}": np.stack(corr_maps[state]).astype(np.float32) for state in eval_states},
    )
    # Checkpoints are ~5 GB each (the subject-conditional readout is
    # n_subjects x 2048 x 20484), so only the runs something downstream actually
    # loads are kept -- the transfer experiments start from
    # `dual_audio_tribe_init`. The match is against the *run* name, so the extra
    # seeds and the confound arm, which nothing consumes, do not each keep a
    # copy. Deleting happens after scoring, so retained and discarded runs are
    # trained and evaluated identically.
    keep_checkpoint = (run_name or condition) in set(config["tribe"].get("save_checkpoint_conditions") or [])
    checkpoint_file = output / "best.ckpt"
    if not keep_checkpoint and not eval_only and checkpoint_file.exists():
        checkpoint_file.unlink()
    (output / "run_summary.json").write_text(
        json.dumps({**summary, "preload": preload, "rows": len(rows), "checkpoint_kept": keep_checkpoint}, indent=2, sort_keys=True) + "\n"
    )
    return {**summary, "output": str(output), "rows": len(rows), "preload": preload, "checkpoint_kept": keep_checkpoint}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one TRIBE finetuning ablation fold from extracted embeddings.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", default="dialog2brain")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tribe_finetune"))
    parser.add_argument("--run-name", default=None, help="Output folder name; the metrics rows keep --condition.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Rescore an existing checkpoint instead of training.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    result = run_condition(config, condition=args.condition, fold=args.fold, dataset=args.dataset, split_name=args.split_name, output_dir=resolve_path(config, args.output_dir), run_name=args.run_name, dry_run=args.dry_run, eval_only=args.eval_only)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
