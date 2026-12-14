"""Cross-corpus transfer: where a model's weights come from vs. where it is scored.

Each condition in ``transfer.conditions`` is a (source weights, training corpus,
evaluation corpus) triple. ``train_dataset: none`` means pure zero-shot -- the
weights are loaded and evaluated with no gradient step at all.

The delicate part is the **subject head**. ``SubjectLayersModel`` holds one row
per participant plus one extra row trained as a generic "unseen participant"
embedding (via ``subject_dropout``). Rows are positional, so reusing a source
checkpoint's rows for a different corpus would hand Marseille participant *k*
the personalization of NeuroEngage participant *k* -- a meaningless identity.
Whenever the evaluated participants are not the ones a row was fit on, every row
is therefore replaced by the source's generic row (``apply_dropout_subject_head``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data import discover_runs, resolve_path
from .linear_ridge import _load_split
from .metrics import evaluate_prediction, write_eval_rows
from .tribe_finetune import (
    WindowDataset,
    _condition,
    _load_network_ids,
    _model_name,
    _pad_runs,
    _split_file,
    build_model,
    collate,
    lightning_module,
    load_checkpoint_partial,
    assert_pretrained_compatible,
    load_checkpoint_strict,
    load_runs,
    make_windows,
    predict_runs,
)


def _transfer_condition(config: dict[str, Any], name: str) -> dict[str, Any]:
    for item in config["transfer"]["conditions"]:
        if item["name"] == name:
            return dict(item)
    raise KeyError(f"Unknown transfer condition {name!r}")


def _architecture_for_source(config: dict[str, Any], source_weights: str) -> dict[str, Any]:
    if source_weights == "tribe_pretrained":
        # The public TRIBE checkpoint was pretrained on a 3-modality layout
        # (text, merged audio, video; hidden/3 per projector), which is exactly
        # `merged_audio_tribe_init`. Evaluating it inside a 4-modality
        # architecture instead would mismatch every projector shape and silently
        # leave them at random init -- which reads as "TRIBE transfers at chance"
        # when the real cause is that TRIBE was never loaded.
        return _condition(config, "merged_audio_tribe_init")
    if source_weights == "dialog2brain_best":
        return dict(config["tribe"]["best_architecture"])
    if source_weights == "marseille_tribe_finetuned":
        # tribe_weights_train_marseille itself starts from tribe_pretrained, so its
        # trained checkpoint shares the same merged-audio architecture.
        return _condition(config, "merged_audio_tribe_init")
    raise ValueError(f"Unknown source_weights {source_weights!r}")


def _checkpoint_for_source(config: dict[str, Any], source_weights: str, fold: int) -> Path:
    if source_weights == "tribe_pretrained":
        return resolve_path(config, config["paths"]["pretrained_tribe_checkpoint"])
    if source_weights == "dialog2brain_best":
        arch_name = config["tribe"]["best_architecture"]["name"]
        base = resolve_path(config, config["paths"]["dialog2brain_best_checkpoint_dir"])
        return base / arch_name / f"fold-{fold}" / "best.ckpt"
    if source_weights == "marseille_tribe_finetuned":
        base = resolve_path(config, config["paths"]["marseille_tribe_finetuned_checkpoint_dir"])
        return base / f"fold-{fold}" / "best.ckpt"
    raise ValueError(f"Unknown source_weights {source_weights!r}")


def _native_dataset_for_source(source_weights: str) -> str | None:
    if source_weights == "dialog2brain_best":
        return "dialog2brain"
    if source_weights == "marseille_tribe_finetuned":
        return "marseille"
    return None


def _dropout_subject_tensor(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
    # SubjectLayersModel (subject_dropout=0.1, set for every checkpoint we produce) allocates
    # one extra row beyond n_subjects and trains it as a shared "unseen subject" embedding by
    # randomly swapping real subject indices for it during training. That trained row (the
    # last one) is what SubjectLayersModel.forward uses when average_subjects=True — it is a
    # purpose-fit generic embedding, not just the arithmetic mean of the real per-subject rows.
    if source.ndim < 1 or target.ndim < 1 or source.shape[1:] != target.shape[1:]:
        return None
    fill = source[-1:].to(dtype=target.dtype)
    return fill.expand(target.shape[0], *target.shape[1:]).clone()


def apply_dropout_subject_head(module: torch.nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source = checkpoint.get("state_dict", checkpoint)
    target = module.state_dict()
    for key in ("model.predictor.weights", "model.predictor.bias"):
        if key not in target or key not in source:
            continue
        substituted = _dropout_subject_tensor(source[key], target[key])
        if substituted is not None:
            target[key] = substituted
    module.load_state_dict(target)


def _dialog2brain_subject_order(config: dict[str, Any]) -> list[str]:
    # Matches exactly how tribe_finetune.run_condition builds its own `subjects` dict for
    # dialog2brain (sorted union of train+val+test) — every dialog2brain_tribe_10fold fold's
    # train/val/test union covers all 26 subjects, so this ordering is identical to whatever
    # ordering dialog2brain_best's own checkpoints were built with, for every fold.
    return sorted({key.subject for key in discover_runs(config, "dialog2brain")})


def load_hybrid_checkpoint(module: torch.nn.Module, *, backbone_checkpoint: Path, predictor_checkpoint: Path) -> dict[str, Any]:
    # Recombines a Marseille-adapted backbone (encoder/projectors/low_rank_head/pooler — none
    # of which are subject-indexed) with dialog2brain_best's own untouched predictor, assembled
    # only at eval time. This gives the same real-preserved-personalization-plus-drifted-
    # backbone check as literally concatenating both subject populations into one trainable
    # predictor would, without ever training that combined tensor: SubjectLayersModel's
    # predictor weight is n_subjects x 2048 x 20484, so doubling n_subjects roughly quadruples
    # Adam's persistent memory for that one parameter (weight + grad + exp_avg + exp_avg_sq)
    # and reliably blew the ~39GB GPU budget when tried directly.
    backbone_source = torch.load(backbone_checkpoint, map_location="cpu")
    backbone_source = backbone_source.get("state_dict", backbone_source)
    predictor_source = torch.load(predictor_checkpoint, map_location="cpu")
    predictor_source = predictor_source.get("state_dict", predictor_source)
    target = module.state_dict()
    loaded, skipped = [], []
    for key, target_value in target.items():
        source = predictor_source if key.startswith("model.predictor.") else backbone_source
        value = source.get(key)
        if value is None or value.shape != target_value.shape:
            skipped.append(key)
            continue
        target[key] = value.to(dtype=target_value.dtype) if value.is_floating_point() else value
        loaded.append(key)
    module.load_state_dict(target)
    return {"loaded": len(loaded), "skipped": skipped}


def _dataset_modalities(architecture: dict[str, Any]) -> tuple[list[str], list[str]]:
    modalities = list(architecture["modalities"])
    model_modalities = [_model_name(name) for name in modalities]
    if len(model_modalities) != len(set(model_modalities)):
        raise ValueError(f"Duplicate model modalities after aliasing: {modalities}")
    return modalities, model_modalities


def _load_test_partition(config: dict[str, Any], dataset: str, fold: int, modalities: list[str]) -> tuple[list[Any], int, int]:
    split = _load_split(_split_file(config, dataset, None), fold)
    duration = int(config["tribe"].get("window_trs", 100))
    stride = int(config["tribe"].get("stride_trs", duration))
    runs = load_runs(config, dataset, split["test"], modalities)
    runs = _pad_runs(runs, duration)
    return runs, duration, stride


def _eval_zero_shot(
    config: dict[str, Any],
    *,
    architecture: dict[str, Any],
    checkpoint_path: Path,
    eval_dataset: str,
    fold: int,
    condition: str,
    train_state: str,
    force_average: bool,
    subject_map: dict[str, int] | None = None,
    n_subjects_override: int | None = None,
    predictor_checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    modalities, model_modalities = _dataset_modalities(architecture)
    runs, duration, stride = _load_test_partition(config, eval_dataset, fold, modalities)
    if subject_map is not None:
        # Used when the eval model must be indexed with a specific, checkpoint-consistent
        # subject ordering (e.g. dialog2brain_best's own 26-subject ordering, reused for the
        # hybrid predictor-swap eval below), not a subset re-enumerated from just this fold's
        # test runs.
        subjects = subject_map
        n_subjects = n_subjects_override if n_subjects_override is not None else len(subject_map)
    else:
        subjects = {subject: index for index, subject in enumerate(sorted({run.key.subject for run in runs}))}
        n_subjects = len(subjects)
    dataset_obj = WindowDataset(runs, make_windows(runs, duration, stride), subjects, duration)
    loader = DataLoader(dataset_obj, batch_size=int(config["tribe"].get("batch_size", 8)), shuffle=False, num_workers=int(config["tribe"].get("num_workers", 4)), collate_fn=collate)
    model = build_model(model_modalities, runs[0].y.shape[1], duration, n_subjects, audio_fusion=architecture.get("audio_fusion"))
    module = lightning_module(model, lr=0.0, total_steps=1, train_state=train_state)
    if predictor_checkpoint_path is not None:
        load_hybrid_checkpoint(module, backbone_checkpoint=checkpoint_path, predictor_checkpoint=predictor_checkpoint_path)
    else:
        preload = load_checkpoint_partial(module, checkpoint_path)
        assert_pretrained_compatible(preload, checkpoint=checkpoint_path, context=f"{condition}/fold-{fold}/{eval_dataset}")
        if force_average:
            apply_dropout_subject_head(module, checkpoint_path)
    return _run_eval(config, module, loader, runs, condition=condition, eval_dataset=eval_dataset, fold=fold, modalities=modalities, train_state=train_state)


def _eval_device(config: dict[str, Any]) -> torch.device:
    accelerator = config["tribe"].get("accelerator", "auto")
    if accelerator == "cpu":
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _run_eval(
    config: dict[str, Any],
    module: Any,
    loader: DataLoader,
    runs: list[Any],
    *,
    condition: str,
    eval_dataset: str,
    fold: int,
    modalities: list[str],
    train_state: str,
) -> list[dict[str, Any]]:
    module.to(_eval_device(config))
    predictions = predict_runs(module, loader, runs)
    network_ids = _load_network_ids(config)
    rows = []
    for run, prediction in zip(runs, predictions):
        rows.extend(
            evaluate_prediction(
                run.y[: run.n_timepoints],
                prediction,
                states=run.states[: run.n_timepoints],
                eval_states=config["evaluation"]["eval_states"],
                network_ids=network_ids,
                metadata={
                    "family": "transfer",
                    "condition": condition,
                    "dataset": eval_dataset,
                    "subject": run.key.subject,
                    "run": run.key.id,
                    "fold": fold,
                    "seed": config["tribe"].get("seed", 33),
                    "modalities": ",".join(modalities),
                    "train_state": train_state,
                },
            )
        )
    return rows


def run_transfer_condition(config: dict[str, Any], *, condition: str, fold: int, output_dir: Path, dry_run: bool = False, eval_only: bool = False) -> dict[str, Any]:
    spec = _transfer_condition(config, condition)
    source_weights = spec["source_weights"]
    train_dataset = spec.get("train_dataset", "none")
    eval_datasets = spec["eval_dataset"]
    eval_datasets = [eval_datasets] if isinstance(eval_datasets, str) else list(eval_datasets)
    architecture = _architecture_for_source(config, source_weights)
    train_state = list(architecture.get("masks") or ["all"])[0]
    output = output_dir / condition / f"fold-{fold}"

    if dry_run:
        return {
            "condition": condition,
            "fold": fold,
            "source_weights": source_weights,
            "train_dataset": train_dataset,
            "eval_datasets": eval_datasets,
            "architecture": architecture["name"],
            "checkpoint": str(_checkpoint_for_source(config, source_weights, fold)),
        }

    import lightning.pytorch as pl

    pl.seed_everything(int(config["tribe"].get("seed", 33)), workers=True)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    preload_summary: dict[str, Any] = {}

    if train_dataset == "none":
        checkpoint_path = _checkpoint_for_source(config, source_weights, fold)
        native_dataset = _native_dataset_for_source(source_weights)
        for eval_dataset in eval_datasets:
            if source_weights == "tribe_pretrained":
                # best.ckpt has a single subject row (no per-subject personalization baked in
                # at pretraining time) — plain index-based resize already broadcasts it to
                # every eval subject, so there is no dropout row to force.
                force_average = False
            else:
                same_population = native_dataset == eval_dataset
                force_average = not same_population or bool(spec.get("subject_head") == "average")
            rows.extend(
                _eval_zero_shot(
                    config,
                    architecture=architecture,
                    checkpoint_path=checkpoint_path,
                    eval_dataset=eval_dataset,
                    fold=fold,
                    condition=condition,
                    train_state=train_state,
                    force_average=force_average,
                )
            )
        preload_summary = {"checkpoint": str(checkpoint_path)}
    else:
        modalities, model_modalities = _dataset_modalities(architecture)
        split = _load_split(_split_file(config, train_dataset, None), fold)
        duration = int(config["tribe"].get("window_trs", 100))
        stride = int(config["tribe"].get("stride_trs", duration))
        partitions = {name: load_runs(config, train_dataset, keys, modalities) for name, keys in split.items()}
        partitions = {name: _pad_runs(runs, duration) for name, runs in partitions.items()}

        subjects = {subject: index for index, subject in enumerate(sorted({run.key.subject for runs in partitions.values() for run in runs}))}
        n_subjects_for_build = len(subjects)

        datasets = {name: WindowDataset(runs, make_windows(runs, duration, stride), subjects, duration, int(config["tribe"].get("jitter_trs", 0)) if name == "train" else 0) for name, runs in partitions.items()}
        loaders = {name: DataLoader(ds, batch_size=int(config["tribe"].get("batch_size", 8)), shuffle=name == "train", num_workers=int(config["tribe"].get("num_workers", 4)), collate_fn=collate) for name, ds in datasets.items()}
        model = build_model(model_modalities, partitions["train"][0].y.shape[1], duration, n_subjects_for_build, audio_fusion=architecture.get("audio_fusion"))
        steps = max(1, len(loaders["train"]) * int(config["tribe"].get("max_epochs", 15)))
        module = lightning_module(model, lr=float(config["tribe"].get("lr", 1e-4)), total_steps=steps, train_state=train_state)
        source_checkpoint = _checkpoint_for_source(config, source_weights, fold)
        native_dataset = _native_dataset_for_source(source_weights)
        cross_population = source_weights == "dialog2brain_best" and train_dataset != native_dataset

        if eval_only:
            # Rescore an already fine-tuned checkpoint without spending GPU time
            # retraining a model we already have.
            trained_checkpoint = output / "best.ckpt"
            if not trained_checkpoint.exists():
                raise FileNotFoundError(f"--eval-only requires an existing checkpoint at {trained_checkpoint}")
            preload_summary = {"eval_only": True, "checkpoint": str(trained_checkpoint), **load_checkpoint_strict(module, trained_checkpoint)}
            module.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        else:
            preload_summary = load_checkpoint_partial(module, source_checkpoint)
            assert_pretrained_compatible(preload_summary, checkpoint=source_checkpoint, context=f"{condition}/fold-{fold}")
            if cross_population:
                # None of these Marseille subject rows correspond to any real dialog2brain
                # individual, so seed every one of them from dialog2brain_best's own trained
                # "unseen subject" row rather than an arbitrary or averaged mix of real subjects.
                apply_dropout_subject_head(module, source_checkpoint)
                preload_summary = {**preload_summary, "subject_head": "seeded_from_dialog2brain_dropout"}

            from lightning.pytorch.callbacks import ModelCheckpoint

            # Transfer checkpoints are always kept: `tribe_weights_train_marseille`
            # is itself the source of `marseille_only_zeroshot_dialog2brain`.
            callback = ModelCheckpoint(dirpath=output, filename="best", monitor="val/loss", mode="min", save_top_k=1, save_weights_only=True)
            trainer = pl.Trainer(accelerator=config["tribe"].get("accelerator", "auto"), devices=int(config["tribe"].get("devices", 1)), precision=config["tribe"].get("precision", "bf16-mixed"), max_epochs=int(config["tribe"].get("max_epochs", 15)), callbacks=[callback], logger=False, log_every_n_steps=5)
            trainer.fit(module, loaders["train"], loaders["validation"])
            if callback.best_model_path:
                load_checkpoint_strict(module, Path(callback.best_model_path))
            module.to(trainer.strategy.root_device)
            trained_checkpoint = Path(callback.best_model_path) if callback.best_model_path else source_checkpoint

        for eval_dataset in eval_datasets:
            if eval_dataset == train_dataset:
                rows.extend(_run_eval(config, module, loaders["test"], partitions["test"], condition=condition, eval_dataset=eval_dataset, fold=fold, modalities=modalities, train_state=train_state))
            elif cross_population and eval_dataset == native_dataset:
                # dialog2brain's own predictor rows were never touched by Marseille's gradient
                # updates (they were never part of the training tensor at all — see
                # load_hybrid_checkpoint), so recombine the Marseille-adapted backbone with
                # dialog2brain_best's original, untouched predictor rather than forcing the
                # generic dropout row here.
                base_map = {subject: index for index, subject in enumerate(_dialog2brain_subject_order(config))}
                rows.extend(
                    _eval_zero_shot(
                        config,
                        architecture=architecture,
                        checkpoint_path=trained_checkpoint,
                        eval_dataset=eval_dataset,
                        fold=fold,
                        condition=condition,
                        train_state=train_state,
                        force_average=False,
                        subject_map=base_map,
                        predictor_checkpoint_path=source_checkpoint,
                    )
                )
            else:
                rows.extend(
                    _eval_zero_shot(
                        config,
                        architecture=architecture,
                        checkpoint_path=trained_checkpoint,
                        eval_dataset=eval_dataset,
                        fold=fold,
                        condition=condition,
                        train_state=train_state,
                        force_average=True,
                    )
                )

    write_eval_rows(output / "metrics.csv", rows)
    summary = {"condition": condition, "fold": fold, "source_weights": source_weights, "train_dataset": train_dataset, "eval_datasets": eval_datasets, "preload": preload_summary, "rows": len(rows)}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    # Arrhenius storage: drop trained weights nothing downstream loads.
    keep = set(config["transfer"].get("save_checkpoint_conditions") or [])
    trained = output / "best.ckpt"
    if condition not in keep and not eval_only and trained.exists():
        trained.unlink()
    return {**summary, "output": str(output)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one zero-shot/transfer condition fold.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--condition", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/transfer"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Rescore an existing checkpoint instead of training.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    result = run_transfer_condition(config, condition=args.condition, fold=args.fold, output_dir=resolve_path(config, args.output_dir), dry_run=args.dry_run, eval_only=args.eval_only)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
