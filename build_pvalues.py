"""Every p-value the paper reports, from one script.

Two tests, both defined in ``dialog2brain.compare_conditions`` and both taking
**one number per participant** as input (from ``aggregate.subject_means``):

* **Test A** -- paired sign-flip permutation, for model-vs-model comparisons.
  Both models are scored on the same participants and the same held-out folds,
  so the comparison is paired and sign-flipping the per-participant differences
  is exactly the exchangeability pairing licenses.
* **Test B** -- one-sample t against zero, for "is this above chance at all".

Multiplicity is controlled with Holm *within each family*, and the families are
drawn around the **questions the paper asks**, not around convenient groupings:

``main``          -- the architecture/initialization comparisons and the
                     cross-corpus transfer claims: the paper's main results.
``above_chance``  -- whether raw pretrained TRIBE transfers above chance at all,
                     which is what motivates adapting it in the first place.
``speaker_state`` -- the separate subsection asking how much of the signal is
                     explained by speaker-state timing alone.
``margin``        -- each model against its own turn-taking floor.
``denoised`` /    -- the same comparisons and margins against the motion-denoised,
``margin_denoised``  frame-censored target. A robustness check on the measured-target
                     results rather than additional tests of them, so they carry
                     their own Holm correction.

Comparisons pair *within* a corpus. A NeuroEngage row is never tested against a
Marseille row: different participants, so there is nothing to pair.

    python build_pvalues.py
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

from dialog2brain.compare_conditions import (
    _fisher_z,
    _holm,
    _read_subject_means,
    _write_rows,
    paired_permutation,
    ttest_vs_zero,
)

EVAL_STATES = ("all", "comprehension", "production")

# A key is (source table, condition, corpus). The source tag says which
# aggregate table the condition's rows live in.
SOURCES = {
    "tribe": "tribe_subject_means.csv",
    "linear": "linear_subject_means.csv",
    "transfer": "transfer_subject_means.csv",
    # Motion-denoised arm. The TRIBE and transfer denoised conditions are
    # aggregated into the same two files as the measured ones and are told apart
    # by corpus (dialog2brain_motion6, marseille_denoised); the linear denoised
    # runs are aggregated separately, hence the extra source.
    "linear_motion6": "linear_motion6_subject_means.csv",
}

# --- The 2x2: audio representation x initialization -------------------------
DUAL_TRIBE = ("tribe", "dual_audio_tribe_init", "dialog2brain")
DUAL_RANDOM = ("tribe", "dual_audio_random_init", "dialog2brain")
MERGED_TRIBE = ("tribe", "merged_audio_tribe_init", "dialog2brain")
MERGED_RANDOM = ("tribe", "merged_audio_random_init", "dialog2brain")

DISPLAY_NAME = {
    "dual_audio_tribe_init": "Dual audio, linear merge (TRIBE init)",
    "dual_audio_random_init": "Dual audio, linear merge (random init)",
    "merged_audio_tribe_init": "Single merged audio (TRIBE init)",
    "merged_audio_random_init": "Single merged audio (random init)",
    "dual_audio_comprehension_mask": "Dual audio, comprehension-mask training",
    "dual_audio_production_mask": "Dual audio, production-mask training",
    "speaker_state_only": "Speaker state only (TRIBE init)",
    "speaker_state": "Linear ridge, speaker state only",
    "tribe_zeroshot_dialog2brain": "Raw TRIBE, zero-shot",
    "tribe_zeroshot_marseille": "Raw TRIBE, zero-shot",
    "best_zeroshot_marseille": "Dialog2Brain weights, zero-shot",
    "best_average_subject_dialog2brain": "Dialog2Brain weights, generic participant head",
    "tribe_weights_train_marseille": "Marseille training from TRIBE init",
    "best_weights_finetune_marseille": "Marseille training from Dialog2Brain init",
    "marseille_only_zeroshot_dialog2brain": "Marseille-trained weights, zero-shot",
    "tribe_weights_train_marseille_denoised": "Marseille training from TRIBE init (denoised)",
    "best_weights_finetune_marseille_denoised": "Marseille training from Dialog2Brain init (denoised)",
}

# Linear conditions that belong to the main table. `speaker_state` is excluded
# on purpose: it is the separate subsection's baseline, not a sensory model.
MAIN_LINEAR = (
    "text_without_tags",
    "audio_operator",
    "audio_participant",
    "video",
    "audio_operator+audio_participant",
    "audio_operator+audio_participant+text_without_tags+video",
)

# --- Test A comparisons: (label, condition, baseline, eval states, family) ---
COMPARISONS: tuple[tuple[str, tuple[str, str, str], tuple[str, str, str], tuple[str, ...], str], ...] = (
    # Main effect of splitting the two speakers' audio, at each initialization.
    ("dual_vs_merged_tribe_init", DUAL_TRIBE, MERGED_TRIBE, EVAL_STATES, "main"),
    ("dual_vs_merged_random_init", DUAL_RANDOM, MERGED_RANDOM, EVAL_STATES, "main"),
    # Main effect of the pretrained initialization, at each audio representation.
    ("pretrained_init_effect_dual", DUAL_TRIBE, DUAL_RANDOM, EVAL_STATES, "main"),
    ("pretrained_init_effect_merged", MERGED_TRIBE, MERGED_RANDOM, EVAL_STATES, "main"),
    # Both changes together vs neither (the 2x2 diagonal).
    ("both_vs_neither", DUAL_TRIBE, MERGED_RANDOM, EVAL_STATES, "main"),
    # State-masked training, tested only in its matched evaluation state: the
    # question is whether specializing on one state beats the unified model
    # *at that state*, so the other states are not part of the claim.
    ("comprehension_mask", ("tribe", "dual_audio_comprehension_mask", "dialog2brain"), DUAL_TRIBE, ("comprehension",), "main"),
    ("production_mask", ("tribe", "dual_audio_production_mask", "dialog2brain"), DUAL_TRIBE, ("production",), "main"),
    # Cross-corpus transfer claims.
    ("marseille_zeroshot_vs_raw", ("transfer", "best_zeroshot_marseille", "marseille"), ("transfer", "tribe_zeroshot_marseille", "marseille"), ("all",), "main"),
    ("marseille_finetune_init", ("transfer", "best_weights_finetune_marseille", "marseille"), ("transfer", "tribe_weights_train_marseille", "marseille"), ("all",), "main"),
    ("reverse_zeroshot_vs_raw", ("transfer", "marseille_only_zeroshot_dialog2brain", "dialog2brain"), ("transfer", "tribe_zeroshot_dialog2brain", "dialog2brain"), ("all",), "main"),
    # Source-corpus retention after Marseille adaptation. NOTE: a non-significant
    # result here means "no detectable difference", NOT equivalence -- word it
    # that way in the text.
    ("marseille_backbone_retention", ("transfer", "best_weights_finetune_marseille", "dialog2brain"), DUAL_TRIBE, ("all",), "main"),
    # Personalization: same weights, own participant head vs a generic one.
    ("personalization", DUAL_TRIBE, ("transfer", "best_average_subject_dialog2brain", "dialog2brain"), ("all",), "main"),
    # --- Separate subsection: speaker-state timing --------------------------
    ("speaker_state_vs_dual_audio", ("tribe", "speaker_state_only", "dialog2brain"), DUAL_TRIBE, EVAL_STATES, "speaker_state"),
    ("linear_speaker_state_vs_dual_audio", ("linear", "speaker_state", "dialog2brain"), ("linear", "audio_operator+audio_participant", "dialog2brain"), EVAL_STATES, "speaker_state"),
    # --- Denoised replication -----------------------------------------------
    # The same questions asked against the motion-denoised, frame-censored
    # target. Its own family: these are a robustness check on the measured-target
    # results, not additional tests of them, so they carry their own Holm
    # correction rather than inflating the correction on the main family.
    ("marseille_finetune_init_denoised", ("transfer", "best_weights_finetune_marseille_denoised", "marseille_denoised"), ("transfer", "tribe_weights_train_marseille_denoised", "marseille_denoised"), ("all",), "denoised"),
    ("speaker_state_vs_dual_audio_denoised", ("tribe", "speaker_state_only", "dialog2brain_motion6"), ("tribe", "dual_audio_tribe_init", "dialog2brain_motion6"), EVAL_STATES, "denoised"),
    ("linear_speaker_state_vs_dual_audio_denoised", ("linear_motion6", "speaker_state", "dialog2brain_motion6"), ("linear_motion6", "audio_operator+audio_participant", "dialog2brain_motion6"), EVAL_STATES, "denoised"),
    # Dual vs merged audio on the denoised target: the paper reports this
    # comparison in the text and Table 1, so it is corrected with the rest of
    # the denoised family rather than left as an uncorrected follow-up.
    ("dual_vs_merged_tribe_init_denoised", ("tribe", "dual_audio_tribe_init", "dialog2brain_motion6"), ("tribe", "merged_audio_tribe_init", "dialog2brain_motion6"), EVAL_STATES, "denoised"),
)

# --- Test B: above-chance claims --------------------------------------------
ABOVE_CHANCE: tuple[tuple[str, tuple[str, str, str], tuple[str, ...]], ...] = (
    ("raw_tribe_zeroshot_neuroengage", ("transfer", "tribe_zeroshot_dialog2brain", "dialog2brain"), ("all",)),
    ("raw_tribe_zeroshot_marseille", ("transfer", "tribe_zeroshot_marseille", "marseille"), ("all",)),
)


# Margins over the turn-taking floor: (label, full, floor, family).
# Each margin is tested against zero, and the two NeuroEngage margins are then
# tested against each other. That last test is a difference of differences, and
# it is reported whatever it says: "significant" vs "not significant" is not
# itself evidence that two effects differ.
#
# The `margin_denoised` rows repeat every margin against the motion-denoised,
# frame-censored target. They are the reason the paper reports margins at all:
# the correlations they are built from move by about a third between targets,
# and the margins do not.
MARGINS = (
    ("linear_margin",          ("linear",   "audio_operator+audio_participant", "dialog2brain"), ("linear", "speaker_state",      "dialog2brain"), "margin"),
    ("tribe_margin",           ("tribe",    "dual_audio_tribe_init",            "dialog2brain"), ("tribe",  "speaker_state_only", "dialog2brain"), "margin"),
    ("marseille_raw_margin",   ("transfer", "tribe_weights_train_marseille",    "marseille"),    ("tribe",  "speaker_state_only", "marseille"),    "margin"),
    ("marseille_d2b_margin",   ("transfer", "best_weights_finetune_marseille",  "marseille"),    ("tribe",  "speaker_state_only", "marseille"),    "margin"),
    ("linear_margin_denoised",        ("linear_motion6", "audio_operator+audio_participant",       "dialog2brain_motion6"), ("linear_motion6", "speaker_state",      "dialog2brain_motion6"), "margin_denoised"),
    ("tribe_margin_denoised",         ("tribe",          "dual_audio_tribe_init",                  "dialog2brain_motion6"), ("tribe",          "speaker_state_only", "dialog2brain_motion6"), "margin_denoised"),
    ("marseille_raw_margin_denoised", ("transfer",       "tribe_weights_train_marseille_denoised", "marseille_denoised"),   ("tribe",          "speaker_state_only", "marseille_denoised"),   "margin_denoised"),
    ("marseille_d2b_margin_denoised", ("transfer",       "best_weights_finetune_marseille_denoised", "marseille_denoised"), ("tribe",          "speaker_state_only", "marseille_denoised"),   "margin_denoised"),
)


def _load(tables: Path) -> dict[tuple[str, str, str, str], dict[str, float]]:
    """(source, condition, corpus, eval_state) -> {participant: whole-brain r}."""
    out: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for source, filename in SOURCES.items():
        path = tables / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the aggregate step first")
        for row in _read_subject_means(path):
            if row["metric"] != "vertexwise_correlation" or row["network"] != "all":
                continue
            out.setdefault((source, row["condition"], row["dataset"], row["eval_state"]), {})[row["subject"]] = float(row["value"])
    return out


def _strongest_linear(values: dict[tuple[str, str, str, str], dict[str, float]]) -> str:
    """The best-scoring main-table linear baseline, by across-participant mean.

    Picked from the data rather than fixed in advance. This is deliberately the
    *baseline's* best case, so it can only make the fine-tuned model's advantage
    look smaller, never larger.
    """
    scored = []
    for name in MAIN_LINEAR:
        per_subject = values.get(("linear", name, "dialog2brain", "all"))
        if per_subject:
            scored.append((float(np.mean(list(per_subject.values()))), name))
    if not scored:
        raise KeyError("no linear baseline rows found at eval_state=all")
    return max(scored)[1]


def _paired_arrays(
    values: dict[tuple[str, str, str, str], dict[str, float]],
    condition_key: tuple[str, str, str],
    baseline_key: tuple[str, str, str],
    eval_state: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cond = values.get((*condition_key, eval_state))
    base = values.get((*baseline_key, eval_state))
    if cond is None:
        raise KeyError(f"missing condition {condition_key} at eval_state={eval_state}")
    if base is None:
        raise KeyError(f"missing baseline {baseline_key} at eval_state={eval_state}")
    if condition_key[2] != baseline_key[2]:
        raise ValueError(
            f"refusing to pair across corpora: {condition_key[2]} vs {baseline_key[2]} "
            "-- different participants, nothing to pair"
        )
    subjects = sorted(set(cond) & set(base))
    if len(subjects) < 5:
        raise ValueError(f"only {len(subjects)} paired participants for {condition_key} vs {baseline_key}")
    return np.array([cond[s] for s in subjects]), np.array([base[s] for s in subjects]), subjects


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the paper's p-value table.")
    parser.add_argument("--tables", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--output", type=Path, default=None, help="Defaults to <tables>/paper_pvalues.csv")
    args = parser.parse_args()

    values = _load(args.tables)
    rows: list[dict] = []

    comparisons = list(COMPARISONS)
    # The headline "fine-tuning beats the best linear baseline" claim, against
    # whichever linear condition actually scored highest.
    best_linear = _strongest_linear(values)
    comparisons.append(("vs_best_linear", DUAL_TRIBE, ("linear", best_linear, "dialog2brain"), ("all",), "main"))

    for index, (label, condition_key, baseline_key, states, family) in enumerate(comparisons):
        for state in states:
            r_cond, r_base, subjects = _paired_arrays(values, condition_key, baseline_key, state)
            # Distinct seed per comparison so Monte Carlo error is not shared
            # across rows of the table.
            result = paired_permutation(r_cond, r_base, seed=index * 101 + len(state))
            rows.append(
                {
                    "family": family,
                    "test": "paired_sign_flip_permutation",
                    "comparison": label,
                    "condition": condition_key[1],
                    "condition_label": DISPLAY_NAME.get(condition_key[1], condition_key[1]),
                    "baseline": baseline_key[1],
                    "baseline_label": DISPLAY_NAME.get(baseline_key[1], baseline_key[1]),
                    "dataset": condition_key[2],
                    "eval_state": state,
                    "n_subjects": len(subjects),
                    **{k: v for k, v in result.items() if k != "n_subjects"},
                }
            )

    for label, condition_key, states in ABOVE_CHANCE:
        for state in states:
            per_subject = values.get((*condition_key, state))
            if per_subject is None:
                raise KeyError(f"missing condition {condition_key} at eval_state={state}")
            r = np.array([per_subject[s] for s in sorted(per_subject)])
            result = ttest_vs_zero(r)
            rows.append(
                {
                    "family": "above_chance",
                    "test": "one_sample_t_vs_zero",
                    "comparison": label,
                    "condition": condition_key[1],
                    "condition_label": DISPLAY_NAME.get(condition_key[1], condition_key[1]),
                    "baseline": "zero",
                    "dataset": condition_key[2],
                    "eval_state": state,
                    "n_subjects": len(r),
                    **{k: v for k, v in result.items() if k != "n_subjects"},
                }
            )

    # --- Margins over the floor, and the difference between two of them -----
    margin_vectors: dict[str, tuple[np.ndarray, list[str]]] = {}
    for label, full_key, floor_key, family in MARGINS:
        full, floor = values.get((*full_key, "all")), values.get((*floor_key, "all"))
        if full is None or floor is None:
            continue
        subjects = sorted(set(full) & set(floor))
        r_full = np.array([full[s] for s in subjects])
        r_floor = np.array([floor[s] for s in subjects])
        margin_vectors[label] = (_fisher_z(r_full) - _fisher_z(r_floor), subjects)
        # crc32, not hash(): str hashing is salted per process, so hash() would
        # give this Monte Carlo test a different seed on every run.
        result = paired_permutation(r_full, r_floor, seed=zlib.crc32(label.encode()) % 9973)
        rows.append({
            "family": family, "test": "paired_sign_flip_permutation", "comparison": label,
            "condition": full_key[1], "baseline": floor_key[1], "dataset": full_key[2],
            "eval_state": "all", "n_subjects": len(subjects),
            **{k: v for k, v in result.items() if k != "n_subjects"},
        })
    if {"linear_margin", "tribe_margin"} <= margin_vectors.keys():
        (mt, subs), (ml, _) = margin_vectors["tribe_margin"], margin_vectors["linear_margin"]
        diff = mt - ml
        perm = stats.permutation_test(
            (diff,), lambda x, axis: np.mean(x, axis=axis), permutation_type="samples",
            n_resamples=499_999, alternative="two-sided", random_state=11,
        )
        rows.append({
            "family": "margin", "test": "difference_of_differences", "comparison": "tribe_margin_vs_linear_margin",
            "condition": "dual_audio_tribe_init", "baseline": "audio_operator+audio_participant",
            "dataset": "dialog2brain", "eval_state": "all", "n_subjects": len(subs),
            "mean_z_diff": float(diff.mean()), "p_value": float(perm.pvalue),
        })

    for family in ("main", "above_chance", "speaker_state", "margin", "denoised", "margin_denoised"):
        family_rows = [row for row in rows if row["family"] == family]
        if not family_rows:
            continue
        for row, p_adj in zip(family_rows, _holm([row["p_value"] for row in family_rows])):
            row["p_holm"] = p_adj
            row["significant_0.05"] = p_adj < 0.05
            row["stars"] = "***" if p_adj < 0.001 else "**" if p_adj < 0.01 else "*" if p_adj < 0.05 else ""
        print(f"\nfamily={family}  tests={len(family_rows)}  significant={sum(r['significant_0.05'] for r in family_rows)}")
        for row in sorted(family_rows, key=lambda r: r["p_holm"]):
            diff = row.get("mean_r_diff", row.get("mean_z_diff", row.get("mean_r_condition")))
            print(
                f"  {row['comparison']:34s} {row['eval_state']:14s} {row['dataset']:12s} "
                f"n={row['n_subjects']:2d} diff={diff:+.4f} p_holm={row['p_holm']:.4g} {row['stars']}"
            )

    output = args.output or args.tables / "paper_pvalues.csv"
    _write_rows(output, rows)
    print(f"\nstrongest linear baseline (data-driven): {best_linear}")
    print(f"wrote {output}  rows={len(rows)}")


if __name__ == "__main__":
    main()
