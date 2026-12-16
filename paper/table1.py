"""Table 1 of the paper, from the aggregated tables and the build_pvalues output.

Cells: mean r +/- SEM across participants (aggregate.summarize_subjects). Stars: Holm-adjusted
p of the comparison named in STAR below (one comparison per cell, the old table's convention,
now written down so the caption can name each comparator). Two denoised columns:
C4 motion6 (6 motion + cosine high-pass, float32: the method as described) and C4 m24cc5
(24 motion + 5 aCompCor + cosine high-pass).

    python paper/table1.py --tables outputs/tables
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tables", type=Path, default=Path("outputs/tables"))
args = ap.parse_args()
T = args.tables
RECIPES = ("c4_motion6", "c4_m24cc5")


def load_summary(prefix):
    out = {}
    path = T / f"{prefix}_subject_summary.csv"
    if not path.exists():
        return out
    for r in csv.DictReader(path.open()):
        if r["metric"] == "vertexwise_correlation" and r["network"] == "all":
            out[(r["condition"], r["dataset"], r["eval_state"])] = (float(r["mean"]), float(r["sem"]), int(r["n_subjects"]))
    return out


S = {"tribe": load_summary("tribe"), "linear": load_summary("linear"), "transfer": load_summary("transfer")}
for rec in RECIPES:
    S[f"linear_{rec}"] = load_summary(f"linear_{rec}")

P = {}
for rec in RECIPES:
    for r in csv.DictReader((T / f"paper_pvalues_{rec}.csv").open()):
        # measured families are identical across recipe files; denoised ones are keyed by dataset
        P[(r["comparison"], r["eval_state"], r["dataset"])] = (r["stars"], float(r["p_holm"]))


def cell(src, cond, ds, state, star=None):
    v = S[src].get((cond, ds, state))
    if v is None:
        return "---"
    s = f"${v[0]:.3f} \\pm {v[1]:.3f}$"
    if star:
        st = P.get((star, state, ds))
        if st is None:
            raise KeyError(f"no p-value for {star} {state} {ds}")
        s += st[0]
    return s


def den(src, cond, ds, rec, star=None, cond_rec=False):
    """Denoised cell: dataset renamed to the recipe; transfer conditions carry the recipe too."""
    dsr = {"dialog2brain": f"dialog2brain_{rec}", "marseille": f"marseille_{rec}"}[ds]
    c = f"{cond}_{rec}" if cond_rec else cond
    s = src if src != "linear" else f"linear_{rec}"
    return cell(s, c, dsr, "all", star)


NE, MA = r"$\bullet$", r"$\triangle$"
# (label, corpus mark, source, condition, dataset, measured star comparison, denoised star comparison, condition carries recipe)
ROWS = [
    ("sec", r"\textit{Speaker-state baseline}: state indicator only, no stimulus information"),
    ("Linear ridge, NeuroEngage", NE, "linear", "speaker_state", "dialog2brain", None, None, False),
    ("TRIBE, NeuroEngage", NE, "tribe", "speaker_state_only", "dialog2brain", None, None, False),
    ("TRIBE, Marseille", MA, "tribe", "speaker_state_only", "marseille", None, None, False),
    ("sec", r"\textit{Linear ridge encoders}"),
    ("Confederate + participant audio (best)", NE, "linear", "audio_operator+audio_participant", "dialog2brain", None, None, False),
    ("All four modalities", NE, "linear", "audio_operator+audio_participant+text_without_tags+video", "dialog2brain", None, None, False),
    ("sec", r"\textit{Adaptation}: audio layout $\times$ initialization"),
    (r"Dual audio, fused / TRIBE init (ours)\textsuperscript{\dag}", NE, "tribe", "dual_audio_tribe_init", "dialog2brain", "dual_vs_merged_tribe_init", "dual_vs_merged_tribe_init_denoised", False),
    (r"Dual audio, fused / random init\textsuperscript{\dag}", NE, "tribe", "dual_audio_random_init", "dialog2brain", "dual_vs_merged_random_init", None, False),
    (r"Single merged audio / TRIBE init\textsuperscript{\dag}", NE, "tribe", "merged_audio_tribe_init", "dialog2brain", "pretrained_init_effect_merged", None, False),
    (r"Single merged audio / random init\textsuperscript{\dag}", NE, "tribe", "merged_audio_random_init", "dialog2brain", None, None, False),
    ("sec", r"\textit{State-specific training} (our architecture)"),
    (r"Comprehension-mask training\textsuperscript{\ddag}", NE, "tribe", "dual_audio_comprehension_mask", "dialog2brain", "comprehension_mask", None, False),
    (r"Production-mask training\textsuperscript{\ddag}", NE, "tribe", "dual_audio_production_mask", "dialog2brain", "production_mask", None, False),
    ("sec", r"\textit{Zero-shot and cross-corpus transfer}"),
    (r"Raw TRIBE v2, no adaptation\textsuperscript{\S}", NE, "transfer", "tribe_zeroshot_dialog2brain", "dialog2brain", "raw_tribe_zeroshot_neuroengage", None, False),
    (r"Raw TRIBE v2, no adaptation\textsuperscript{\S}", MA, "transfer", "tribe_zeroshot_marseille", "marseille", "raw_tribe_zeroshot_marseille", None, False),
    ("Our-model, no further training", MA, "transfer", "best_zeroshot_marseille", "marseille", "marseille_zeroshot_vs_raw", None, False),
    ("Our-model, generic participant readout", NE, "transfer", "best_average_subject_dialog2brain", "dialog2brain", "personalization", None, False),
    ("Marseille-trained, no further training", NE, "transfer", "marseille_only_zeroshot_dialog2brain", "dialog2brain", "reverse_zeroshot_vs_raw", None, False),
    ("TRIBE v2 init, Marseille training", MA, "transfer", "tribe_weights_train_marseille", "marseille", None, None, True),
    ("Our-model init, Marseille training", MA, "transfer", "best_weights_finetune_marseille", "marseille", "marseille_finetune_init", "marseille_finetune_init_denoised", True),
    ("Our-model init, Marseille training", NE, "transfer", "best_weights_finetune_marseille", "dialog2brain", "marseille_backbone_retention", None, False),
]
# Star comparisons that only exist for the measured target: the measured "all" star of a row
# is only meaningful in the "all" column, so the state columns use the same comparison when the
# comparison was run at that state, and nothing otherwise.
lines = []
for row in ROWS:
    if row[0] == "sec":
        lines.append(r"\midrule" if lines else "")
        lines.append(rf"\multicolumn{{7}}{{l}}{{{row[1]}}} \\")
        continue
    label, mark, src, cond, ds, star, dstar, cond_rec = row
    cells = []
    for state in ("all", "comprehension", "production"):
        st = star if star and (star, state, ds) in P else None
        cells.append(cell(src, cond, ds, state, st))
    for rec in RECIPES:
        if src == "transfer" and not cond_rec:
            cells.append("---")
            continue
        cells.append(den(src, cond, ds, rec, dstar, cond_rec))
    lines.append(f"{label} & {mark} & " + " & ".join(cells) + r" \\")
body = "\n".join(l for l in lines if l)
(T / "table1_body.tex").write_text(body + "\n")
print(body)
