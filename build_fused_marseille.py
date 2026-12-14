"""Marseille nested ladder in the NeuroEngage fused design (state merged into the text slot,
text kept): fuse_state_only / fuse_state_text / fuse_state_all, measured + both C4 targets,
seeds 33-35, 10 folds. Clock-only reuses slot_clock_only (every input withheld)."""
import csv
OUT = "outputs/tribe_nested_fused_marseille"
rows = []
for seed in (33, 34, 35):
    for ds in ("marseille", "marseille_c4_motion6", "marseille_c4_m24cc5"):
        for c in ("fuse_state_only", "fuse_state_text", "fuse_state_all"):
            for fold in range(10):
                rows.append(dict(family="tribe_finetune", condition=c, fold=fold, seed=seed, train_dataset=ds, eval_dataset=ds,
                                 run_name=f"{c}_{ds}_seed{seed}", output_dir=OUT, set=f"tribe.seed={seed}"))
with open("outputs/nested_fused_marseille_manifest.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows")
