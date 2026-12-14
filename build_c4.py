"""Denoised targets: mirror every denoised-target row that produced a paper number onto the
float32 C4 targets (motion6 = published recipe without 8-bit quantization; m24cc5 = 24 motion +
5 aCompCor). Dataset names *_motion6 / marseille_denoised -> *_c4_<rec>; run names, ridge output
dirs and transfer conditions renamed the same way so nothing collides with existing results."""
import csv
SRC = [  # (manifest, config) in priority order
    ("tribe_finetune", "configs/paper.yaml"), ("transfer", "configs/paper.yaml"),
    ("tribe_nested_marseille", "configs/nested_marseille.yaml"), ("nested_fused", "configs/nested_fused.yaml"),
    ("nested_conf", "configs/nested_conf.yaml"), ("frozen", "configs/frozen.yaml"),
    ("merged_motion6", "configs/paper.yaml"), ("linear_ridge", "configs/paper.yaml"),
    ("fir41", "configs/fir41.yaml"), ("fir101", "configs/fir101.yaml")]
def den(ds): return ds.endswith("_motion6") or ds == "marseille_denoised"
def ren(s, rec):
    s = s.replace("marseille_denoised", f"marseille_c4_{rec}")
    return s.replace("_motion6", f"_c4_{rec}") if "_c4_" not in s else s
queue = {"motion6": [], "m24cc5": []}
for name, cfg in SRC:
    rows = [r for r in csv.DictReader(open(f"outputs/{name}_manifest.csv")) if den(r["train_dataset"])]
    out = []
    for rec in ("motion6", "m24cc5"):
        for r in rows:
            n = dict(r)
            for k in ("train_dataset", "eval_dataset", "run_name", "output_dir"): n[k] = ren(r[k], rec)
            if r["family"] == "transfer": n["condition"] = ren(r["condition"], rec)
            queue[rec].append((f"outputs/c4_{name}_manifest.csv", len(out), cfg)); out.append(n)
    with open(f"outputs/c4_{name}_manifest.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
    print(f"c4_{name}: {len(out)} rows ({len(rows)} per recipe)")
lines = [x for pair in zip(queue["motion6"], queue["m24cc5"]) for x in pair]
open("outputs/_queues/q8_c4.txt", "w").write("".join(f"{m} {i} {c}\n" for m, i, c in lines))
print("q8_c4:", len(lines), "lines")
