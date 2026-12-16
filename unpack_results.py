"""Rebuild the per-run output layout from the compact tables in results/.

The released results/*__metrics.csv.gz and results/*__scan_scores.csv.gz hold every per-run score
the paper uses (whole-cortex and Yeo-17 network correlations; silent-scan scores), with a `path`
column naming the run directory under outputs/. This script writes them back as
outputs/<path>/metrics.csv and outputs/<path>/scan_scores.csv, after which every script in
paper/ and the aggregation in reproduce.sh --analyse run unchanged, without re-running any job.

Run from the repository root:  python unpack_results.py
"""
from pathlib import Path

import pandas as pd

for f in sorted(Path("results").glob("*__*.csv.gz")):
    name = f.name.split("__", 1)[1].removesuffix(".csv.gz") + ".csv"
    table = pd.read_csv(f)
    for path, rows in table.groupby("path"):
        out = Path("outputs") / path / name
        out.parent.mkdir(parents=True, exist_ok=True)
        rows.drop(columns="path").to_csv(out, index=False, na_rep="nan")
    print(f"{f.name}: {table.path.nunique()} runs")
