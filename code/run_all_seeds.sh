#!/bin/bash
# Run all 10 seeds and aggregate the per-task metrics.
set -e

cd "$(dirname "$0")/.."
mkdir -p results

for seed in $(seq 42 51); do
    echo "Running seed $seed..."
    python3 code/run_experiments_cameroon.py \
        --seed "$seed" \
        --output "results/outputs_cm_seed_$seed"
done

# Aggregate
mkdir -p results/outputs_cm_seed_all
python3 - << 'PYEOF'
import glob
import pandas as pd
import numpy as np
from scipy import stats

frames = []
for f in sorted(glob.glob("results/outputs_cm_seed_*/metrics_by_task.csv")):
    seed = int(f.split("seed_")[-1].split("/")[0])
    df = pd.read_csv(f)
    df["seed"] = seed
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)
combined.to_csv("results/outputs_cm_seed_all/metrics_all_seeds.csv", index=False)

rows = []
for (task, method), g in combined.groupby(["task", "method"]):
    row = {"task": task, "method": method, "n_seeds": g["seed"].nunique()}
    for m in ["precision", "recall", "f1", "false_positive_rate", "accuracy"]:
        v = g[m].dropna().to_numpy()
        mean, sd = v.mean(), v.std(ddof=1)
        crit = stats.t.ppf(0.975, df=len(v)-1)
        margin = crit * sd / np.sqrt(len(v))
        row[f"{m}_mean"] = round(mean, 4)
        row[f"{m}_sd"] = round(sd, 4)
        row[f"{m}_ci95_low"] = round(max(0, mean - margin), 4)
        row[f"{m}_ci95_high"] = round(min(1, mean + margin), 4)
    rows.append(row)

pd.DataFrame(rows).to_csv(
    "results/outputs_cm_seed_all/metrics_summary_10_seeds.csv", index=False
)
print("Aggregation complete.")
PYEOF
