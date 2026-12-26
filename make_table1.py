import pandas as pd
import numpy as np
from scipy import stats

CSV = "metrics_all_seeds.csv"
df = pd.read_csv(CSV)

TASK_ORDER = ["Duplicate detection", "Conflict detection", "Combined anomaly detection"]
METHOD_ORDER = ["Random Forest", "Logistic Regression", "Rule-based"]
TASK_LABEL = {
    "Duplicate detection": "Duplicate",
    "Conflict detection": "Conflict",
    "Combined anomaly detection": "Combined",
}

rows = []
for method in METHOD_ORDER:
    for task in TASK_ORDER:
        sub = df[(df.method == method) & (df.task == task)]
        assert len(sub) == 10, f"expected 10 seeds for {method}/{task}, got {len(sub)}"
        pos = int(sub.tp.iloc[0] + sub.fn.iloc[0])
        neg = int(sub.tn.iloc[0] + sub.fp.iloc[0])
        rows.append({
            "Method": method,
            "Task": TASK_LABEL[task],
            "Precision": f"{sub.precision.mean():.4f} ± {sub.precision.std(ddof=1):.4f}",
            "Recall":    f"{sub.recall.mean():.4f} ± {sub.recall.std(ddof=1):.4f}",
            "F1":        f"{sub.f1.mean():.4f} ± {sub.f1.std(ddof=1):.4f}",
            "FPR":       f"{sub.false_positive_rate.mean():.4f} ± {sub.false_positive_rate.std(ddof=1):.4f}",
            "Support":   f"{pos} / {neg}; {pos+neg}",
        })

table = pd.DataFrame(rows)
print(table.to_string(index=False))

# Paired combined-task test: RF minus Rule-based, one per seed
rf = df[(df.method == "Random Forest") & (df.task == "Combined anomaly detection")].set_index("seed").f1.sort_index()
ru = df[(df.method == "Rule-based")   & (df.task == "Combined anomaly detection")].set_index("seed").f1.sort_index()
assert list(rf.index) == list(ru.index) == list(range(42, 52)), "seed mismatch"

diff = rf - ru
n = len(diff)
mean_d = diff.mean()
sd_d = diff.std(ddof=1)
se = sd_d / np.sqrt(n)
t_zero = mean_d / se
t_margin = (mean_d - 0.01) / se
t_crit = stats.t.ppf(0.975, n - 1)
ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
p_zero = stats.t.sf(t_zero, n - 1)
p_margin = stats.t.sf(t_margin, n - 1)
k = int((diff > 0.01).sum())
sign_p = stats.binomtest(k, n, 0.5, alternative="greater").pvalue

print("\nPer-seed differences (RF - Rule):")
print(diff.round(6).to_string())
print(f"\nmean = {mean_d:.6f} ({mean_d*100:.2f} pp)")
print(f"SD   = {sd_d:.6f} ({sd_d*100:.2f} pp)")
print(f"95% t-CI = [{ci_lo*100:.2f}, {ci_hi*100:.2f}] pp")
print(f"one-sided paired t vs 0 = {t_zero:.2f}, df = {n-1}, p = {p_zero:.3e}")
print(f"one-sided paired t vs 1-pp margin = {t_margin:.2f}, df = {n-1}, p = {p_margin:.3e}")
print(f"sign test: {k}/{n} above 1 pp, p = {sign_p:.4f}")
