import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("metrics_all_seeds.csv")

METHODS = ["Random Forest", "Logistic Regression", "Rule-based"]
LABELS  = {"Random Forest": "Random Forest",
           "Logistic Regression": "Logistic Regression",
           "Rule-based": "Rule-based"}
COLORS  = {"Random Forest": "#1f77b4",
           "Logistic Regression": "#ff7f0e",
           "Rule-based": "#2ca02c"}
TASKS   = ["Duplicate detection", "Conflict detection", "Combined anomaly detection"]
TASK_LABELS = {"Duplicate detection": "Duplicate",
               "Conflict detection": "Conflict",
               "Combined anomaly detection": "Combined"}

# ---------- Figure 1: F1 by method and task, with SD error bars ----------
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(TASKS))
width = 0.25

for i, method in enumerate(METHODS):
    means, sds = [], []
    for task in TASKS:
        sub = df[(df.method == method) & (df.task == task)].f1
        means.append(sub.mean())
        sds.append(sub.std(ddof=1))
    ax.bar(x + (i - 1) * width, means, width,
           yerr=sds, capsize=4,
           label=LABELS[method], color=COLORS[method],
           edgecolor="black", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels([TASK_LABELS[t] for t in TASKS])
ax.set_ylabel("F1 score")
ax.set_ylim(0.75, 1.005)
ax.set_title("F1 by method and task (mean over 10 seeds, error bars = SD)")
ax.legend(loc="lower left", frameon=False)
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("fig1_f1_by_method_task.png", dpi=200)
plt.close()

# ---------- Figure 2: per-seed paired combined-task difference ----------
rf = df[(df.method == "Random Forest") &
        (df.task == "Combined anomaly detection")].set_index("seed").f1.sort_index()
ru = df[(df.method == "Rule-based") &
        (df.task == "Combined anomaly detection")].set_index("seed").f1.sort_index()
diff_pp = (rf - ru) * 100

fig, ax = plt.subplots(figsize=(7, 3.8))
seeds = diff_pp.index.astype(str)
ax.plot(seeds, diff_pp.values, "o-", color="#1f77b4")
ax.axhline(0, color="gray", linewidth=0.8)
ax.axhline(1.0, color="red", linestyle="--", linewidth=1,
           label="1-pp margin")
ax.axhline(diff_pp.mean(), color="black", linestyle=":",
           label=f"mean = {diff_pp.mean():.2f} pp")
ax.set_xlabel("Seed")
ax.set_ylabel("F1 difference (RF − rules), pp")
ax.set_title("Paired combined-task F1 difference per seed")
ax.legend(frameon=False)
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("fig2_paired_difference.png", dpi=200)
plt.close()

print("wrote fig1_f1_by_method_task.png and fig2_paired_difference.png")
print("mean diff =", round(diff_pp.mean(), 3), "pp, SD =", round(diff_pp.std(ddof=1), 3), "pp")
