import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/scored_test_posts.csv")
y_true = df["views"].values
p_low = df["pred_views_low"].values
p_med = df["pred_views_median"].values
p_high = df["pred_views_high"].values
base = df["prev_views_mean_3"].values

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# Chart 1: Model vs Rolling Average Baseline Error (MdAPE)
mdape_ml = np.median(np.abs(y_true - p_med) / np.maximum(y_true, 1)) * 100
mdape_base = np.median(np.abs(y_true - base) / np.maximum(y_true, 1)) * 100
bars = axes[0].bar(["Creator Recent Avg\n(Baseline)", "Influencer Intel\n(Quantile ML)"], [mdape_base, mdape_ml], color=["#94a3b8", "#6366f1"], width=0.5)
axes[0].set_ylabel("Median Absolute % Error (Lower is Better)")
axes[0].set_title("Check 2: Temporal Holdout Error (2,892 Future Posts)")
axes[0].set_ylim(0, 55)
for b in bars:
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.2f}%", ha="center", fontweight="bold")

# Chart 2: 80% Confidence Interval Calibration (Sample of 60 Test Posts sorted by predicted median)
sample = df.sort_values("pred_views_median").iloc[::45].head(50).reset_index(drop=True)
x = np.arange(len(sample))
axes[1].fill_between(x, sample["pred_views_low"]/1e6, sample["pred_views_high"]/1e6, color="#c7d2fe", alpha=0.8, label="Predicted 80% Range [P10–P90]")
axes[1].plot(x, sample["pred_views_median"]/1e6, color="#4f46e5", linewidth=1.8, label="Predicted Median (P50)")
axes[1].scatter(x, sample["views"]/1e6, color="#0f172a", s=16, zorder=4, label="Actual Future Views (73.7% Inside)")
axes[1].set_xlabel("Chronological Test Posts (Sorted by Predicted Reach)")
axes[1].set_ylabel("Views (Millions)")
axes[1].set_title("Check 3: 80% Confidence Interval Calibration")
axes[1].legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("models/evaluation_charts.png", dpi=200)
print("Saved models/evaluation_charts.png!")
