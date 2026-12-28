import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

FEATURES = [
    "category_id",
    "prior_post_count",
    "prev_views_mean_3",
    "prev_views_std_3",
    "prev_eng_rate_3",
    "days_since_last_post",
    "title_length",
    "tag_count",
    "publish_hour",
    "publish_dayofweek",
]

def train_and_evaluate(train_path="data/train.csv", test_path="data/test.csv", model_dir="models"):
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Missing train.csv or test.csv. Run `python data/prepare_data.py` first.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURES]
    y_train_log = np.log1p(train_df["views"].clip(lower=0))

    X_test = test_df[FEATURES]
    y_test_actual = test_df["views"].values

    quantiles = {"low_80": 0.10, "median": 0.50, "high_80": 0.90}
    models = {}
    preds = {}

    for name, alpha in quantiles.items():
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train_log)
        models[name] = model
        preds[name] = np.expm1(model.predict(X_test))

    pred_low = np.minimum(preds["low_80"], preds["median"])
    pred_med = preds["median"]
    pred_high = np.maximum(preds["high_80"], preds["median"])

    test_df["pred_views_low"] = pred_low
    test_df["pred_views_median"] = pred_med
    test_df["pred_views_high"] = pred_high

    baseline_recent_avg = test_df["prev_views_mean_3"].values

    mae_model = mean_absolute_error(y_test_actual, pred_med)
    mae_baseline = mean_absolute_error(y_test_actual, baseline_recent_avg)

    mdape_model = np.median(np.abs(y_test_actual - pred_med) / np.maximum(y_test_actual, 1)) * 100
    mdape_baseline = np.median(np.abs(y_test_actual - baseline_recent_avg) / np.maximum(y_test_actual, 1)) * 100

    in_interval = (y_test_actual >= pred_low) & (y_test_actual <= pred_high)
    empirical_coverage = np.mean(in_interval) * 100

    budget = 1_000_000
    candidates = test_df.sort_values("publish_time").groupby("creator_id", as_index=False).last()

    uncertainty_penalty = 0.15 * (candidates["pred_views_high"] - candidates["pred_views_low"])
    candidates["risk_adjusted_score"] = (candidates["pred_views_median"] - uncertainty_penalty) / candidates["simulated_cost_inr"]
    copilot_sorted = candidates.sort_values("risk_adjusted_score", ascending=False)

    spent_copilot, actual_views_copilot, picks_copilot = 0, 0, []
    for _, row in copilot_sorted.iterrows():
        if spent_copilot + row["simulated_cost_inr"] <= budget:
            spent_copilot += row["simulated_cost_inr"]
            actual_views_copilot += row["views"]
            picks_copilot.append(row["creator_id"])

    naive_sorted = candidates.sort_values("prev_views_mean_3", ascending=False)
    spent_naive, actual_views_naive, picks_naive = 0, 0, []
    for _, row in naive_sorted.iterrows():
        if spent_naive + row["simulated_cost_inr"] <= budget:
            spent_naive += row["simulated_cost_inr"]
            actual_views_naive += row["views"]
            picks_naive.append(row["creator_id"])

    print("\n================ EVALUATION SUMMARY (FOR PDF REPORT) ================")
    print(f"1. Temporal Test Posts Evaluated: {len(test_df)}")
    print(f"2. Median Absolute % Error (MdAPE):")
    print(f"   - Influencer Intel (Quantile ML): {mdape_model:.2f}%  (MAE: {mae_model:,.0f} views)")
    print(f"   - Creator Recent Avg Baseline:    {mdape_baseline:.2f}%  (MAE: {mae_baseline:,.0f} views)")
    print(f"3. 80% Confidence Interval Coverage: {empirical_coverage:.2f}% of actual posts fell inside [P10, P90]")
    print(f"4. ₹10,00,000 Portfolio Backtest (Realized Test Views):")
    print(f"   - Co-Pilot Risk-Adjusted Plan ({len(picks_copilot)} creators, ₹{spent_copilot:,.0f} spent): {actual_views_copilot:,.0f} actual views")
    print(f"   - Most-Followed Creators Plan ({len(picks_naive)} creators, ₹{spent_naive:,.0f} spent): {actual_views_naive:,.0f} actual views")
    lift = ((actual_views_copilot - actual_views_naive) / max(actual_views_naive, 1)) * 100
    print(f"   - Net View Lift from Co-Pilot: {lift:+.2f}%")
    print("=====================================================================\n")

    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "influencer_intel.pkl"), "wb") as f:
        pickle.dump({"models": models, "features": FEATURES}, f)
    test_df.to_csv("data/scored_test_posts.csv", index=False)
    print("Saved models/influencer_intel.pkl and data/scored_test_posts.csv")

if __name__ == "__main__":
    train_and_evaluate()
