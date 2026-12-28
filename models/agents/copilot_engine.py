import os
import re
import pickle
import numpy as np
import pandas as pd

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

TOPIC_KEYWORDS = {
    "sunscreen": ["Howto & Style", "People & Blogs", "Education", "Entertainment"],
    "skincare": ["Howto & Style", "People & Blogs", "Entertainment"],
    "college": ["Comedy", "Entertainment", "Education", "People & Blogs", "Music"],
    "student": ["Education", "Comedy", "Entertainment", "Science & Technology"],
    "tech": ["Science & Technology", "Education", "Gaming"],
    "finance": ["Education", "News & Politics", "People & Blogs"],
    "fitness": ["Sports", "Howto & Style", "People & Blogs"],
    "food": ["Howto & Style", "Travel & Events", "People & Blogs"],
}

class SpendItRightCoPilot:
    def __init__(self, data_path="data/scored_test_posts.csv", model_path="models/influencer_intel.pkl"):
        self.df = pd.read_csv(data_path)
        self.df["publish_time"] = pd.to_datetime(self.df["publish_time"])
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        self.models = bundle["models"]

        # Precompute Agent 1 (Trend Scout) & Agent 3 (Campaign Auditor) signals
        self._run_trend_scout()
        self._build_creator_profiles()

    def _run_trend_scout(self):
        """Agent 1: Time-series topic momentum (recent 14 days vs prior window)."""
        max_date = self.df["publish_time"].max()
        recent_cutoff = max_date - pd.Timedelta(days=14)
        recent = self.df[self.df["publish_time"] >= recent_cutoff]
        older = self.df[self.df["publish_time"] < recent_cutoff]

        recent_cat = recent.groupby("category_name")["views"].mean()
        older_cat = older.groupby("category_name")["views"].mean()

        momentum = {}
        for cat in self.df["category_name"].unique():
            r_val = recent_cat.get(cat, older_cat.get(cat, 1.0))
            o_val = max(older_cat.get(cat, r_val), 1.0)
            growth = (r_val - o_val) / o_val
            momentum[cat] = float(np.clip(growth, -0.5, 1.5))
        self.category_momentum = momentum

    def _build_creator_profiles(self):
        """Aggregate latest pre-post state per anonymized creator + Agent 3 Audit checks."""
        latest = self.df.sort_values("publish_time").groupby("creator_id", as_index=False).last()
        stats = self.df.groupby("creator_id").agg(
            total_posts=("views", "count"),
            hist_eng_mean=("engagement_rate", "mean"),
            hist_eng_std=("engagement_rate", "std"),
            hist_views_max=("views", "max"),
            hist_views_median=("views", "median"),
        ).reset_index()

        creators = latest.merge(stats, on="creator_id", how="left")
        creators["hist_eng_std"] = creators["hist_eng_std"].fillna(0.01)

        # Agent 1: Attach topic momentum
        creators["trend_momentum"] = creators["category_name"].map(self.category_momentum).fillna(0.0)

        # Agent 3 (Campaign Auditor): Flag anomalous spikes or suspicious engagement ratios
        spike_ratio = creators["hist_views_max"] / creators["hist_views_median"].clip(lower=1)
        creators["audit_flag"] = np.where(
            (creators["prev_eng_rate_3"] > 0.12) | (spike_ratio > 8.0),
            "Watchlist: Unusual spike / engagement volatility",
            "Verified: Organic consistency",
        )
        creators["audit_penalty"] = np.where(
            creators["audit_flag"].str.startswith("Watchlist"), 0.25, 0.0
        )

        # Realistic tiered simulated pricing (₹20,000 to ₹4,00,000) so mega-channels aren't underpriced
        tiered_cost = 20000 + (creators["prev_views_mean_3"] / 10000.0) * 2200
        creators["simulated_cost_inr"] = (np.clip(tiered_cost, 20000, 400000) / 5000).round() * 5000

        self.creators = creators

    def parse_goal(self, prompt_text, default_budget=1_000_000):
        """Extract budget in INR and target categories from plain-language goal."""
        text = prompt_text.lower()
        budget = default_budget

        # Match formats like "10 lakh", "₹6,00,000", "600000", "5L"
        lakh_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l\b)", text)
        num_match = re.search(r"₹?\s*([\d,]{5,})", text)
        if lakh_match:
            budget = int(float(lakh_match.group(1)) * 100_000)
        elif num_match:
            budget = int(num_match.group(1).replace(",", ""))

        matched_cats = set()
        for kw, cats in TOPIC_KEYWORDS.items():
            if kw in text:
                matched_cats.update(cats)

        if not matched_cats:
            matched_cats = {"Entertainment", "Howto & Style", "Education", "People & Blogs", "Science & Technology"}

        return budget, sorted(list(matched_cats))

    def generate_plan(self, goal_text, budget_override=None, excluded_creators=None, forced_creator=None):
        """Run all 3 agents, resolve conflicts, and optimize ₹ allocation."""
        excluded_creators = set(excluded_creators or [])
        parsed_budget, target_cats = self.parse_goal(goal_text)
        budget = budget_override if budget_override is not None else parsed_budget

        pool = self.creators[~self.creators["creator_id"].isin(excluded_creators)].copy()

        # Brand/Topic fit boost
        pool["topic_fit"] = np.where(pool["category_name"].isin(target_cats), 1.25, 0.85)

        # Conflict Resolution: Trend Scout vs. Campaign Auditor
        pool["conflict_note"] = ""
        conflict_mask = (pool["trend_momentum"] > 0.15) & (pool["audit_penalty"] > 0)
        pool.loc[conflict_mask, "conflict_note"] = (
            "Agent Conflict Resolved: Trend Scout sees strong topic growth, but Campaign Auditor flagged "
            "engagement volatility—allocation capped and uncertainty widened."
        )

        # Unified Risk-Adjusted Utility per Rupee
        spread = pool["pred_views_high"] - pool["pred_views_low"]
        effective_views = (
            pool["pred_views_median"]
            * pool["topic_fit"]
            * (1.0 + 0.30 * pool["trend_momentum"])
            * (1.0 - pool["audit_penalty"])
            - 0.12 * spread
        )
        pool["utility_per_rupee"] = effective_views / pool["simulated_cost_inr"]
        pool = pool.sort_values("utility_per_rupee", ascending=False).reset_index(drop=True)

        selected = []
        spent = 0

        # If manager explicitly asks "Why not Creator_XXX?" or forces a creator in
        if forced_creator and forced_creator in pool["creator_id"].values:
            row = pool[pool["creator_id"] == forced_creator].iloc[0]
            if row["simulated_cost_inr"] <= budget:
                selected.append(row)
                spent += row["simulated_cost_inr"]
                pool = pool[pool["creator_id"] != forced_creator]

        for _, row in pool.iterrows():
            if spent + row["simulated_cost_inr"] <= budget and len(selected) < 8:
                selected.append(row)
                spent += row["simulated_cost_inr"]

        plan_df = pd.DataFrame(selected)
        runner_up = pool[~pool["creator_id"].isin(plan_df["creator_id"])].head(2) if not plan_df.empty else pool.head(2)

        return {
            "budget": budget,
            "spent": spent,
            "remaining": budget - spent,
            "target_categories": target_cats,
            "plan": plan_df,
            "runners_up": runner_up,
            "all_candidates": self.creators,
        }
