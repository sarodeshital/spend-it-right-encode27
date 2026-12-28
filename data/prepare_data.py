import os
import pandas as pd
import numpy as np

CATEGORY_MAP = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
}

def prepare_dataset(raw_path="data/INvideos.csv.xlsx", output_dir="data"):
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Could not find {raw_path}. Please place your dataset inside the data/ folder."
        )

    print(f"Loading {raw_path}...")
    try:
        df = pd.read_csv(raw_path, encoding="utf-8", on_bad_lines="skip")
    except Exception:
        df = pd.read_excel(raw_path)

    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df = df.dropna(subset=["publish_time", "channel_title", "views"]).copy()
    df = df.sort_values("publish_time").drop_duplicates(subset=["video_id"], keep="first")

    creator_counts = df["channel_title"].value_counts()
    active_creators = creator_counts[creator_counts >= 4].index
    df = df[df["channel_title"].isin(active_creators)].copy()

    # STRICT ANONYMIZATION: Replace real creator names with Creator_001, Creator_002...
    unique_creators = sorted(df["channel_title"].unique())
    anon_map = {name: f"Creator_{i+1:03d}" for i, name in enumerate(unique_creators)}
    df["creator_id"] = df["channel_title"].map(anon_map)

    df = df.drop(columns=["channel_title", "video_id", "thumbnail_link"], errors="ignore")

    df["category_name"] = df["category_id"].map(CATEGORY_MAP).fillna("Lifestyle & General")
    df["engagement_rate"] = (df["likes"] + df["comment_count"]) / df["views"].clip(lower=1)
    df["title_length"] = df["title"].astype(str).str.len()
    df["tag_count"] = df["tags"].astype(str).apply(lambda x: 0 if x == "[none]" else len(x.split("|")))
    df["publish_hour"] = df["publish_time"].dt.hour
    df["publish_dayofweek"] = df["publish_time"].dt.dayofweek

    df = df.sort_values(["creator_id", "publish_time"]).reset_index(drop=True)
    grouped = df.groupby("creator_id")

    df["prior_post_count"] = grouped.cumcount()
    df["prev_views_mean_3"] = grouped["views"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    df["prev_views_std_3"] = grouped["views"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).std()
    ).fillna(0)
    df["prev_eng_rate_3"] = grouped["engagement_rate"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    df["days_since_last_post"] = (
        grouped["publish_time"].diff().dt.total_seconds() / 86400.0
    ).fillna(7.0)

    df = df.dropna(subset=["prev_views_mean_3"]).copy()

    # Labeled SIMULATED INR pricing based on prior median reach
    raw_price = 15000 + (df["prev_views_mean_3"] / 10000.0) * 1800
    df["simulated_cost_inr"] = (np.clip(raw_price, 15000, 250000) / 5000).round() * 5000

    keep_cols = [
        "creator_id",
        "publish_time",
        "category_id",
        "category_name",
        "title",
        "tags",
        "prior_post_count",
        "prev_views_mean_3",
        "prev_views_std_3",
        "prev_eng_rate_3",
        "days_since_last_post",
        "title_length",
        "tag_count",
        "publish_hour",
        "publish_dayofweek",
        "simulated_cost_inr",
        "views",
        "likes",
        "comment_count",
        "engagement_rate",
    ]
    df = df[keep_cols].sort_values("publish_time").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "clean_creator_posts.csv"), index=False)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print(f"Total anonymized posts: {len(df)} across {df['creator_id'].nunique()} creators")
    print(f"Train set (older 80%): {len(train_df)} rows ({train_df['publish_time'].min().date()} to {train_df['publish_time'].max().date()})")
    print(f"Test set  (newer 20%): {len(test_df)} rows ({test_df['publish_time'].min().date()} to {test_df['publish_time'].max().date()})")

if __name__ == "__main__":
    prepare_dataset()
clear