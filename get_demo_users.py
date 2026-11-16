
import pandas as pd
import json

# Load original training dataset
df = pd.read_csv("data/raw/Video_Games.train.csv")

# Load user-to-index mapping
with open("data/processed/user_mapping.json", "r") as f:
    user_mapping = json.load(f)

# Calculate interaction count and average rating per user
user_stats = (
    df.groupby("user_id")
    .agg(
        interactions=("parent_asin", "count"),
        mean_rating=("rating", "mean")
    )
    .reset_index()
)

# Keep users with at least 5 interactions
eligible = user_stats[
    user_stats["interactions"] >= 5
].copy()

# Select users with low, medium and high interaction counts
eligible = eligible.sort_values("interactions")

positions = [
    0,
    len(eligible) // 2,
    len(eligible) - 1
]

selected = eligible.iloc[positions]

print("\nSELECTED DEMO USERS")
print("=" * 65)

for _, row in selected.iterrows():

    user_id = row["user_id"]

    print("\nUser ID:", user_id)
    print("User index:", user_mapping.get(user_id))
    print("Interactions:", row["interactions"])
    print("Average rating:", round(row["mean_rating"], 3))
