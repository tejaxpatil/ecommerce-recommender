import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


FILES = {
    "train": "Video_Games.train.csv",
    "valid": "Video_Games.valid.csv",
    "test": "Video_Games.test.csv",
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading datasets...")

datasets = {
    name: pd.read_csv(RAW_DIR / filename)
    for name, filename in FILES.items()
}

train = datasets["train"].copy()
valid = datasets["valid"].copy()
test = datasets["test"].copy()

print("All datasets loaded.")


# --------------------------------------------------
# VALIDATE TRAINING DATA
# --------------------------------------------------

required_columns = {
    "user_id", "parent_asin", "rating", "timestamp"
}

for name, df in datasets.items():

    if not required_columns.issubset(df.columns):
        raise ValueError(f"Unexpected columns in {name} dataset.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError(f"Missing values found in {name} dataset.")

    if not df["rating"].between(1, 5).all():
        raise ValueError(f"Invalid ratings found in {name} dataset.")

    if df.duplicated(["user_id", "parent_asin"]).any():
        raise ValueError(f"Duplicate interactions found in {name}.")


# --------------------------------------------------
# CREATE TRAINING ID MAPPINGS
# --------------------------------------------------

print("\nCreating user and product mappings...")

# Sorting ensures deterministic index assignment.
user_ids = sorted(train["user_id"].unique())
item_ids = sorted(train["parent_asin"].unique())

user_to_idx = {
    user_id: idx
    for idx, user_id in enumerate(user_ids)
}

item_to_idx = {
    item_id: idx
    for idx, item_id in enumerate(item_ids)
}

print("Users:", len(user_to_idx))
print("Products:", len(item_to_idx))


# --------------------------------------------------
# BUILD SPARSE USER-ITEM MATRIX
# --------------------------------------------------

print("\nBuilding sparse user-item matrix...")

train["user_idx"] = train["user_id"].map(user_to_idx)
train["item_idx"] = train["parent_asin"].map(item_to_idx)

n_users = len(user_ids)
n_items = len(item_ids)

user_item_matrix = csr_matrix(
    (
        train["rating"].to_numpy(dtype=np.float32),
        (
            train["user_idx"].to_numpy(dtype=np.int32),
            train["item_idx"].to_numpy(dtype=np.int32),
        )
    ),
    shape=(n_users, n_items),
    dtype=np.float32
)

user_item_matrix.sort_indices()

save_npz(
    PROCESSED_DIR / "user_item_matrix.npz",
    user_item_matrix
)

print("Sparse matrix created.")
print("Matrix shape:", user_item_matrix.shape)
print("Stored ratings:", user_item_matrix.nnz)


# --------------------------------------------------
# MAP VALIDATION AND TEST DATA
# --------------------------------------------------

def map_split(df, split_name):

    mapped = df.copy()

    mapped["user_idx"] = (
        mapped["user_id"].map(user_to_idx).fillna(-1).astype(np.int32)
    )

    mapped["item_idx"] = (
        mapped["parent_asin"].map(item_to_idx).fillna(-1).astype(np.int32)
    )

    mapped["user_known"] = mapped["user_idx"] >= 0
    mapped["item_known"] = mapped["item_idx"] >= 0

    output = mapped[
        [
            "user_idx",
            "item_idx",
            "rating",
            "timestamp",
            "user_known",
            "item_known",
        ]
    ]

    output.to_csv(
        PROCESSED_DIR / f"{split_name}_mapped.csv",
        index=False
    )

    return mapped


print("\nMapping validation data...")
valid_mapped = map_split(valid, "valid")

print("Mapping test data...")
test_mapped = map_split(test, "test")


# --------------------------------------------------
# COLD-START REPORT
# --------------------------------------------------

def split_statistics(name, df):

    unseen_users = (~df["user_known"]).sum()
    unseen_items = (~df["item_known"]).sum()

    both_unknown = (
        (~df["user_known"]) & (~df["item_known"])
    ).sum()

    warm_start = (
        df["user_known"] & df["item_known"]
    ).sum()

    return {
        "split": name,
        "interactions": len(df),
        "known_user_interactions": int(df["user_known"].sum()),
        "unseen_user_interactions": int(unseen_users),
        "known_item_interactions": int(df["item_known"].sum()),
        "unseen_item_interactions": int(unseen_items),
        "both_unknown_interactions": int(both_unknown),
        "warm_start_interactions": int(warm_start),
    }


statistics = [
    split_statistics("validation", valid_mapped),
    split_statistics("test", test_mapped),
]

print("\nCOLD-START STATISTICS")

for row in statistics:
    print("\n", row)


# --------------------------------------------------
# SAVE MAPPINGS AND METADATA
# --------------------------------------------------

print("\nSaving mappings...")

with open(PROCESSED_DIR / "user_mapping.json", "w") as f:
    json.dump(user_to_idx, f)

with open(PROCESSED_DIR / "item_mapping.json", "w") as f:
    json.dump(item_to_idx, f)


density = user_item_matrix.nnz / (
    n_users * n_items
)

metadata = {
    "dataset": "Amazon Reviews 2023 - Video Games 5-Core",
    "n_users": n_users,
    "n_items": n_items,
    "n_interactions": int(user_item_matrix.nnz),
    "matrix_density": float(density),
    "matrix_sparsity": float(1 - density),
    "rating_min": float(train["rating"].min()),
    "rating_max": float(train["rating"].max()),
    "cold_start_statistics": statistics,
}

with open(PROCESSED_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("Users:", n_users)
print("Products:", n_items)
print("Interactions:", user_item_matrix.nnz)

print(f"Matrix density: {density:.6%}")
print(f"Matrix sparsity: {(1-density):.6%}")

print("\nGenerated files:")

for file in sorted(PROCESSED_DIR.iterdir()):
    print("-", file.name)

print("\nReady for recommendation algorithm development!")