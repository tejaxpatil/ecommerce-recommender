
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

FILES = {
    "train": "Video_Games.train.csv",
    "valid": "Video_Games.valid.csv",
    "test": "Video_Games.test.csv",
}

# Load all three splits
datasets = {
    name: pd.read_csv(DATA_DIR / filename)
    for name, filename in FILES.items()
}

train = datasets["train"]
valid = datasets["valid"]
test = datasets["test"]

def inspect_split(name, df):
    print(f"\n{'=' * 55}")
    print(f"{name.upper()} SPLIT")
    print("=" * 55)

    print("Interactions:", len(df))
    print("Unique users:", df["user_id"].nunique())
    print("Unique products:", df["parent_asin"].nunique())

    # Duplicate user-product pairs
    duplicates = df.duplicated(
        subset=["user_id", "parent_asin"]
    ).sum()

    print("Duplicate user-product pairs:", duplicates)

    # Timestamp range
    dates = pd.to_datetime(
        df["timestamp"], unit="ms", utc=True
    )

    print("Earliest timestamp:", dates.min())
    print("Latest timestamp:", dates.max())


for name, df in datasets.items():
    inspect_split(name, df)


# Compare validation and test against training
train_users = set(train["user_id"])
train_items = set(train["parent_asin"])

for name, df in [("Validation", valid), ("Testing", test)]:

    users = set(df["user_id"])
    items = set(df["parent_asin"])

    print(f"\n{'=' * 55}")
    print(f"{name.upper()} VS TRAINING")
    print("=" * 55)

    print("Users also present in training:",
          len(users & train_users))

    print("Users absent from training:",
          len(users - train_users))

    print("Products also present in training:",
          len(items & train_items))

    print("Products absent from training:",
          len(items - train_items))


# Chronological checks
print("\n" + "=" * 55)
print("CHRONOLOGICAL CHECKS")
print("=" * 55)

for name, df in datasets.items():
    print(
        f"{name}:",
        pd.to_datetime(df["timestamp"], unit="ms", utc=True).min(),
        "to",
        pd.to_datetime(df["timestamp"], unit="ms", utc=True).max()
    )

print("\nSplit integrity inspection completed!")