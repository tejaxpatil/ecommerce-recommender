import pandas as pd
from pathlib import Path

# Dataset location
DATA_DIR = Path("data/raw")

files = {
    "Training": "Video_Games.train.csv",
    "Validation": "Video_Games.valid.csv",
    "Testing": "Video_Games.test.csv",
}

for split_name, filename in files.items():

    file_path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} DATASET")
    print("=" * 60)

    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst five records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nUnique users:", df["user_id"].nunique())
    print("Unique products:", df["parent_asin"].nunique())

    print("\nRating distribution:")
    print(df["rating"].value_counts().sort_index())

print("\nDataset inspection completed!")
