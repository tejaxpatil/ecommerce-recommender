import sys
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender.popularity import PopularityRecommender


MATRIX_PATH = PROJECT_ROOT / "data/processed/user_item_matrix.npz"
USER_MAPPING_PATH = PROJECT_ROOT / "data/processed/user_mapping.json"
ITEM_MAPPING_PATH = PROJECT_ROOT / "data/processed/item_mapping.json"


def main():

    print("\nLoading processed data...")

    matrix = load_npz(MATRIX_PATH).tocsr()

    with open(USER_MAPPING_PATH, "r") as f:
        user_mapping = json.load(f)

    with open(ITEM_MAPPING_PATH, "r") as f:
        item_mapping = json.load(f)

    reverse_items = {
        idx: item_id
        for item_id, idx in item_mapping.items()
    }

    print("Matrix shape:", matrix.shape)

    print("\nTraining popularity recommender...")

    model = PopularityRecommender()
    model.fit(matrix)

    print("Model trained successfully!")

    # Pick one user from the training data.
    example_user = next(iter(user_mapping))

    user_idx = user_mapping[example_user]

    recommendations = model.recommend(
        user_idx=user_idx,
        n=10
    )

    print("\nExample user:", example_user)

    print("\nTop 10 recommendations:")

    for rank, item_idx in enumerate(recommendations, start=1):

        item_id = reverse_items[item_idx]

        popularity = model.get_item_popularity(item_idx)

        print(
            f"{rank:2}. Product: {item_id} | "
            f"Training interactions: {popularity}"
        )

    # Verify recommendations are not previously rated.
    seen_items = set(matrix[user_idx].indices)

    assert len(recommendations) == 10
    assert len(set(recommendations)) == 10
    assert not (set(recommendations) & seen_items)

    print("\nAll popularity recommender tests passed!")


if __name__ == "__main__":
    main()
