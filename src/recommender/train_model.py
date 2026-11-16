
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz

from src.recommender.item_based_cf import ItemBasedCF


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MATRIX_PATH = PROJECT_ROOT / "data/processed/user_item_matrix.npz"
MODEL_DIR = PROJECT_ROOT / "data/processed/models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_model(similarity):

    print("\n" + "=" * 60)
    print(f"FULL DATASET TRAINING: {similarity.upper()}")
    print("=" * 60)

    # Load full training matrix
    print("\nLoading training matrix...")

    matrix = load_npz(MATRIX_PATH).tocsr()

    print("Matrix shape:", matrix.shape)
    print("Interactions:", matrix.nnz)

    # Configure model
    model = ItemBasedCF(
        similarity=similarity,
        n_neighbors=50,
        min_common_users=2,
        block_size=64
    )

    # Train
    print("\nStarting training...")

    start_time = time.perf_counter()

    model.fit(matrix)

    elapsed = time.perf_counter() - start_time

    # Save similarity matrix
    model_path = MODEL_DIR / f"{similarity}_model.npz"

    save_npz(
        model_path,
        model.similarity_matrix
    )

    # Save user means for adjusted cosine
    if similarity == "adjusted_cosine":

        np.save(
            MODEL_DIR / "user_means.npy",
            model.user_means
        )

    # Save model configuration
    metadata = {
        "similarity": similarity,
        "n_users": matrix.shape[0],
        "n_items": matrix.shape[1],
        "training_interactions": int(matrix.nnz),
        "n_neighbors": model.n_neighbors,
        "min_common_users": model.min_common_users,
        "block_size": model.block_size,
        "stored_similarities": int(model.similarity_matrix.nnz),
        "training_time_seconds": round(elapsed, 2)
    }

    metadata_path = MODEL_DIR / f"{similarity}_metadata.json"

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Model saved:", model_path)
    print("Stored similarities:", model.similarity_matrix.nnz)
    print("Training time:", round(elapsed, 2), "seconds")

    print("\nModel files:")

    for file in sorted(MODEL_DIR.iterdir()):
        print("-", file.name)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--similarity",
        choices=["cosine", "adjusted_cosine"],
        required=True
    )

    args = parser.parse_args()

    train_model(args.similarity)
