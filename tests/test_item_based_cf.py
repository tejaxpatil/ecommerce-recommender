import sys
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender.item_based_cf import ItemBasedCF


def main():

    print("\nLoading training matrix...")

    full_matrix = load_npz(
        PROJECT_ROOT / "data/processed/user_item_matrix.npz"
    ).tocsr()

    # Select the 500 most frequently rated products.
    item_counts = np.diff(full_matrix.tocsc().indptr)

    top_items = np.argsort(item_counts)[-500:]

    # Restrict the matrix to these popular products.
    popular_item_matrix = full_matrix[:, top_items].tocsr()

    # Select users who rated at least 3 of these products.
    user_counts = np.diff(popular_item_matrix.indptr)

    eligible_users = np.flatnonzero(user_counts >= 3)

    # Select the 5,000 most active eligible users.
    selected_users = eligible_users[
        np.argsort(user_counts[eligible_users])[::-1][:5000]
    ]

    sample = popular_item_matrix[selected_users].tocsr()

    print("Sample matrix shape:", sample.shape)
    print("Sample interactions:", sample.nnz)

    for method in ["cosine", "adjusted_cosine"]:

        print("\n" + "=" * 55)
        print("TESTING:", method.upper())
        print("=" * 55)

        model = ItemBasedCF(
            similarity=method,
            n_neighbors=20,
            min_common_users=2,
            block_size=100
        )

        model.fit(sample)

        similarities = model.similarity_matrix

        assert similarities.shape == (sample.shape[1], sample.shape[1])

        assert similarities.nnz > 0

        # Similarities should be finite and positive.
        assert np.isfinite(similarities.data).all()
        assert (similarities.data > 0).all()

        # No item should be its own neighbor.
        assert similarities.diagonal().sum() == 0

        # Every item should have at most 20 neighbors.
        neighbor_counts = np.diff(similarities.indptr)

        assert np.all(neighbor_counts <= 20)

        # Find a user with at least one training rating.
        user_idx = next(
            idx
            for idx in range(sample.shape[0])
            if sample.indptr[idx + 1] > sample.indptr[idx]
        )

        recommendations = model.recommend(
            user_idx=user_idx,
            n=10
        )

        seen_items = set(sample[user_idx].indices)

        recommended_items = {
            item_idx for item_idx, score in recommendations
        }

        assert len(recommendations) <= 10
        assert len(recommended_items) == len(recommendations)
        assert not recommended_items.intersection(seen_items)

        print("Similarity matrix:", similarities.shape)
        print("Stored similarities:", similarities.nnz)
        print("Example user:", user_idx)
        print("Recommendations:", len(recommendations))

        for rank, (item_idx, score) in enumerate(
            recommendations, start=1
        ):
            print(
                f"{rank:2}. Product index: {item_idx} "
                f"| Predicted rating: {score:.4f}"
            )

        print(f"{method} test passed!")

    print("\nAll Item-Based CF tests passed!")


if __name__ == "__main__":
    main()
