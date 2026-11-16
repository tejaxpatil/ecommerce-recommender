import numpy as np
from scipy.sparse import csr_matrix


class PopularityRecommender:
    """
    Non-personalized baseline recommender.

    Products are ranked by the number of interactions
    observed in the training dataset.
    """

    def __init__(self):
        self.popularity_scores = None
        self.ranked_items = None
        self.user_item_matrix = None

    def fit(self, user_item_matrix: csr_matrix):
        """
        Learn product popularity from training interactions.
        """

        self.user_item_matrix = user_item_matrix.tocsr()

        # Number of users who interacted with each product.
        item_matrix = self.user_item_matrix.tocsc()

        self.popularity_scores = np.diff(
            item_matrix.indptr
        )

        # Higher popularity first.
        # Item index provides deterministic tie-breaking.
        item_indices = np.arange(
            self.user_item_matrix.shape[1]
        )

        self.ranked_items = np.lexsort(
            (item_indices, -self.popularity_scores)
        )

        return self

    def recommend(self, user_idx: int, n: int = 10):
        """
        Return the top-N popular products not already
        present in the user's training history.
        """

        if self.ranked_items is None:
            raise RuntimeError("Call fit() before recommend().")

        if not 0 <= user_idx < self.user_item_matrix.shape[0]:
            raise ValueError("Invalid user index.")

        if n <= 0:
            return []

        # Products already rated by this user.
        seen_items = set(
            self.user_item_matrix[user_idx].indices
        )

        recommendations = []

        for item_idx in self.ranked_items:
            if item_idx not in seen_items:
                recommendations.append(int(item_idx))

            if len(recommendations) == n:
                break

        return recommendations

    def get_item_popularity(self, item_idx: int):
        """Return the training interaction count for an item."""

        return int(self.popularity_scores[item_idx])
