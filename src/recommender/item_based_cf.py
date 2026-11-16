
import numpy as np
from scipy.sparse import csr_matrix, diags


class ItemBasedCF:
    """
    Item-based collaborative filtering recommender.

    Supported similarity methods:
        - cosine
        - adjusted_cosine

    Cosine:
        Computes similarity using the original user-item ratings.

    Adjusted Cosine:
        Subtracts each user's average rating from their observed ratings
        before computing item-item similarities.

        Both positive and negative similarities are retained.

    Recommendations are generated using a weighted sum of user rating
    deviations from their mean rating.
    """

    def __init__(
        self,
        similarity="cosine",
        n_neighbors=50,
        min_common_users=2,
        block_size=128,
        regularization=0.0,
    ):
        if similarity not in ("cosine", "adjusted_cosine"):
            raise ValueError(
                "similarity must be 'cosine' or 'adjusted_cosine'"
            )

        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")

        if min_common_users < 1:
            raise ValueError("min_common_users must be at least 1")

        if block_size < 1:
            raise ValueError("block_size must be at least 1")

        if regularization < 0:
            raise ValueError("regularization must be non-negative")

        self.similarity = similarity
        self.n_neighbors = n_neighbors
        self.min_common_users = min_common_users
        self.block_size = block_size
        self.regularization = float(regularization)

        self.similarity_matrix = None
        self.user_means = None
        self.n_users = 0
        self.n_items = 0
        self.is_fitted = False

    # ---------------------------------------------------------
    # FIT
    # ---------------------------------------------------------

    def fit(self, user_item_matrix):
        """
        Calculate item-item similarities using blockwise sparse
        matrix multiplication.

        Parameters
        ----------
        user_item_matrix : scipy.sparse matrix
            CSR user-item rating matrix.

        Returns
        -------
        self
        """

        matrix = csr_matrix(user_item_matrix, dtype=np.float64)
        self.user_item_matrix = matrix

        self.n_users, self.n_items = matrix.shape

        if matrix.nnz == 0:
            raise ValueError("The user-item matrix is empty")

        # Calculate each user's average rating.
        user_rating_sums = np.asarray(
            matrix.sum(axis=1)
        ).ravel()

        user_interaction_counts = np.diff(matrix.indptr)

        self.user_means = np.divide(
            user_rating_sums,
            user_interaction_counts,
            out=np.zeros(self.n_users, dtype=np.float64),
            where=user_interaction_counts > 0,
        )

        # Prepare the matrix used for similarity calculation.
        if self.similarity == "adjusted_cosine":

            # Subtract each user's mean from their observed ratings.
            similarity_data = matrix.copy()

            row_means = np.repeat(
                self.user_means,
                user_interaction_counts,
            )

            similarity_data.data -= row_means

        else:
            similarity_data = matrix.copy()

        similarity_data = similarity_data.tocsr()
        similarity_data.eliminate_zeros()

        # Calculate item vector norms.
        item_squared_norms = np.asarray(
            similarity_data.power(2).sum(axis=0)
        ).ravel()

        item_norms = np.sqrt(item_squared_norms)

        # Binary matrix is used to count common users.
        binary_matrix = matrix.copy()
        binary_matrix.data = np.ones_like(binary_matrix.data)

        binary_matrix = binary_matrix.tocsr()

        # Transpose for item-item calculations.
        item_matrix = similarity_data.T.tocsr()
        item_binary_matrix = binary_matrix.T.tocsr()

        rows = []
        columns = []
        values = []

        total_positive = 0
        total_negative = 0

        # Process item rows in blocks to reduce memory usage.
        for start in range(0, self.n_items, self.block_size):

            end = min(
                start + self.block_size,
                self.n_items,
            )

            item_block = item_matrix[start:end]

            # Dot products between current block and all items.
            dot_products = (
                item_block @ item_matrix.T
            ).toarray()

            # Number of users who interacted with both items.
            common_counts = (
                item_binary_matrix[start:end]
                @ item_binary_matrix.T
            ).toarray()

            for local_idx in range(end - start):

                item_idx = start + local_idx

                similarities = dot_products[local_idx]

                # Cosine denominator.
                denominator = (
                    item_norms[item_idx] * item_norms
                )

                valid = (
                    (common_counts[local_idx] >= self.min_common_users)
                    & (denominator > 0)
                )

                # An item cannot be its own neighbour.
                valid[item_idx] = False

                similarities = np.divide(
                    similarities,
                    denominator,
                    out=np.zeros(self.n_items, dtype=np.float64),
                    where=denominator > 0,
                )

                if self.similarity == "cosine":

                    # Ordinary cosine similarities are nonnegative
                    # for positive rating data.
                    valid &= similarities > 0

                    candidate_indices = np.flatnonzero(valid)

                    if candidate_indices.size == 0:
                        continue

                    candidate_scores = similarities[candidate_indices]

                    # Retain the strongest positive neighbours.
                    if candidate_indices.size > self.n_neighbors:

                        selected = np.argpartition(
                            candidate_scores,
                            -self.n_neighbors,
                        )[-self.n_neighbors:]

                        candidate_indices = candidate_indices[selected]
                        candidate_scores = candidate_scores[selected]

                    order = np.argsort(-candidate_scores)

                else:

                    # Adjusted cosine can be positive or negative.
                    # Retain the strongest neighbours by absolute value.
                    valid &= np.abs(similarities) > 1e-12

                    candidate_indices = np.flatnonzero(valid)

                    if candidate_indices.size == 0:
                        continue

                    candidate_scores = similarities[candidate_indices]
                    absolute_scores = np.abs(candidate_scores)

                    if candidate_indices.size > self.n_neighbors:

                        selected = np.argpartition(
                            absolute_scores,
                            -self.n_neighbors,
                        )[-self.n_neighbors:]

                        candidate_indices = candidate_indices[selected]
                        candidate_scores = candidate_scores[selected]

                    order = np.argsort(-np.abs(candidate_scores))

                candidate_indices = candidate_indices[order]
                candidate_scores = candidate_scores[order]

                rows.extend(
                    [item_idx] * len(candidate_indices)
                )

                columns.extend(
                    candidate_indices.tolist()
                )

                values.extend(
                    candidate_scores.tolist()
                )

                if self.similarity == "adjusted_cosine":
                    total_positive += int(
                        np.sum(candidate_scores > 0)
                    )
                    total_negative += int(
                        np.sum(candidate_scores < 0)
                    )

        # Construct the sparse item-item similarity matrix.
        self.similarity_matrix = csr_matrix(
            (
                np.asarray(values, dtype=np.float64),
                (
                    np.asarray(rows, dtype=np.int32),
                    np.asarray(columns, dtype=np.int32),
                ),
            ),
            shape=(self.n_items, self.n_items),
        )

        self.similarity_matrix.eliminate_zeros()

        self.is_fitted = True

        print(f"Similarity method: {self.similarity}")
        print(f"Users: {self.n_users:,}")
        print(f"Items: {self.n_items:,}")
        print(
            f"Stored similarities: "
            f"{self.similarity_matrix.nnz:,}"
        )

        if self.similarity == "adjusted_cosine":
            print(
                f"Positive similarities: {total_positive:,}"
            )
            print(
                f"Negative similarities: {total_negative:,}"
            )

        return self

    # ---------------------------------------------------------
    # RECOMMEND
    # ---------------------------------------------------------

    def recommend(self, user_idx, n=10):
        """
        Generate personalized recommendations for a user.

        Previously rated items are excluded.

        Returns
        -------
        list of tuples
            [(item_idx, predicted_rating), ...]
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Model has not been fitted. Call fit() first."
            )

        if user_idx < 0 or user_idx >= self.n_users:
            raise IndexError("Invalid user index")

        if n < 1:
            return []

        # The training matrix must be supplied to fit().
        # Store it separately when fitting so recommendations
        # can access the user's interaction history.
        if not hasattr(self, "user_item_matrix"):
            raise RuntimeError(
                "Training matrix is unavailable. "
                "Fit the model again using the updated implementation."
            )

        user_row = self.user_item_matrix.getrow(user_idx)

        seen_items = user_row.indices
        seen_ratings = user_row.data

        if len(seen_items) == 0:
            return []

        user_mean = float(self.user_means[user_idx])

        # Calculate rating deviations from the user's mean.
        rating_deviations = seen_ratings - user_mean

        # Similarities between previously rated items and all items.
        neighbor_similarities = (
            self.similarity_matrix[seen_items]
        )

        # Weighted sum of rating deviations.
        weighted_scores = np.asarray(
            neighbor_similarities.T @ rating_deviations
        ).ravel()

        # Sum of absolute similarity weights.
        similarity_support = np.asarray(
            abs(neighbor_similarities).sum(axis=0)
        ).ravel()

        # Avoid division by zero for unsupported candidates.
        valid_candidates = (
            (similarity_support > 1e-12)
        )

        # Exclude products the user has already rated.
        valid_candidates[seen_items] = False

        candidate_indices = np.flatnonzero(valid_candidates)

        if candidate_indices.size == 0:
            return []

        # Weighted deviation prediction.
        raw_predictions = (
            user_mean
            + weighted_scores[candidate_indices]
            / (
                similarity_support[candidate_indices]
                + self.regularization
            )
        )

        # Clip predictions to the dataset's 1-5 rating scale.
        predictions = np.clip(
            raw_predictions,
            1.0,
            5.0,
        )

        candidate_support = similarity_support[candidate_indices]

        # Sort by:
        # 1. Predicted rating, descending.
        # 2. Similarity support, descending.
        # 3. Item index, ascending, for deterministic ties.
        ranking = np.lexsort(
            (
                candidate_indices,
                -candidate_support,
                -predictions,
            )
        )

        top_positions = ranking[:n]

        recommendations = []

        for position in top_positions:

            item_idx = int(candidate_indices[position])
            predicted_rating = float(predictions[position])

            recommendations.append(
                (item_idx, predicted_rating)
            )

        return recommendations

    # ---------------------------------------------------------
    # SAVE / LOAD SUPPORT
    # ---------------------------------------------------------

    def get_similarity_matrix(self):
        """Return the fitted item-item similarity matrix."""

        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted")

        return self.similarity_matrix

    def get_user_means(self):
        """Return the calculated user mean ratings."""

        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted")

        return self.user_means
