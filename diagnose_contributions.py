
from backend.model_loader import ModelLoader
import numpy as np

loader = ModelLoader().load()

user_ids = [
    "AHZYFW2MMFYQGLTWTFDSA7QEZ3KQ",
    "AG4HVDRCR5J7ZNZPH7FSYYTE66HA",
    "AHJRJCJMK3XVV4BSPBRAHIYEODWA",
]

for user_id in user_ids:

    user_idx = loader.user_mapping[user_id]

    print("\n" + "=" * 75)
    print("USER:", user_id)
    print("=" * 75)

    for method in ["cosine", "adjusted_cosine"]:

        model = loader.models[method]

        user_row = model.user_item_matrix.getrow(user_idx)

        seen_items = user_row.indices
        ratings = user_row.data

        user_mean = (
            float(model.user_means[user_idx])
            if method == "adjusted_cosine"
            else float(np.mean(ratings.astype(np.float64)))
        )

        print(f"\n{method.upper()}")
        print("User mean:", round(user_mean, 4))
        print("Rating history:", ratings.tolist())

        print("\nRating distribution:")

        for rating in range(1, 6):
            print(
                f"{rating} stars:",
                int(np.sum(ratings == rating))
            )

        numerator = np.zeros(
            model.user_item_matrix.shape[1],
            dtype=np.float64
        )

        denominator = np.zeros(
            model.user_item_matrix.shape[1],
            dtype=np.float64
        )

        for rated_item, rating in zip(seen_items, ratings):

            neighbours = model.similarity_matrix.getrow(rated_item)

            numerator[neighbours.indices] += (
                neighbours.data * (float(rating) - user_mean)
            )

            denominator[neighbours.indices] += np.abs(
                neighbours.data
            )

        supported = denominator > 1e-12

        raw_predictions = (
            user_mean
            + numerator[supported] / denominator[supported]
        )

        clipped = np.clip(raw_predictions, 1, 5)

        print("\nAll candidate prediction statistics:")
        print("Supported candidates:", int(supported.sum()))
        print("Unique raw predictions:", len(np.unique(raw_predictions)))
        print("Predictions >= 4.9:", int(np.sum(raw_predictions >= 4.9)))
        print("Predictions >= 5:", int(np.sum(raw_predictions >= 5)))
        print("Predictions below 4:", int(np.sum(raw_predictions < 4)))
        print("Clipped score distribution:", np.unique(clipped, return_counts=True))

        print("\nTop 10 recommendations with support:")

        results = model.recommend(user_idx, n=10)

        for item_idx, score in results:

            print(
                f"Item: {item_idx} | "
                f"Prediction: {score:.4f} | "
                f"Similarity support: {denominator[item_idx]:.8f}"
            )
