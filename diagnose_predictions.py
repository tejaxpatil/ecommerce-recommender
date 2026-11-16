
import numpy as np
from backend.model_loader import ModelLoader

USER_ID = "AE2252DKW4XJIZP5QPFMQVJBVRTA"

print("Loading recommendation models...")

loader = ModelLoader().load()
user_idx = loader.user_mapping[USER_ID]

for method in ["cosine", "adjusted_cosine"]:

    model = loader.models[method]

    print("\n" + "=" * 70)
    print(f"{method.upper()} - RAW PREDICTION DIAGNOSTIC")
    print("=" * 70)

    # Get the user's training interactions.
    user_row = model.user_item_matrix.getrow(user_idx)

    seen_items = user_row.indices
    seen_ratings = user_row.data

    if len(seen_items) == 0:
        print("User has no training interactions.")
        continue

    user_mean = float(model.user_means[user_idx])

    # Calculate deviations from the user's mean rating.
    rating_deviations = seen_ratings - user_mean

    # Calculate similarity contributions.
    similarities = model.similarity_matrix[seen_items]

    weighted_scores = np.asarray(
        similarities.T @ rating_deviations
    ).ravel()

    similarity_support = np.asarray(
        abs(similarities).sum(axis=0)
    ).ravel()

    # Exclude previously rated products and unsupported candidates.
    valid = similarity_support > 1e-12
    valid[seen_items] = False

    candidate_indices = np.flatnonzero(valid)

    if len(candidate_indices) == 0:
        print("No supported candidates.")
        continue

    # Calculate predictions BEFORE clipping.
    raw_predictions = (
    user_mean
    + weighted_scores[candidate_indices]
    / (similarity_support[candidate_indices]
        + model.regularization)
    )

    # Calculate what the current implementation displays.
    clipped_predictions = np.clip(
        raw_predictions,
        1.0,
        5.0
    )

    print(f"User index: {user_idx}")
    print(f"Training interactions: {len(seen_items)}")
    print(f"User mean rating: {user_mean:.6f}")
    print(f"Regularization: {model.regularization}")
    print(f"Supported candidates: {len(candidate_indices):,}")

    print("\nRAW PREDICTION STATISTICS")
    print("-" * 45)

    print(f"Minimum: {raw_predictions.min():.8f}")
    print(f"Maximum: {raw_predictions.max():.8f}")
    print(f"Mean: {raw_predictions.mean():.8f}")
    print(f"Median: {np.median(raw_predictions):.8f}")

    for percentile in [25, 50, 75, 90, 95, 99]:
        value = np.percentile(raw_predictions, percentile)
        print(f"{percentile}th percentile: {value:.8f}")

    print("\nCLIPPING ANALYSIS")
    print("-" * 45)

    above_five = int(np.sum(raw_predictions > 5.0))
    below_one = int(np.sum(raw_predictions < 1.0))
    within_range = int(
        np.sum(
            (raw_predictions >= 1.0)
            & (raw_predictions <= 5.0)
        )
    )
    clipped_to_five = int(np.sum(clipped_predictions == 5.0))

    total = len(raw_predictions)

    print(f"Raw predictions above 5: {above_five:,} ({above_five / total:.2%})")
    print(f"Raw predictions below 1: {below_one:,} ({below_one / total:.2%})")
    print(f"Raw predictions within range: {within_range:,} ({within_range / total:.2%})")
    print(f"Displayed scores equal to 5: {clipped_to_five:,} ({clipped_to_five / total:.2%})")
    print(f"Unique raw scores: {len(np.unique(raw_predictions)):,}")
    print(f"Unique clipped scores: {len(np.unique(clipped_predictions)):,}")

    # Show the highest raw predictions.
    raw_order = np.argsort(-raw_predictions)[:10]

    print("\nTOP 10 BY RAW PREDICTION")
    print("-" * 70)

    for rank, position in enumerate(raw_order, start=1):
        item_idx = int(candidate_indices[position])

        print(
            f"#{rank:02d} | "
            f"Item: {item_idx} | "
            f"Raw: {raw_predictions[position]:.8f} | "
            f"Clipped: {clipped_predictions[position]:.4f} | "
            f"Support: {similarity_support[item_idx]:.6f}"
        )

    # Compare with the existing recommendation ranking.
    current_results = model.recommend(
        user_idx=user_idx,
        n=10
    )

    print("\nCURRENT RECOMMENDATION OUTPUT")
    print("-" * 70)

    for rank, (item_idx, score) in enumerate(current_results, start=1):
        print(
            f"#{rank:02d} | "
            f"Item: {item_idx} | "
            f"Displayed score: {score:.8f}"
        )

print("\nDiagnostic completed.")
