
from backend.model_loader import ModelLoader
import numpy as np

loader = ModelLoader().load()

user_ids = [
    "AHZYFW2MMFYQGLTWTFDSA7QEZ3KQ",
    "AG4HVDRCR5J7ZNZPH7FSYYTE66HA",
    "AHJRJCJMK3XVV4BSPBRAHIYEODWA",
    "AE2252DKW4XJIZP5QPFMQVJBVRTA",
]

for user_id in user_ids:

    user_idx = loader.user_mapping[user_id]

    print("\n" + "=" * 70)
    print("USER:", user_id)
    print("USER INDEX:", user_idx)
    print("=" * 70)

    for method in ["cosine", "adjusted_cosine"]:

        results = loader.models[method].recommend(
            user_idx=user_idx,
            n=20
        )

        scores = [float(score) for _, score in results]

        print(f"\n{method.upper()}")
        print("Recommendations:", len(results))

        if not results:
            print("No recommendations available.")
            continue

        print("Minimum score:", min(scores))
        print("Maximum score:", max(scores))
        print("Unique scores:", len(set(scores)))
        print("Score distribution:", np.unique(scores, return_counts=True))

        print("\nTop 10 product indices:")

        for rank, (item_idx, score) in enumerate(results[:10], 1):
            print(
                f"{rank:2}. Product index: {item_idx} | "
                f"Predicted rating: {score:.4f}"
            )
