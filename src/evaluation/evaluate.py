import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender.popularity import PopularityRecommender
from src.recommender.item_based_cf import ItemBasedCF

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    ndcg_at_k
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = DATA_DIR / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

K = 10
RELEVANCE_THRESHOLD = 4.0


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data(split):

    print("\nLoading training matrix...")

    matrix = load_npz(
        DATA_DIR / "user_item_matrix.npz"
    ).tocsr()

    interactions = pd.read_csv(
        DATA_DIR / f"{split}_mapped.csv"
    )

    print("Training matrix:", matrix.shape)
    print("Evaluation split:", split)
    print("Evaluation interactions:", len(interactions))

    return matrix, interactions


# --------------------------------------------------
# PREPARE GROUND TRUTH
# --------------------------------------------------

def prepare_ground_truth(interactions):

    # Only interactions where both user and product
    # are known from training are eligible.
    warm = interactions[
        (interactions["user_idx"] >= 0)
        & (interactions["item_idx"] >= 0)
    ].copy()

    relevant = warm[
        warm["rating"] >= RELEVANCE_THRESHOLD
    ]

    ground_truth = (
        relevant.groupby("user_idx")["item_idx"]
        .apply(lambda values: set(values.astype(int)))
        .to_dict()
    )

    print("\nEvaluation eligibility")
    print("Total interactions:", len(interactions))
    print("Warm-start interactions:", len(warm))
    print("Relevant warm-start interactions:", len(relevant))
    print("Users evaluated:", len(ground_truth))

    return ground_truth, warm, relevant


# --------------------------------------------------
# LOAD RECOMMENDATION MODELS
# --------------------------------------------------

def load_models(matrix, n_neighbors, regularization):

    models = {}

    print("\nTraining popularity baseline...")

    popularity = PopularityRecommender()
    popularity.fit(matrix)

    models["Popularity"] = popularity

    print("Popularity baseline ready.")

    print("\nLoading Cosine model...")

    cosine = ItemBasedCF(
        similarity="cosine",
        n_neighbors=n_neighbors,
        min_common_users=2,
        regularization=regularization
    )

    cosine.user_item_matrix = matrix

    cosine.similarity_matrix = load_npz(
        MODEL_DIR / "cosine_model.npz"
    ).tocsr()

    cosine.user_means = np.load(
        MODEL_DIR / "user_means.npy"
    )

    cosine.n_users, cosine.n_items = matrix.shape
    cosine.is_fitted = True

    models["Cosine"] = cosine

    print("Cosine model loaded.")

    print("\nLoading Adjusted Cosine model...")

    adjusted = ItemBasedCF(
        similarity="adjusted_cosine",
        n_neighbors=n_neighbors,
        min_common_users=2,
        regularization=regularization
    )

    adjusted.user_item_matrix = matrix

    adjusted.similarity_matrix = load_npz(
        MODEL_DIR / "adjusted_cosine_model.npz"
    ).tocsr()

    adjusted.user_means = np.load(
        MODEL_DIR / "user_means.npy"
    )

    adjusted.n_users, adjusted.n_items = matrix.shape
    adjusted.is_fitted = True

    models["Adjusted Cosine"] = adjusted

    print("Adjusted Cosine model loaded.")

    return models


# --------------------------------------------------
# NORMALIZE RECOMMENDATION OUTPUT
# --------------------------------------------------

def get_recommendations(model, user_idx):

    results = model.recommend(
        user_idx=user_idx,
        n=K
    )

    if not results:
        return []

    # Popularity returns integer item indices.
    if isinstance(results[0], tuple):
        return [item_idx for item_idx, score in results]

    return results


# --------------------------------------------------
# EVALUATE ONE MODEL
# --------------------------------------------------

def evaluate_model(name, model, ground_truth, n_items):

    print(f"\nEvaluating: {name}")

    precisions = []
    recalls = []
    f1_scores = []
    ndcgs = []

    users_with_recommendations = 0
    recommended_catalog_items = set()

    start_time = time.perf_counter()

    for user_idx, relevant_items in ground_truth.items():

        recommendations = get_recommendations(
            model,
            int(user_idx)
        )

        if recommendations:
            users_with_recommendations += 1

        recommended_catalog_items.update(recommendations)

        precision = precision_at_k(
            recommendations,
            relevant_items,
            K
        )

        recall = recall_at_k(
            recommendations,
            relevant_items,
            K
        )

        f1 = f1_at_k(precision, recall)

        ndcg = ndcg_at_k(
            recommendations,
            relevant_items,
            K
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        ndcgs.append(ndcg)

    elapsed = time.perf_counter() - start_time

    user_count = len(ground_truth)

    result = {
        "method": name,
        "precision_at_10": float(np.mean(precisions)),
        "recall_at_10": float(np.mean(recalls)),
        "f1_at_10": float(np.mean(f1_scores)),
        "ndcg_at_10": float(np.mean(ndcgs)),
        "user_recommendation_coverage": (
            users_with_recommendations / user_count
            if user_count else 0.0
        ),
        "catalog_coverage": (
            len(recommended_catalog_items) / n_items
            if n_items else 0.0
        ),
        "evaluation_time_seconds": round(elapsed, 2)
    }

    return result


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main(split, n_neighbors, regularization):

    matrix, interactions = load_data(split)

    ground_truth, warm, relevant = prepare_ground_truth(
        interactions
    )

    if not ground_truth:
        raise RuntimeError(
            "No eligible users with relevant warm-start interactions."
        )

    models = load_models(
        matrix,
        n_neighbors,
        regularization
    )

    results = []

    for name, model in models.items():

        result = evaluate_model(
            name,
            model,
            ground_truth,
            matrix.shape[1]
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print(f"{split.upper()} EVALUATION RESULTS")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    output_path = REPORT_DIR / f"{split}_metrics.csv"

    results_df.to_csv(output_path, index=False)

    summary = {
        "split": split,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "k": K,
        "total_interactions": len(interactions),
        "warm_start_interactions": len(warm),
        "relevant_warm_start_interactions": len(relevant),
        "evaluated_users": len(ground_truth),
        "n_neighbors": n_neighbors,
        "results": results,
        "regularization": regularization,
    }

    json_path = REPORT_DIR / f"{split}_evaluation.json"

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\nReports saved:")
    print(output_path)
    print(json_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["valid", "test"],
        default="valid"
    )

    parser.add_argument(
        "--neighbors",
        type=int,
        choices=[10, 20, 50],
        default=50
    )

    parser.add_argument(
    "--regularization",
    type=float,
    default=0.0
    )

    args = parser.parse_args()

    main(
        args.split,
        args.neighbors,
        args.regularization
    )