import json
import numpy as np

from scipy.sparse import load_npz

from backend.config import (
    USER_MAPPING_PATH,
    ITEM_MAPPING_PATH,
    METADATA_PATH,
    MATRIX_PATH,
    COSINE_MODEL_PATH,
    ADJUSTED_COSINE_MODEL_PATH,
    USER_MEANS_PATH,
    PRODUCT_METADATA_PATH,
)

from src.recommender.item_based_cf import ItemBasedCF
from src.recommender.popularity import PopularityRecommender


class ModelLoader:

    def __init__(self):
        self.matrix = None

        self.user_mapping = {}
        self.item_mapping = {}

        self.reverse_user_mapping = {}
        self.reverse_item_mapping = {}

        self.metadata = {}

        self.models = {}

        self.product_metadata = {}

    def load(self):

        print("Loading recommendation system...")

        # Load mappings.
        with open(USER_MAPPING_PATH, "r", encoding="utf-8") as f:
            self.user_mapping = json.load(f)

        with open(ITEM_MAPPING_PATH, "r", encoding="utf-8") as f:
            self.item_mapping = json.load(f)

        self.reverse_user_mapping = {
            index: user_id
            for user_id, index in self.user_mapping.items()
        }

        self.reverse_item_mapping = {
            index: item_id
            for item_id, index in self.item_mapping.items()
        }

        # Load dataset metadata.
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        # Load product information.
        with open(PRODUCT_METADATA_PATH, "r", encoding="utf-8") as f:
            self.product_metadata = json.load(f)

        print("Product metadata loaded:", len(self.product_metadata))

        # Load sparse user-item matrix.
        self.matrix = load_npz(MATRIX_PATH).tocsr()

        # Load Cosine model.
        cosine = ItemBasedCF(
            similarity="cosine",
            n_neighbors=50,
            min_common_users=2,
            regularization=1.0
        )

        cosine.user_item_matrix = self.matrix
        cosine.similarity_matrix = load_npz(
            COSINE_MODEL_PATH
        ).tocsr()
        
        cosine.user_means = np.load(USER_MEANS_PATH)
        cosine.n_users, cosine.n_items = self.matrix.shape
        cosine.is_fitted = True

        self.models["cosine"] = cosine

        # Load Adjusted Cosine model.
        adjusted = ItemBasedCF(
            similarity="adjusted_cosine",
            n_neighbors=50,
            min_common_users=2,
            regularization=1.0
        )

        adjusted.user_item_matrix = self.matrix
        adjusted.similarity_matrix = load_npz(
            ADJUSTED_COSINE_MODEL_PATH
        ).tocsr()

        adjusted.user_means = np.load(USER_MEANS_PATH)
        adjusted.n_users, adjusted.n_items = self.matrix.shape
        adjusted.is_fitted = True

        adjusted.user_means = np.load(USER_MEANS_PATH)

        self.models["adjusted_cosine"] = adjusted

        # Train popularity baseline from existing matrix.
        popularity = PopularityRecommender()
        popularity.fit(self.matrix)

        self.models["popularity"] = popularity

        print("Recommendation system loaded successfully.")

        return self
