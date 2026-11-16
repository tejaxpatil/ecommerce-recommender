from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = DATA_DIR / "models"

USER_MAPPING_PATH = DATA_DIR / "user_mapping.json"
ITEM_MAPPING_PATH = DATA_DIR / "item_mapping.json"
METADATA_PATH = DATA_DIR / "metadata.json"

MATRIX_PATH = DATA_DIR / "user_item_matrix.npz"

COSINE_MODEL_PATH = MODEL_DIR / "cosine_model.npz"
ADJUSTED_COSINE_MODEL_PATH = MODEL_DIR / "adjusted_cosine_model.npz"
USER_MEANS_PATH = MODEL_DIR / "user_means.npy"

DEFAULT_RECOMMENDATION_COUNT = 10
DEFAULT_SIMILARITY = "cosine"
VALID_METRICS_PATH = PROJECT_ROOT / "reports" / "valid_metrics.csv"
TEST_METRICS_PATH = PROJECT_ROOT / "reports" / "test_metrics.csv"
PRODUCT_METADATA_PATH = DATA_DIR / "product_metadata.json"