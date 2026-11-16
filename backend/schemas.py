from pydantic import BaseModel
from typing import List


class RecommendationItem(BaseModel):
    product_id: str
    title: str | None = None
    category: str | None = None
    price: float | str | None = None
    average_rating: float | None = None
    rating_number: int | None = None
    store: str | None = None
    image_url: str | None = None
    score: float

class RecommendationResponse(BaseModel):
    user_id: str
    method: str
    recommendations: List[RecommendationItem]
    total_recommendations: int


class HealthResponse(BaseModel):
    status: str
    dataset: str
    total_users: int
    total_products: int
    total_interactions: int
    loaded_models: List[str]

class EvaluationResult(BaseModel):
    method: str
    precision_at_10: float
    recall_at_10: float
    f1_at_10: float
    ndcg_at_10: float
    user_recommendation_coverage: float
    catalog_coverage: float
    evaluation_time_seconds: float


class EvaluationResponse(BaseModel):
    split: str
    results: List[EvaluationResult]
    