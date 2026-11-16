import pandas as pd
from backend.config import (
    VALID_METRICS_PATH,
    TEST_METRICS_PATH,
)
from backend.schemas import EvaluationResponse

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import ModelLoader
from backend.schemas import (
    RecommendationResponse,
    HealthResponse,
)
from backend.services.recommendation_service import (
    RecommendationService,
)

model_loader = None
recommendation_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_loader, recommendation_service

    model_loader = ModelLoader().load()
    recommendation_service = RecommendationService(model_loader)

    yield

    model_loader = None
    recommendation_service = None


app = FastAPI(
    title="E-Commerce Recommendation API",
    description=(
        "Personalized product recommendations using "
        "Item-Based Collaborative Filtering."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "E-Commerce Recommendation API is running."
    }


@app.get("/health", response_model=HealthResponse)
def health():

    if model_loader is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation models are not loaded.",
        )

    return {
        "status": "healthy",
        "dataset": model_loader.metadata["dataset"],
        "total_users": model_loader.metadata["n_users"],
        "total_products": model_loader.metadata["n_items"],
        "total_interactions": model_loader.metadata["n_interactions"],
        "loaded_models": list(model_loader.models.keys()),
    }


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
)
def recommend(
    user_id: str,
    method: str = Query(
        default="cosine",
        pattern="^(cosine|adjusted_cosine|popularity)$",
    ),
    n: int = Query(default=10, ge=1, le=50),
):

    if recommendation_service is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation service is unavailable.",
        )

    try:
        return recommendation_service.recommend(
            user_id=user_id,
            method=method,
            n=n,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        )

@app.get("/evaluation", response_model=EvaluationResponse)
def get_evaluation(
    split: str = Query(default="test", pattern="^(valid|test)$")
):

    file_path = (
        TEST_METRICS_PATH
        if split == "test"
        else VALID_METRICS_PATH
    )

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{split} evaluation results not found."
        )

    try:
        results_df = pd.read_csv(file_path)

        results = results_df.to_dict(orient="records")

        return {
            "split": split,
            "results": results,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to load evaluation results: {error}"
        )