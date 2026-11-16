
import axios from "axios";

const api = axios.create({
  baseURL: "http://127.0.0.1:8000",
});

export interface Recommendation {
  product_id: string;
  title: string | null;
  category: string | null;
  price: string | null;
  average_rating: number | null;
  rating_number: number | null;
  store: string | null;
  image_url: string | null;
  score: number;
}

export interface RecommendationResponse {
  user_id: string;
  method: string;
  recommendations: Recommendation[];
  total_recommendations: number;
}

export const getRecommendations = async (
  userId: string,
  method: string = "cosine",
  n: number = 10
): Promise<RecommendationResponse> => {
  const response = await api.get(
    `/recommend/${encodeURIComponent(userId)}`,
    {
      params: { method, n },
    }
  );

  return response.data;
};

// ------------------------------------
// EVALUATION API
// ------------------------------------

export interface EvaluationResult {
  method: string;
  precision_at_10: number;
  recall_at_10: number;
  f1_at_10: number;
  ndcg_at_10: number;
  user_recommendation_coverage: number;
  catalog_coverage: number;
  evaluation_time_seconds: number;
}

export interface EvaluationResponse {
  split: string;
  results: EvaluationResult[];
}

export const getEvaluation = async (
  split: "valid" | "test" = "test"
): Promise<EvaluationResponse> => {
  const response = await api.get("/evaluation", {
    params: { split },
  });

  return response.data;
};

export default api;
