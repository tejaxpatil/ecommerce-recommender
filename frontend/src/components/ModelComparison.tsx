import { useState } from "react";
import "./ModelComparison.css";
import {
  GitCompareArrows,
  LoaderCircle,
  AlertCircle,
  Star,
  ExternalLink,
  Package,
} from "lucide-react";

import {
  getRecommendations,
  type RecommendationResponse,
} from "../services/api";

interface Props {
  userId: string;
  count: number;
}

const models = [
  {
    key: "cosine",
    title: "Cosine Similarity",
    description: "Item-based collaborative filtering",
    scoreLabel: "Predicted rating",
  },
  {
    key: "adjusted_cosine",
    title: "Adjusted Cosine",
    description: "User-rating adjusted similarity",
    scoreLabel: "Predicted rating",
  },
  {
    key: "popularity",
    title: "Popularity Based",
    description: "Most frequently interacted products",
    scoreLabel: "Training interactions",
  },
] as const;

export default function ModelComparison({ userId, count }: Props) {
  const [results, setResults] = useState<
    Record<string, RecommendationResponse>
  >({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const compareModels = async () => {
    if (!userId.trim()) {
      setError("Enter a dataset user ID in Recommendation Explorer first.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setResults({});

      const responses = await Promise.all(
        models.map((model) =>
          getRecommendations(userId.trim(), model.key, count)
        )
      );

      const comparison: Record<string, RecommendationResponse> = {};

      models.forEach((model, index) => {
        comparison[model.key] = responses[index];
      });

      setResults(comparison);
    } catch {
      setError(
        "Unable to compare all models. Check that the recommendation API is running."
      );
      setResults({});
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="comparison-section">
      <div className="comparison-heading">
        <div>
          <span className="eyebrow">
            <GitCompareArrows size={15} /> ALGORITHM EXPERIMENT
          </span>
          <h2>Compare Recommendation Models</h2>
          <p>
            Compare the products returned by all three algorithms
            for the same dataset user.
          </p>
        </div>

        <button
          className="compare-button"
          onClick={compareModels}
          disabled={loading}
        >
          {loading ? (
            <LoaderCircle className="comparison-spin" size={18} />
          ) : (
            <GitCompareArrows size={18} />
          )}
          {loading ? "Comparing..." : "Compare Models"}
        </button>
      </div>

      {error && (
        <div className="comparison-error">
          <AlertCircle size={17} />
          {error}
        </div>
      )}

      {Object.keys(results).length === 3 && (
        <div className="comparison-caption">
          <span>USER: {userId}</span>
          <span>{count} PRODUCTS PER MODEL</span>
        </div>
      )}

      <div className="comparison-grid">
        {models.map((model) => {
          const response = results[model.key];

          return (
            <article className="comparison-column" key={model.key}>
              <div className="comparison-column-heading">
                <div>
                  <h3>{model.title}</h3>
                  <p>{model.description}</p>
                </div>
                <span className="comparison-count">
                  {response
                    ? response.total_recommendations
                    : "—"}
                </span>
              </div>

              {!response ? (
                <div className="comparison-placeholder">
                  <Package size={27} />
                  <span>Run comparison to view results</span>
                </div>
              ) : response.recommendations.length === 0 ? (
                <div className="comparison-placeholder">
                  No recommendations available.
                </div>
              ) : (
                <div className="comparison-products">
                  {response.recommendations.map((item, index) => (
                    <div
                      className="comparison-product"
                      key={item.product_id}
                    >
                      <span className="comparison-rank">
                        #{index + 1}
                      </span>

                      <div className="comparison-image">
                        {item.image_url ? (
                          <img
                            src={item.image_url}
                            alt={item.title ?? item.product_id}
                            loading="lazy"
                            onError={(event) => {
                              event.currentTarget.style.display = "none";
                            }}
                          />
                        ) : (
                          <Package size={25} />
                        )}
                      </div>

                      <div className="comparison-product-info">
                        <h4>{item.title || item.product_id}</h4>
                        <span>{item.product_id}</span>

                        <div className="comparison-product-bottom">
                          {item.price != null && (
                            <strong>{item.price}</strong>
                          )}

                          {item.average_rating != null && (
                            <small>
                              <Star
                                size={11}
                                fill="currentColor"
                              />
                              {item.average_rating.toFixed(1)}
                            </small>
                          )}
                        </div>

                        <div className="comparison-score">
                          <span>{model.scoreLabel}</span>
                          <strong>
                            {model.key === "popularity"
                              ? Math.round(item.score).toLocaleString("en-US")
                              : item.score.toFixed(4)}
                          </strong>
                        </div>
                      </div>

                      <a
                        href={`https://www.amazon.com/dp/${encodeURIComponent(item.product_id)}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label={`View ${item.title} on Amazon`}
                        className="comparison-link"
                      >
                        <ExternalLink size={14} />
                      </a>
                    </div>
                  ))}
                </div>
              )}
            </article>
          );
        })}
      </div>

      <p className="comparison-note">
        Popularity scores are not predicted ratings. Product ordering
        and scores are generated independently by each recommendation method.
      </p>
    </section>
  );
}
