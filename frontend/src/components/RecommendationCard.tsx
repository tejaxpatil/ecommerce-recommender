
import { Package, Star, ExternalLink } from "lucide-react";
import type { Recommendation } from "../services/api";

interface Props {
  item: Recommendation;
  index: number;
  method: string;
}

export default function RecommendationCard({
  item,
  index,
  method,
}: Props) {
  const amazonUrl = `https://www.amazon.com/dp/${encodeURIComponent(
    item.product_id
  )}`;

  const isPopularity = method.toLowerCase().includes("popularity");

  return (
    <article className="product-card">
      <div className="product-visual real-product-visual">
        <span className="product-number">
          #{String(index + 1).padStart(2, "0")}
        </span>

        {item.image_url ? (
          <img
            src={item.image_url}
            alt={item.title ?? "Recommended product"}
            loading="lazy"
            onError={(event) => {
              event.currentTarget.style.display = "none";
            }}
          />
        ) : (
          <Package size={48} strokeWidth={1.2} />
        )}
      </div>

      <div className="product-info">
        <span className="product-label">
          {item.category || "VIDEO GAME"}
        </span>

        <h3 className="real-product-title">
          {item.title || item.product_id}
        </h3>

        <div className="product-meta">
          {item.price && (
            <strong className="product-price">
              {item.price}
            </strong>
          )}

          {item.average_rating != null && (
            <span className="product-rating">
              <Star size={13} fill="currentColor" />
              {item.average_rating.toFixed(1)}

              {item.rating_number != null && (
                <small>({item.rating_number})</small>
              )}
            </span>
          )}
        </div>

        <div className="score-row">
          <div>
            <span className="product-label">
              {isPopularity
                ? "TRAINING INTERACTIONS"
                : "PREDICTED RATING"}
            </span>

            <strong>
              {isPopularity
                ? Math.round(item.score).toLocaleString("en-US")
                : `${item.score.toFixed(4)} / 5`}
            </strong>
          </div>

          <a
            href={amazonUrl}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`View ${item.title} on Amazon`}
          >
            <ExternalLink size={18} />
          </a>
        </div>
      </div>
    </article>
  );
}
