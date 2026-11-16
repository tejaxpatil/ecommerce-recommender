
import type { Recommendation } from "../services/api";
import RecommendationCard from "./RecommendationCard";

interface Props {
  recommendations: Recommendation[];
  method: string;
}

export default function RecommendationGrid({
  recommendations,
  method,
}: Props) {
  if (recommendations.length === 0) {
    return (
      <div className="empty-state">
        No recommendations available for this user.
      </div>
    );
  }

  return (
    <div className="product-grid">
      {recommendations.map((item, index) => (
        <RecommendationCard
          key={item.product_id}
          item={item}
          index={index}
          method={method}
        />
      ))}
    </div>
  );
}
