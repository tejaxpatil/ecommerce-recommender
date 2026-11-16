
class RecommendationService:

    def __init__(self, model_loader):
        self.loader = model_loader

    def recommend(
        self,
        user_id: str,
        method: str = "cosine",
        n: int = 10,
    ):

        if method not in self.loader.models:
            raise ValueError(
                "Invalid method. Choose cosine, adjusted_cosine, or popularity."
            )

        user_idx = self.loader.user_mapping.get(user_id)

        if user_idx is None:
            raise ValueError(
                "User not found in the training dataset. "
                "This API currently supports known users only."
            )

        model = self.loader.models[method]

        results = model.recommend(
            user_idx=int(user_idx),
            n=n,
        )

        recommendations = []

        for result in results:
            if isinstance(result, tuple):
                item_idx, score = result

            else:
                item_idx = result

                if method == "popularity":
                    score = model.get_item_popularity(int(item_idx))
                else:
                    score = 0.0

            product_id = self.loader.reverse_item_mapping.get(
                int(item_idx)
            )

            if product_id is None:
                continue

            product = self.loader.product_metadata.get(
                product_id, {}
            )

            recommendations.append({
                "product_id": product_id,
                "title": product.get("title") or "Untitled Product",
                "category": product.get("category"),
                "price": product.get("price"),
                "average_rating": product.get("average_rating"),
                "rating_number": product.get("rating_number"),
                "store": product.get("store"),
                "image_url": product.get("image_url"),
                "score": round(float(score), 4),
            })

        return {
            "user_id": user_id,
            "method": method,
            "recommendations": recommendations,
            "total_recommendations": len(recommendations),
        }
