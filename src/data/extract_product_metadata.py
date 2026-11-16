
import gzip
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "meta_Video_Games.jsonl.gz"
MAPPING_FILE = PROJECT_ROOT / "data" / "processed" / "item_mapping.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "product_metadata.json"


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found: {RAW_FILE}")

    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        item_mapping = json.load(f)

    required_ids = set(item_mapping.keys())
    product_metadata = {}

    print(f"Products to match: {len(required_ids)}")
    print("Scanning compressed metadata...")

    with gzip.open(RAW_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            product = json.loads(line)
            parent_asin = product.get("parent_asin")

            if parent_asin not in required_ids:
                continue

            images = product.get("images") or []

            main_image = next(
                (
                    img for img in images
                    if img.get("variant") == "MAIN"
                ),
                images[0] if images else {}
            )

            image_url = (
                main_image.get("hi_res")
                or main_image.get("large")
                or main_image.get("thumb")
            )

            product_metadata[parent_asin] = {
                "product_id": parent_asin,
                "title": product.get("title"),
                "category": product.get("main_category"),
                "price": product.get("price"),
                "average_rating": product.get("average_rating"),
                "rating_number": product.get("rating_number"),
                "store": product.get("store"),
                "image_url": image_url,
            }

            if len(product_metadata) % 2000 == 0:
                print(f"Matched: {len(product_metadata)}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(product_metadata, f, indent=2, ensure_ascii=False)

    print("\nMetadata extraction completed.")
    print("Matched products:", len(product_metadata))
    print("Products without metadata:", len(required_ids - set(product_metadata)))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
