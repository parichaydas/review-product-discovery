
"""Review-based product discovery:
BM25 + dense + hybrid search with product-level ranking.
"""

import argparse
from collections import defaultdict

from qdrant_client import QdrantClient, models

from config import (
    COLLECTION,
    DENSE_VECTOR_NAME,
    QDRANT_URL,
    TEXT_FIELD,
)

from embedder import embed


def retrieve_reviews(
    client: QdrantClient,
    query: str,
    mode: str = "hybrid",
    limit: int = 30,
    min_rating: int | None = None,
    category: str | None = None,
):
    """Retrieve reviews using BM25, dense or hybrid search."""

    conditions = []

    if min_rating is not None:
        if not 1 <= min_rating <= 5:
            raise ValueError("min_rating must be between 1 and 5")

        conditions.append(
            models.FieldCondition(
                key="rating",
                range=models.Range(gte=min_rating),
            )
        )

    if category:
        conditions.append(
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value=category),
            )
        )

    flt = (
        models.Filter(must=conditions)
        if conditions
        else None
    )

    bm25_query = models.TextQuery(text=query)
    dense_vec = embed([query])[0]

    if mode == "bm25":
        return client.query_points(
            COLLECTION,
            query=bm25_query,
            using=TEXT_FIELD,
            query_filter=flt,
            limit=limit,
            with_payload=True,
        ).points

    if mode == "dense":
        return client.query_points(
            COLLECTION,
            query=dense_vec,
            using=DENSE_VECTOR_NAME,
            query_filter=flt,
            limit=limit,
            with_payload=True,
        ).points

    if mode == "hybrid":
        return client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    filter=flt,
                    limit=limit,
                ),
                models.Prefetch(
                    query=bm25_query,
                    using=TEXT_FIELD,
                    filter=flt,
                    limit=limit,
                ),
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),
            limit=limit,
            with_payload=True,
        ).points

    raise ValueError(f"Unsupported search mode: {mode}")


def rank_products(
    points,
    top_products: int = 5,
    snippets: int = 2,
    aggregation: str = "sum",
):
    """Aggregate review scores into product-level rankings."""

    if aggregation not in ("sum", "max"):
        raise ValueError("aggregation must be 'sum' or 'max'")

    by_product = defaultdict(
        lambda: {"scores": [], "hits": []}
    )

    for point in points:

        payload = point.payload
        pid = payload["product_id"]

        product = by_product[pid]

        product["name"] = payload["product_name"]
        product["category"] = payload["category"]

        product["scores"].append(float(point.score))

        product["hits"].append(
            (
                float(point.score),
                payload["rating"],
                payload[TEXT_FIELD],
            )
        )

    ranked = []

    for pid, product in by_product.items():

        scores = product["scores"]

        if aggregation == "sum":
            product["score"] = sum(scores)

        else:
            product["score"] = max(scores)

        product["evidence_count"] = len(product["hits"])

        product["hits"].sort(
            key=lambda item: item[0],
            reverse=True,
        )

        product["hits"] = product["hits"][:snippets]

        ranked.append((pid, product))

    ranked.sort(
        key=lambda item: item[1]["score"],
        reverse=True,
    )

    return ranked[:top_products]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("query")

    parser.add_argument(
        "--mode",
        choices=["hybrid", "bm25", "dense"],
        default="hybrid",
    )

    parser.add_argument(
        "--min-rating",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--category",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Minimum individual review score; tune separately per mode.",
    )

    parser.add_argument(
        "--aggregation",
        choices=["sum", "max"],
        default="sum",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.top < 1:
        parser.error("--top must be at least 1")

    if args.min_rating is not None and not 1 <= args.min_rating <= 5:
        parser.error("--min-rating must be between 1 and 5")

    if args.min_score is not None and args.min_score < 0:
        parser.error("--min-score cannot be negative")

    client = QdrantClient(url=QDRANT_URL)

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Collection '{COLLECTION}' was not found."
        )

    points = retrieve_reviews(
        client=client,
        query=args.query,
        mode=args.mode,
        min_rating=args.min_rating,
        category=args.category,
    )

    # Apply optional threshold to individual review scores.
    if args.min_score is not None:
        points = [
            point
            for point in points
            if point.score >= args.min_score
        ]

    results = rank_products(
        points,
        top_products=args.top,
        snippets=2,
        aggregation=args.aggregation,
    )

    print(f'\nQuery: "{args.query}" [{args.mode}]')
    print("Aggregation:", args.aggregation)

    if args.category:
        print("Category filter:", args.category)

    if args.min_rating is not None:
        print("Minimum rating:", args.min_rating)

    if args.min_score is not None:
        print("Minimum review score:", args.min_score)

    print()

    for index, (pid, product) in enumerate(results, 1):

        print(
            f"{index}. {product['name']} ({pid}) - "
            f"{product['category']} "
            f"score={product['score']:.3f} "
            f"evidence={product['evidence_count']}"
        )

        for score, rating, text in product["hits"]:
            print(f'     {rating}* "{text}"')

    if not results:
        print("No relevant products found.")


if __name__ == "__main__":
    main()
