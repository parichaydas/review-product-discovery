"""
Evaluation module for Review-Based Product Discovery.

Compares BM25, Dense and Hybrid search using:
- Precision@5
- Recall@5
- Mean Reciprocal Rank (MRR@5)
"""

from statistics import mean

from qdrant_client import QdrantClient

from config import QDRANT_URL
from search import retrieve_reviews, rank_products


# Number of products evaluated in each result list.
TOP_K = 5

# Search modes to compare.
MODES = ["bm25", "dense", "hybrid"]


# Initial manually labelled evaluation benchmark.
TEST_CASES = [
    {
        "query": "noise cancelling for commute",
        "relevant": {"P01", "P03"},
    },
    {
        "query": "quiet air purifier for bedroom allergies",
        "relevant": {"P08"},
    },
    {
        "query": "comfortable shoes for sore feet",
        "relevant": {"P06", "P07"},
    },
    {
        "query": "HEPA filter",
        "relevant": {"P08"},
    },
    {
        "query": "plantar fasciitis",
        "relevant": {"P07"},
    },
]


def calculate_metrics(product_ids, relevant_ids):
    """Calculate product-level Precision@5, Recall@5 and MRR@5."""

    relevant_found = [
        pid for pid in product_ids
        if pid in relevant_ids
    ]

    precision = len(relevant_found) / TOP_K

    recall = len(relevant_found) / len(relevant_ids)

    first_relevant_rank = next(
        (
            rank
            for rank, pid in enumerate(product_ids, start=1)
            if pid in relevant_ids
        ),
        None
    )

    mrr = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return precision, recall, mrr


def main():
    client = QdrantClient(url=QDRANT_URL)

    if not client.collection_exists("product_reviews"):
        raise RuntimeError(
            "product_reviews collection was not found."
        )

    print("=" * 75)
    print("REVIEW-BASED PRODUCT DISCOVERY EVALUATION")
    print("=" * 75)

    print("Qdrant URL:", QDRANT_URL)
    print("Collection: product_reviews")
    print("Total reviews:", client.count(
        collection_name="product_reviews",
        exact=True
    ).count)

    all_results = {mode: [] for mode in MODES}

    for case in TEST_CASES:

        query = case["query"]
        relevant_ids = case["relevant"]

        print("\n" + "=" * 75)
        print("QUERY:", query)
        print("EXPECTED:", ", ".join(sorted(relevant_ids)))
        print("=" * 75)

        for mode in MODES:

            points = retrieve_reviews(
                client=client,
                query=query,
                mode=mode,
                limit=30,
            )

            ranked_products = rank_products(
                points,
                top_products=TOP_K,
                snippets=2,
            )

            product_ids = [
                pid for pid, data in ranked_products
            ]

            precision, recall, mrr = calculate_metrics(
                product_ids,
                relevant_ids,
            )

            all_results[mode].append(
                (precision, recall, mrr)
            )

            print(f"\nMode: {mode.upper()}")
            print("Top products:", product_ids)
            print(f"Precision@5: {precision:.3f}")
            print(f"Recall@5:    {recall:.3f}")
            print(f"MRR@5:       {mrr:.3f}")

    print("\n" + "=" * 75)
    print("FINAL AVERAGE PERFORMANCE")
    print("=" * 75)

    for mode in MODES:

        results = all_results[mode]

        avg_precision = mean(r[0] for r in results)
        avg_recall = mean(r[1] for r in results)
        avg_mrr = mean(r[2] for r in results)

        print(f"\n{mode.upper()}")
        print(f"Average Precision@5: {avg_precision:.3f}")
        print(f"Average Recall@5:    {avg_recall:.3f}")
        print(f"Average MRR@5:       {avg_mrr:.3f}")


if __name__ == "__main__":
    main()