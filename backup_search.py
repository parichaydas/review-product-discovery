"""Review-based product discovery: BM25 + dense retrieval fused with RRF inside Qdrant.

Usage:
    python search.py "quiet air purifier for bedroom allergies"
    python search.py "noise cancelling for commute" --mode bm25
    python search.py "comfortable shoes for sore feet" --mode dense --min-rating 4
"""
import argparse
from collections import defaultdict

from qdrant_client import QdrantClient, models

from config import COLLECTION, DENSE_VECTOR_NAME, QDRANT_URL, TEXT_FIELD
from embedder import embed


def retrieve_reviews(
    client: QdrantClient,
    query: str,
    mode: str = "hybrid",
    limit: int = 30,
    min_rating: int | None = None,
):
    flt = None
    if min_rating:
        flt = models.Filter(
            must=[models.FieldCondition(key="rating", range=models.Range(gte=min_rating))]
        )

    # BM25 branch: ranks directly on the full-text index (Qdrant 1.20 `text` query).
    bm25_query = models.TextQuery(text=query)
    dense_vec = embed([query])[0]

    if mode == "bm25":
        return client.query_points(
            COLLECTION, query=bm25_query, using=TEXT_FIELD,
            query_filter=flt, limit=limit, with_payload=True,
        ).points

    if mode == "dense":
        return client.query_points(
            COLLECTION, query=dense_vec, using=DENSE_VECTOR_NAME,
            query_filter=flt, limit=limit, with_payload=True,
        ).points

    # Hybrid: two prefetches, fused server-side with Reciprocal Rank Fusion.
    return client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(
                query=dense_vec, using=DENSE_VECTOR_NAME, filter=flt, limit=limit
            ),
            models.Prefetch(
                query=bm25_query, using=TEXT_FIELD, filter=flt, limit=limit
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points


def rank_products(points, top_products: int = 5, snippets: int = 2):
    """Roll review-level hits up to products (sum of fused scores = more evidence)."""
    by_product = defaultdict(lambda: {"score": 0.0, "hits": []})
    for p in points:
        d = by_product[p.payload["product_id"]]
        d["score"] += p.score
        d["name"] = p.payload["product_name"]
        d["category"] = p.payload["category"]
        d["hits"].append((p.score, p.payload["rating"], p.payload[TEXT_FIELD]))
    ranked = sorted(by_product.items(), key=lambda kv: kv[1]["score"], reverse=True)
    out = []
    for pid, d in ranked[:top_products]:
        d["hits"].sort(reverse=True)
        d["hits"] = d["hits"][:snippets]
        out.append((pid, d))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    ap.add_argument("--min-rating", type=int, default=None)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    client = QdrantClient(url=QDRANT_URL)
    points = retrieve_reviews(client, args.query, args.mode, min_rating=args.min_rating)
    results = rank_products(points, top_products=args.top)

    print(f'\nQuery: "{args.query}"  [{args.mode}]\n')
    for i, (pid, d) in enumerate(results, 1):
        print(f"{i}. {d['name']} ({pid}) - {d['category']}  score={d['score']:.3f}")
        for score, rating, text in d["hits"]:
            print(f"     {rating}* \"{text}\"")
    if not results:
        print("No matches.")


if __name__ == "__main__":
    main()
