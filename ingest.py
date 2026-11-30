"""Create the collection (dense vector + BM25 full-text index) and load reviews."""
import csv
from pathlib import Path

from qdrant_client import QdrantClient, models

from config import COLLECTION, DENSE_DIM, DENSE_VECTOR_NAME, QDRANT_URL, TEXT_FIELD
from embedder import embed

DATA = Path(__file__).parent / "data" / "reviews.csv"


def main() -> None:
    client = QdrantClient(url=QDRANT_URL)

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    # 1) Dense vectors for semantic similarity.
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=DENSE_DIM, distance=models.Distance.COSINE
            )
        },
    )

    # 2) Full-text index with BM25 scoring (new in Qdrant 1.20).
    #    The tokenizer must be set explicitly for BM25 indexes.
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name=TEXT_FIELD,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
        ),
    )

    # 3) Load reviews.
    with DATA.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    vectors = embed([r["review_text"] for r in rows])
    points = [
        models.PointStruct(
            id=int(r["review_id"]),
            vector={DENSE_VECTOR_NAME: vec},
            payload={
                "product_id": r["product_id"],
                "product_name": r["product_name"],
                "category": r["category"],
                "rating": int(r["rating"]),
                TEXT_FIELD: r["review_text"],
            },
        )
        for r, vec in zip(rows, vectors)
    ]
    client.upsert(collection_name=COLLECTION, points=points, wait=True)
    print(f"Indexed {len(points)} reviews into '{COLLECTION}'.")


if __name__ == "__main__":
    main()
