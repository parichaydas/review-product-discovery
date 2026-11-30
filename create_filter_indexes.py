import os

from qdrant_client import QdrantClient, models

from config import COLLECTION, QDRANT_URL


def main():
    client = QdrantClient(url=QDRANT_URL)

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Collection '{COLLECTION}' does not exist."
        )

    existing_schema = (
        client.get_collection(COLLECTION).payload_schema or {}
    )

    indexes = [
        ("category", models.PayloadSchemaType.KEYWORD),
        ("rating", models.PayloadSchemaType.INTEGER),
    ]

    for field_name, field_type in indexes:

        if field_name in existing_schema:
            print(f"Index already exists: {field_name}")
            continue

        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field_name,
            field_schema=field_type,
            wait=True,
        )

        print(f"Created payload index: {field_name}")

    info = client.get_collection(COLLECTION)

    print("\nFinal payload schema:")
    for name, schema in info.payload_schema.items():
        print(name, ":", schema)

    print("\nPAYLOAD INDEX SETUP: SUCCESS")


if __name__ == "__main__":
    main()