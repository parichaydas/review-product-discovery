"""Shared settings for the Review-Based Product Discovery demo."""
import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6335")
COLLECTION = os.getenv("QDRANT_COLLECTION", "product_reviews")

# Dense model (384-d), runs locally through FastEmbed (ONNX, no GPU needed).
DENSE_MODEL = os.getenv("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DENSE_DIM = 384
DENSE_VECTOR_NAME = "dense"

# Payload field that holds the review text. Qdrant 1.20 builds a BM25
# full-text index on this field, so no sparse vectors need to be generated.
TEXT_FIELD = "review_text"
