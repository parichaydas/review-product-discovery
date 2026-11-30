"""Thin wrapper around the dense embedding model (kept separate so it is easy to swap)."""
from functools import lru_cache

from config import DENSE_MODEL


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=DENSE_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _model().embed(texts)]
