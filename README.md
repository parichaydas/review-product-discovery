# Review-Based Product Discovery

A small demo: find products by searching what customers say in their reviews, using
**Qdrant 1.20.2 + BM25 + dense vector search**.

- **Dense**: `all-MiniLM-L6-v2` (384-d, via FastEmbed) captures meaning ("quiet" ~ "whisper quiet").
- **BM25**: Qdrant 1.20 scores directly on a full-text payload index (no sparse vectors to generate) and catches exact terms ("HEPA", "plantar fasciitis").
- **Fusion**: both branches run as `prefetch` queries and are fused server-side with RRF.
- **Discovery**: review hits are rolled up into a ranked list of products with supporting snippets.

## Run

```bash
docker compose up -d                 # Qdrant v1.20.2 on :6333
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # first run downloads the embedding model (~90 MB)

python ingest.py                     # creates collection + BM25 index, loads 36 sample reviews
python search.py "quiet air purifier for bedroom allergies"
python search.py "noise cancelling for commute" --mode bm25
python search.py "comfortable shoes for sore feet" --mode dense --min-rating 4
```

Modes: `hybrid` (default), `bm25`, `dense`. Compare them on the same query to see what each branch contributes.

## Files

| File | Purpose |
|---|---|
| `docker-compose.yml` | Qdrant 1.20.2 |
| `ingest.py` | Collection, BM25 full-text index, upsert |
| `search.py` | BM25 / dense / hybrid retrieval + product roll-up |
| `embedder.py`, `config.py` | Embedding wrapper and settings |
| `data/reviews.csv` | 36 synthetic reviews, 12 products |

## Notes

- Requires `qdrant-client>=1.20.0` and a 1.20+ server (the `text` query / BM25 scoring on full-text indexes is new in 1.20).
- BM25 indexes need an explicit tokenizer (set to `word` in `ingest.py`).
- Swap in your own data by replacing `data/reviews.csv` (same columns).
