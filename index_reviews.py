"""
Step 2 of the Product Feedback Analyst pipeline.

For every review in data/appliances_sample.jsonl:
  1. scores sentiment with a pretrained Hugging Face model (run by PyTorch, batched, GPU if available)
  2. turns the review into an embedding (meaning vector) with a sentence-transformer model
  3. stores vector + review details in Qdrant so the agent can cluster and search by meaning

Qdrant must be running first (see RUN_STEPS.md):
    docker compose up -d qdrant

Then:
    python index_reviews.py
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from transformers import pipeline

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "reviews")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SENTIMENT_MODEL = os.getenv(
    "SENTIMENT_MODEL", "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)


def load_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_label(pred):
    """Map the model's POSITIVE/NEGATIVE + confidence to negative / mixed / positive."""
    if pred["score"] < 0.75:
        return "mixed", float(pred["score"])
    return ("negative" if pred["label"].upper().startswith("NEG") else "positive"), float(pred["score"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/appliances_sample.jsonl")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild the collection")
    args = parser.parse_args()

    rows = load_rows(args.input)
    print(f"Loaded {len(rows):,} reviews from {args.input}")

    device = 0 if torch.cuda.is_available() else -1
    print(f"PyTorch device: {'GPU' if device == 0 else 'CPU'}")

    sentiment = pipeline(
        "sentiment-analysis", model=SENTIMENT_MODEL, device=device,
        truncation=True, max_length=512,
    )
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if device == 0 else "cpu")
    # newer sentence-transformers renamed this method; support both
    dim_fn = getattr(embedder, "get_embedding_dimension", None) or embedder.get_sentence_embedding_dimension
    dim = dim_fn()

    client = QdrantClient(url=QDRANT_URL, timeout=60)
    try:
        client.get_collections()
    except Exception:
        raise SystemExit(f"Cannot reach Qdrant at {QDRANT_URL}. Open Docker Desktop, run "
                         "'docker compose up -d qdrant', then try again.")
    exists = client.collection_exists(COLLECTION)
    if exists and args.recreate:
        client.delete_collection(COLLECTION)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        for field in ("parent_asin", "sentiment", "review_id"):
            client.create_payload_index(COLLECTION, field_name=field, field_schema="keyword")
        client.create_payload_index(COLLECTION, field_name="rating", field_schema="float")
        print(f"Created Qdrant collection '{COLLECTION}' (dim={dim})")

    start = time.time()
    for b in range(0, len(rows), args.batch_size):
        batch = rows[b : b + args.batch_size]
        texts = [f"{r['title']}. {r['text']}" if r["title"] else r["text"] for r in batch]

        with torch.inference_mode():
            preds = sentiment(texts, batch_size=args.batch_size)
            vectors = embedder.encode(texts, batch_size=args.batch_size, normalize_embeddings=True)

        points = []
        for i, (r, p, v) in enumerate(zip(batch, preds, vectors)):
            label, conf = to_label(p)
            payload = dict(r)
            payload["sentiment"] = label
            payload["sentiment_score"] = conf
            points.append(PointStruct(id=b + i, vector=v.tolist(), payload=payload))
        client.upsert(collection_name=COLLECTION, points=points, wait=False)

        done = b + len(batch)
        if (b // args.batch_size) % 20 == 0 or done == len(rows):
            rate = done / max(time.time() - start, 1e-6)
            print(f"  {done:,}/{len(rows):,} indexed  ({rate:.0f} reviews/sec)")

    count = client.count(COLLECTION, exact=True).count
    print(f"\nDone. Qdrant collection '{COLLECTION}' now holds {count:,} reviews.")
    print("Open http://localhost:6333/dashboard to see it.")


if __name__ == "__main__":
    main()
