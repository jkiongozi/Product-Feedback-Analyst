"""
Step 1 of the Product Feedback Analyst pipeline.

Reads the large Amazon Reviews 2023 file for ONE category (default: Appliances)
line by line, keeps the most-reviewed products, and writes a small working file:

    data/appliances_sample.jsonl

Each row gets a stable review_id (e.g. R3f9a1c02b7) that the agent cites in reports.

Run from the project folder:
    python prepare_data.py
    python prepare_data.py --top-products 40 --max-per-product 1500
"""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")


def make_review_id(review):
    """Stable short ID built from user, product and time, so it never changes between runs."""
    key = f"{review.get('user_id', '')}|{review.get('parent_asin', '')}|{review.get('timestamp', '')}"
    return "R" + hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def find_file(stem):
    """Accept either data/<stem>.jsonl or data/<stem>.jsonl.gz."""
    for p in (DATA_DIR / f"{stem}.jsonl", DATA_DIR / f"{stem}.jsonl.gz"):
        if p.exists():
            return p
    return DATA_DIR / f"{stem}.jsonl"


def iter_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="Appliances")
    parser.add_argument("--top-products", type=int, default=30)
    parser.add_argument("--max-per-product", type=int, default=1000)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reviews_path = find_file(args.category)
    meta_path = find_file(f"meta_{args.category}")
    out_path = DATA_DIR / f"{args.category.lower()}_sample.jsonl"

    if not reviews_path.exists():
        raise SystemExit(f"Cannot find {reviews_path}. Put the review file in the data folder.")

    # Pass 1: count reviews per product
    print(f"Pass 1/2: counting reviews per product in {reviews_path} ...")
    counts = Counter()
    for i, r in enumerate(iter_jsonl(reviews_path), 1):
        counts[r.get("parent_asin")] += 1
        if i % 500_000 == 0:
            print(f"  {i:,} reviews scanned")
    top = [asin for asin, _ in counts.most_common(args.top_products) if asin]
    top_set = set(top)
    print(f"  kept top {len(top)} products (review counts {counts[top[0]]:,} down to {counts[top[-1]]:,})")

    # Pass 2: collect reviews for the selected products
    print("Pass 2/2: collecting reviews for those products ...")
    by_product = {asin: [] for asin in top}
    for r in iter_jsonl(reviews_path):
        asin = r.get("parent_asin")
        if asin not in top_set:
            continue
        text = (r.get("text") or "").replace("<br />", " ").strip()
        if len(text.split()) < args.min_words:
            continue
        by_product[asin].append({
            "review_id": make_review_id(r),
            "parent_asin": asin,
            "rating": float(r.get("rating") or 0),
            "title": (r.get("title") or "").strip(),
            "text": text,
            "helpful_vote": int(r.get("helpful_vote") or 0),
            "verified_purchase": bool(r.get("verified_purchase")),
            "timestamp": int(r.get("timestamp") or 0),
        })

    # Cap per product. Keep the full spread of star ratings by sampling randomly,
    # but always keep low-star reviews first since complaints are what we analyze.
    rng = random.Random(args.seed)
    for asin, rows in by_product.items():
        if len(rows) > args.max_per_product:
            low = [x for x in rows if x["rating"] <= 3]
            high = [x for x in rows if x["rating"] > 3]
            rng.shuffle(low)
            rng.shuffle(high)
            keep_low = low[: int(args.max_per_product * 0.6)]
            keep = keep_low + high[: args.max_per_product - len(keep_low)]
            by_product[asin] = keep

    # Product titles from the metadata file (optional but strongly recommended)
    titles = {}
    if meta_path.exists():
        print(f"Reading product titles from {meta_path} ...")
        for m in iter_jsonl(meta_path):
            asin = m.get("parent_asin")
            if asin in top_set:
                titles[asin] = (m.get("title") or "").strip()
                if len(titles) == len(top_set):
                    break
    else:
        print(f"NOTE: {meta_path} not found, so products will be labelled by ID only.")
        print("      Download meta_Appliances.jsonl into the data folder for real product names.")

    # Write output, removing duplicate IDs
    seen = set()
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for asin in top:
            name = titles.get(asin) or f"Product {asin}"
            for row in by_product[asin]:
                if row["review_id"] in seen:
                    continue
                seen.add(row["review_id"])
                row["product_title"] = name
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1

    print(f"\nDone. Wrote {n:,} reviews for {len(top)} products to {out_path}")
    print("Products included:")
    for asin in top:
        print(f"  {asin}  {len(by_product[asin]):>5} reviews  {titles.get(asin, '')[:70]}")


if __name__ == "__main__":
    main()
