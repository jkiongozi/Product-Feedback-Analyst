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


def sample_reviews(rows, max_n, mode, rng):
    """Pick up to max_n reviews for one product.

    proportional: each star rating keeps roughly its real share;
    balanced:     equal numbers per star rating;
    negative:     up to 60% from 1-3 star reviews first (the original behaviour).
    If a rating group runs short (or rounding leaves gaps), the unused slots are filled at random
    from the remaining reviews, so the sample is always min(max_n, available) reviews.
    """
    rows = [r for r in rows if r["rating"] in (1, 2, 3, 4, 5)]
    if len(rows) <= max_n:
        return list(rows)

    by_star = {star: [r for r in rows if r["rating"] == star] for star in range(1, 6)}
    if mode == "negative":
        low = [r for r in rows if r["rating"] <= 3]
        high = [r for r in rows if r["rating"] > 3]
        rng.shuffle(low)
        rng.shuffle(high)
        keep = low[: int(max_n * 0.6)]
        keep += high[: max_n - len(keep)]
    else:
        present = [s for s in range(1, 6) if by_star[s]]
        keep = []
        for star in present:
            group = by_star[star]
            if mode == "balanced":
                n = max_n // len(present)
            else:  # proportional
                n = max(1, round(len(group) / len(rows) * max_n))
            keep += rng.sample(group, min(n, len(group)))

    # Fill unused slots from the reviews not yet picked; trim if rounding overshot.
    chosen = {id(r) for r in keep}
    leftover = [r for r in rows if id(r) not in chosen]
    if len(keep) < max_n and leftover:
        keep += rng.sample(leftover, min(max_n - len(keep), len(leftover)))
    if len(keep) > max_n:
        rng.shuffle(keep)
        keep = keep[:max_n]
    rng.shuffle(keep)
    return keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="Appliances")
    parser.add_argument("--top-products", type=int, default=10)
    parser.add_argument("--max-per-product", type=int, default=500)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", choices=["proportional", "balanced", "negative"], default="proportional",
                        help="proportional: keep each product's real star mix (default); "
                             "balanced: equal numbers per star; negative: old behaviour, 60%% low-star first")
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

    # Cap per product, sampling across all five star ratings.
    rng = random.Random(args.seed)
    for asin in list(by_product):
        by_product[asin] = sample_reviews(by_product[asin], args.max_per_product, args.sampling, rng)

    print(f"Sampling: {args.sampling}")
    for asin in top:
        mix = " | ".join(f"{s}★ {sum(r['rating'] == s for r in by_product[asin])}" for s in range(1, 6))
        print(f"  {asin}: {len(by_product[asin])} reviews  ({mix})")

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
