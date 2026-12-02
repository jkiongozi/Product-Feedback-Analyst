"""
Quick look at the review data.

    python view_data.py                      # summary of the working sample (or the preview file)
    python view_data.py --product B09YC8YCV6 # show reviews for one product
    python view_data.py --csv                # export the working sample to CSV for Excel
"""

import argparse
from pathlib import Path

import pandas as pd

SAMPLE = Path("data/appliances_sample.jsonl")
PREVIEW = Path("sample_data/appliances_preview.csv")


def load():
    if SAMPLE.exists():
        print(f"Reading {SAMPLE}\n")
        return pd.read_json(SAMPLE, lines=True)
    print(f"{SAMPLE} not found (run prepare_data.py). Showing the 100-row preview in {PREVIEW}\n")
    return pd.read_csv(PREVIEW)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", help="parent_asin of one product")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--csv", action="store_true", help="export the sample to data/appliances_sample.csv")
    args = parser.parse_args()

    pd.set_option("display.max_colwidth", 100)
    pd.set_option("display.width", 200)
    df = load()

    if args.csv:
        out = Path("data/appliances_sample.csv")
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"Saved {len(df):,} rows to {out} (open it in Excel)")
        return

    if args.product:
        sub = df[df["parent_asin"] == args.product]
        print(f"{sub['product_title'].iloc[0] if len(sub) else args.product}: {len(sub)} reviews\n")
        show = sub[["review_id", "rating", "helpful_vote", "text"]].head(args.rows).copy()
        show["text"] = show["text"].str[:100]
        print(show.to_string(index=False))
        return

    print(f"Reviews: {len(df):,} | Products: {df['parent_asin'].nunique()} | Avg rating: {df['rating'].mean():.2f}\n")
    print("Rating distribution:")
    print(df["rating"].value_counts().sort_index().to_string(), "\n")
    summary = (df.groupby(["parent_asin", "product_title"])
                 .agg(reviews=("rating", "size"), avg_rating=("rating", "mean"),
                      low_star=("rating", lambda r: int((r <= 2).sum())))
                 .reset_index().sort_values("reviews", ascending=False))
    summary["avg_rating"] = summary["avg_rating"].round(2)
    summary["product_title"] = summary["product_title"].str[:60]
    print(summary.to_string(index=False), "\n")
    print(f"First {args.rows} reviews:")
    show = df[["review_id", "parent_asin", "rating", "text"]].head(args.rows).copy()
    show["text"] = show["text"].str[:100]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
