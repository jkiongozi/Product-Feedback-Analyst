"""Regression tests for the per-product sampling in prepare_data.py."""
import random
from collections import Counter

import prepare_data as pdp


def rows_with(counts):
    """counts = {star: how many reviews}."""
    out, n = [], 0
    for star, k in counts.items():
        for _ in range(k):
            out.append({"review_id": f"R{n:010x}", "rating": float(star)})
            n += 1
    return out


def stars(sample):
    return Counter(int(r["rating"]) for r in sample)


def test_balanced_sample_fills_slots_left_by_a_short_rating_group():
    # only 10 two-star reviews: balanced wants 100 per star, so 90 slots must be filled from the rest
    rows = rows_with({1: 300, 2: 10, 3: 300, 4: 300, 5: 300})
    sample = pdp.sample_reviews(rows, 500, "balanced", random.Random(0))
    assert len(sample) == 500
    assert stars(sample)[2] == 10                                 # all of the short group is used
    assert len({r["review_id"] for r in sample}) == 500           # no review picked twice


def test_proportional_sample_is_exactly_the_requested_size():
    # rounding per star would give 499 or 501 without the fill/trim step
    rows = rows_with({1: 333, 2: 333, 3: 333, 4: 1, 5: 1})
    sample = pdp.sample_reviews(rows, 500, "proportional", random.Random(0))
    assert len(sample) == 500 and len({r["review_id"] for r in sample}) == 500
    assert set(stars(sample)) == {1, 2, 3, 4, 5}                  # every available rating is represented


def test_negative_mode_fills_when_high_ratings_run_out():
    rows = rows_with({1: 600, 5: 50})
    sample = pdp.sample_reviews(rows, 500, "negative", random.Random(0))
    assert len(sample) == 500 and stars(sample)[5] == 50


def test_small_product_keeps_every_review():
    rows = rows_with({1: 20, 5: 30})
    assert len(pdp.sample_reviews(rows, 500, "proportional", random.Random(0))) == 50


def test_demo_defaults_are_10_products_and_500_reviews(monkeypatch):
    import argparse
    seen = {}

    def fake_parse(self, *a, **kw):
        ns = argparse.Namespace(**{act.dest: act.default for act in self._actions if act.dest != "help"})
        seen.update(vars(ns))
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", fake_parse)
    try:
        pdp.main()
    except SystemExit:
        pass
    assert seen["top_products"] == 10 and seen["max_per_product"] == 500
