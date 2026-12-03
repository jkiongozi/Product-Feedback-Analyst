"""Regression tests for evidence counting, report validation and clustering edge cases.
All LLM steps and Qdrant calls are faked, so no API key or database is needed."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

import feedback_agent as fa


# ------------------------------------------------------------------ helpers / fakes

def rid(n):
    return "R%010x" % n


def review(n, topic, rating=1.0, helpful=0):
    return {"review_id": rid(n), "parent_asin": "A1", "rating": rating,
            "text": f"{topic} review number {n}", "helpful_vote": helpful, "sentiment": "negative"}


class FakeEmbedder:
    """Maps text to a vector by keyword, so 'leak' texts are close to each other."""
    def __init__(self, topics):
        rng = np.random.default_rng(0)
        self.centers = {t: rng.normal(size=16) for t in topics}

    def vec(self, text, noise=0.0, rng=None):
        v = np.zeros(16)
        for t, c in self.centers.items():
            if t in text.lower():
                v += c
        if not v.any():
            v = np.ones(16)
        if noise and rng is not None:
            v = v + noise * rng.normal(size=16)
        return v / np.linalg.norm(v)

    def encode(self, texts, normalize_embeddings=True):
        return np.array([self.vec(t) for t in texts])


class FakeTools(fa.ReviewTools):
    """ReviewTools with in-memory reviews instead of Qdrant."""
    def __init__(self, rows, embedder, extra=(), vectors=None):
        self.embedder = embedder
        self.rows = rows
        self.extra = list(extra)            # reviews only reachable through search_theme
        self.products = [{"asin": "A1", "title": "Test coffee maker", "reviews": len(rows)}]
        self.title_vectors = embedder.encode(["Test coffee maker"])
        rng = np.random.default_rng(1)
        self.vectors = vectors or {r["review_id"]: embedder.vec(r["text"], 0.15, rng) for r in rows}
        self.search_calls = []

    def load_reviews(self, asin, polarity="all", limit=3000, with_vectors=False):
        out = []
        for r in self.rows:
            row = dict(r)
            if with_vectors:
                row["_vector"] = self.vectors[r["review_id"]]
            out.append(row)
        return out

    def search_theme(self, asin, query, polarity="negative", limit=30, min_score=0.35):
        self.search_calls.append(query)
        word = query.split()[0].lower()
        return [dict(r) for r in self.extra if word in r["text"].lower()]


class Recorder:
    """A fake DSPy predictor: records every call and answers with fn(**kwargs)."""
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        return self.fn(**kw)


def topic_of(theme_name):
    return theme_name.split()[0].lower()


def default_name(**kw):
    first = json.loads(kw["reviews"])[0]["text"].split()[0]
    return NS(theme_name=f"{first} problems", description=f"Customers report {first}.",
              kind="weakness", search_queries=[f"{first} issue", f"{first} again"])


def verify_by_topic(**kw):
    topic = topic_of(kw["theme_name"])
    return NS(matching_ids=[c["review_id"] for c in json.loads(kw["candidates"]) if c["text"].startswith(topic)])


def good_report(**kw):
    ev = json.loads(kw["evidence"])
    parts = ["Summary of findings."]
    for t in ev["themes"]:
        parts.append(f"### {t['theme_name']} ({t['review_count']} reviews)\n"
                     + " ".join(f"[{i}]" for i in t["cite_ids"]))
    return NS(report="\n\n".join(parts))


def make_agent(tools, name=default_name, verify=verify_by_topic, write=good_report,
               focus="complaints", expand=None, dedupe=None):
    agent = fa.FeedbackAnalyst.__new__(fa.FeedbackAnalyst)   # skip the real LLM setup
    agent.tools = tools
    agent.parse = Recorder(lambda **kw: NS(product_query="coffee maker", focus=focus, plan="test plan"))
    agent.name_theme = Recorder(name)
    agent.verify = Recorder(verify)
    agent.expand = Recorder(expand or (lambda **kw: NS(new_queries=[f"{topic_of(kw['theme_name'])} more"])))
    agent.write = Recorder(write)
    agent.dedupe = Recorder(dedupe or (lambda **kw: NS(duplicate_groups=[])))
    return agent


def theme(name, ids, rows=None):
    t = fa.Theme(name=name, description="d")
    for i in ids:
        t.add(i, (rows or {}).get(i, {"rating": 1.0, "text": "x", "helpful_vote": 0}))
    return t


# ------------------------------------------------------------------ 1. evidence counting

def test_verify_dedupes_ids_and_rejects_ids_outside_the_batch(monkeypatch):
    monkeypatch.setattr(fa, "VERIFY_BATCH", 3)
    rows = [review(i, "leak") for i in range(6)]
    batches = []

    def verify(**kw):
        ids = [c["review_id"] for c in json.loads(kw["candidates"])]
        batches.append(ids)
        # duplicates, a bracketed ID, an invented ID, and an ID from the OTHER batch
        return NS(matching_ids=[ids[0], ids[0], f"[{ids[1]}]", rid(999), rid(5) if ids[0] == rid(0) else rid(0)])

    agent = make_agent(FakeTools(rows, FakeEmbedder(["leak"])), verify=verify)
    out = agent._verify(theme("leak problems", []), rows + [rows[0]])   # duplicate row too
    assert batches == [[rid(0), rid(1), rid(2)], [rid(3), rid(4), rid(5)]]
    assert out == [rid(0), rid(1), rid(3), rid(4)]
    assert len(out) == len(set(out))


def test_theme_add_counts_each_review_once():
    t = theme("leak problems", [rid(1), rid(1), rid(2)])
    assert t.add(rid(2), {}) is False
    assert t.count == 2 and t.review_ids == [rid(1), rid(2)]


def test_every_cluster_member_is_verified_before_counting(monkeypatch):
    monkeypatch.setattr(fa, "VERIFY_BATCH", 25)
    rows = [review(i, "leak") for i in range(40)] + [review(100 + i, "noise") for i in range(40)]

    def verify(**kw):   # accept only even-numbered reviews of the right topic
        topic = topic_of(kw["theme_name"])
        return NS(matching_ids=[c["review_id"] for c in json.loads(kw["candidates"])
                                if c["text"].startswith(topic) and int(c["review_id"][1:], 16) % 2 == 0])

    agent = make_agent(FakeTools(rows, FakeEmbedder(["leak", "noise"])), verify=verify)
    res = agent.run("Why do customers dislike it?", min_evidence=3)
    counts = {r["theme"]: r["reviews"] for r in res["themes"]}
    assert counts == {"leak problems": 20, "noise problems": 20}       # not 40: members past 25 were checked
    sent = [c["review_id"] for call in agent.verify.calls for c in json.loads(call["candidates"])]
    assert sorted(set(sent)) == sorted(r["review_id"] for r in rows)    # all 80 members were sent to verify
    assert all(len(json.loads(call["candidates"])) <= 25 for call in agent.verify.calls)


def test_thin_theme_is_expanded_by_search_and_loop_is_bounded(monkeypatch):
    monkeypatch.setattr(fa, "MAX_DIG_ROUNDS", 3)
    rows = [review(i, "leak") for i in range(30)] + [review(100 + i, "smell") for i in range(4)]
    extra = [review(200 + i, "smell") for i in range(6)] + [review(100, "smell")]   # one duplicate of a member
    tools = FakeTools(rows, FakeEmbedder(["leak", "smell"]), extra=extra)
    agent = make_agent(tools)
    res = agent.run("Why do customers dislike it?", min_evidence=8)
    smell = next(r for r in res["themes"] if r["theme"] == "smell problems")
    assert smell["reviews"] == 10 and smell["added_by_digging"] == 6     # 4 + 6 new, duplicate not re-counted
    assert any("Loop round 1" in t for t in res["trace"])
    assert res["check"]["passed"]

    # a theme that never finds more evidence stops after MAX_DIG_ROUNDS rounds
    rows2 = [review(i, "leak") for i in range(30)] + [review(100 + i, "smell") for i in range(5)]
    agent2 = make_agent(FakeTools(rows2, FakeEmbedder(["leak", "smell"])))
    res2 = agent2.run("Why do customers dislike it?", min_evidence=8)
    rounds = [t for t in res2["trace"] if t.startswith("Loop round")]
    assert len(rounds) == 3 and len(agent2.expand.calls) == 2           # rounds 2 and 3 ask for new phrases
    assert next(r for r in res2["themes"] if r["theme"] == "smell problems")["status"] == "low evidence"


def test_theme_with_fewer_than_three_verified_reviews_is_left_out_and_explained():
    rows = [review(i, "leak") for i in range(30)] + [review(100 + i, "smell") for i in range(6)]

    allowed_smell = {rid(100), rid(101)}

    def verify(**kw):   # only 2 smell reviews survive verification
        ok = verify_by_topic(**kw).matching_ids
        if topic_of(kw["theme_name"]) == "smell":
            ok = [i for i in ok if i in allowed_smell]
        return NS(matching_ids=ok)

    agent = make_agent(FakeTools(rows, FakeEmbedder(["leak", "smell"])), verify=verify)
    res = agent.run("Why do customers dislike it?", min_evidence=8)
    assert [r["theme"] for r in res["themes"]] == ["leak problems"]
    assert res["excluded"] == [{"theme": "smell problems", "verified_reviews": 2}]
    assert all(e["theme"] != "smell problems" for e in res["examples"])
    evidence = json.loads(agent.write.calls[0]["evidence"])
    assert evidence["left_out_for_insufficient_evidence"] == [{"theme_name": "smell problems", "verified_reviews": 2}]
    assert res["check"]["passed"]


# ------------------------------------------------------------------ 2. check_report

@pytest.fixture
def checker():
    return make_agent(FakeTools([], FakeEmbedder(["x"])))


@pytest.fixture
def two_themes():
    return [theme("Leaks water", [rid(1), rid(2), rid(3), rid(4)]),
            theme("Loud pump", [rid(11), rid(12), rid(13)])]


def ok_report():
    return ("Summary.\n\n### Leaks water (4 reviews)\nSee [R0000000001] [R0000000002] [R0000000003].\n\n"
            "### Loud pump (3 reviews)\nSee [R000000000b] [R000000000c] [R000000000d].\n\n"
            "### Recommendations\n- Fix the seal.")


def test_valid_report_passes(checker, two_themes):
    res = checker.check_report(ok_report(), two_themes)
    assert res["passed"], res["issues"]
    assert res["cited_ids"] == 6


def test_wrong_count_in_heading_fails(checker, two_themes):
    res = checker.check_report(ok_report().replace("Leaks water (4 reviews)", "Leaks water (5 reviews)"), two_themes)
    assert not res["passed"] and any("says 5 reviews" in i for i in res["issues"])
    # a count mentioned elsewhere in the heading is not accepted (the old check matched any number)
    res = checker.check_report(ok_report().replace("Leaks water (4 reviews)", "Leaks water (9 reviews, 4 reviews)"),
                               two_themes)
    assert not res["passed"]


def test_wrong_theme_name_and_missing_heading_fail(checker, two_themes):
    report = ok_report().replace("### Leaks water (4 reviews)", "### Water leaks (4 reviews)")
    res = checker.check_report(report, two_themes)
    assert any("Leaks water' needs its own heading" in i for i in res["issues"])
    assert any("not one of the verified themes" in i for i in res["issues"])


def test_name_inside_another_heading_does_not_count(checker, two_themes):
    # the old checker accepted any section that merely contained the theme name
    report = ok_report().replace("### Leaks water (4 reviews)", "### Leaks water and Loud pump (4 reviews)")
    assert not checker.check_report(report, two_themes)["passed"]


def test_duplicate_heading_fails(checker, two_themes):
    report = ok_report() + "\n\n### Loud pump (3 reviews)\n[R000000000b] [R000000000c] [R000000000d]"
    res = checker.check_report(report, two_themes)
    assert any("has 2 headings" in i for i in res["issues"])


def test_unknown_citation_fails(checker, two_themes):
    res = checker.check_report(ok_report().replace("[R0000000003]", "[R00000000ff]"), two_themes)
    assert not res["passed"]
    assert any("not verified evidence" in i for i in res["issues"])
    assert any("unknown review [R00000000ff]" in i for i in res["issues"])


def test_cross_theme_citation_fails(checker, two_themes):
    # a Loud pump ID cited under Leaks water does not count for Leaks water
    report = ok_report().replace("[R0000000003]", "[R000000000b]")
    res = checker.check_report(report, two_themes)
    assert any("belongs to another theme" in i for i in res["issues"])
    assert any("Leaks water' cites 2 distinct" in i for i in res["issues"])


def test_only_distinct_bracketed_citations_count(checker, two_themes):
    report = ok_report().replace("[R0000000002] [R0000000003]", "[R0000000001] R0000000002 R0000000003")
    res = checker.check_report(report, two_themes)
    assert any("Leaks water' cites 1 distinct" in i for i in res["issues"])


def test_left_out_theme_must_not_be_a_finding(checker, two_themes):
    left_out = [theme("Bad smell", [rid(21), rid(22)])]
    report = ok_report() + "\n\n### Bad smell (2 reviews)\nNo citations."
    res = checker.check_report(report, two_themes, left_out)
    assert any("insufficient evidence and must not be a finding" in i for i in res["issues"])


def test_rewrite_then_template_fallback_is_validated(checker):
    rows = [review(i, "leak", helpful=i) for i in range(30)]
    tools = FakeTools(rows, FakeEmbedder(["leak", "noise"]))
    drafts = iter([NS(report="### leak problems (999 reviews)\n[R0000000001]"),      # draft 1: wrong
                   NS(report="no headings at all")])                                 # draft 2: wrong
    agent = make_agent(tools, write=lambda **kw: next(drafts))
    t = theme("leak problems", [r["review_id"] for r in rows], {r["review_id"]: r for r in rows})
    excluded = [theme("Bad smell", [rid(500)])]
    summary = {"total": 30, "avg_rating": 1.0, "negative": 30, "mixed": 0, "positive": 0}
    trace = []
    report, check = agent._write_and_check("Q?", {"title": "P"}, summary, [t], excluded, trace.append)
    assert len(agent.write.calls) == 2
    assert "999 reviews" in agent.write.calls[1]["feedback"]          # the rewrite was told what failed
    assert check["used_template"] and check["passed"]
    assert "### leak problems (30 reviews)" in report
    assert "**Insufficient evidence:**" in report and "Bad smell" in report


# ------------------------------------------------------------------ 3. clustering edge case

def test_identical_embeddings_do_not_crash_and_report_insufficient_evidence():
    rows = [review(i, "same") for i in range(20)]
    emb = FakeEmbedder(["same"])
    same = emb.vec("same")
    tools = FakeTools(rows, emb, vectors={r["review_id"]: same.copy() for r in rows})
    clusters, pool = tools.cluster_complaints("A1", "negative")
    assert clusters == [] and len(pool) == 20

    res = make_agent(tools).run("Why do customers dislike it?")
    assert res["themes"] == []
    assert "Insufficient evidence" in res["report"]


# ------------------------------------------------------------------ 4. duplicate theme names

class OrthogonalEmbedder(FakeEmbedder):
    """Gives every distinct text its own unrelated vector, so only the word-order rule can merge names."""
    def encode(self, texts, normalize_embeddings=True):
        out = []
        for t in texts:
            v = np.random.default_rng(abs(hash(t)) % (2**32)).normal(size=16)
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def test_same_words_in_a_different_order_are_merged():
    agent = make_agent(FakeTools([], OrthogonalEmbedder(["x"])))
    a = theme("Easy to Install and Clean", [rid(1), rid(2), rid(3)])
    b = theme("Easy to Clean and Install", [rid(3), rid(4)])           # rid(3) in both: counted once
    c = theme("Strong suction cups", [rid(9), rid(10), rid(11)])
    for t in (a, b, c):
        t.kind = "strength"
    merged = agent._merge_duplicates([a, b, c], lambda msg: None)
    assert [t.name for t in merged] == ["Easy to Install and Clean", "Strong suction cups"]
    assert merged[0].count == 4


def test_strength_and_weakness_with_same_words_are_not_merged():
    agent = make_agent(FakeTools([], OrthogonalEmbedder(["x"])))
    a, b = theme("Easy to clean", [rid(1)]), theme("Clean easy to", [rid(2)])
    a.kind, b.kind = "strength", "weakness"
    assert len(agent._merge_duplicates([a, b], lambda msg: None)) == 2


def test_namer_is_told_which_names_are_taken():
    rows = [review(i, "leak") for i in range(30)] + [review(100 + i, "noise") for i in range(30)]
    agent = make_agent(FakeTools(rows, FakeEmbedder(["leak", "noise"])))
    agent.run("Why do customers dislike it?", min_evidence=3)
    others = [call["other_themes"] for call in agent.name_theme.calls]
    assert others[0] == "none" and others[1] in ("leak problems", "noise problems")


def test_word_forms_count_as_the_same_word():
    assert fa._name_words("Easy to Install and Clean") == fa._name_words("easy installation & cleaning")
    assert fa._name_words("Leaks water from base") == fa._name_words("Water leaking from the base")


def test_llm_duplicate_check_merges_differently_worded_themes():
    a = theme("Easy to Install and Clean", [rid(1), rid(2), rid(3), rid(4)])
    b = theme("Simple installation and cleaning", [rid(4), rid(5), rid(6)])     # different words: rules miss it
    c = theme("Strong suction to the counter", [rid(9), rid(10), rid(11)])
    for t in (a, b, c):
        t.kind = "strength"
    # the LLM answers with the duplicate group, plus junk that must be ignored
    agent = make_agent(FakeTools([], OrthogonalEmbedder(["x"])),
                       dedupe=lambda **kw: NS(duplicate_groups=[[1, 0], [2], [7, 8], ["x", 1]]))
    assert len(agent._merge_duplicates([a, b, c], lambda m: None)) == 3      # rules alone don't merge
    merged = agent._llm_dedupe([a, b, c], {"title": "Stove gap covers"}, lambda m: None)
    assert [t.name for t in merged] == ["Easy to Install and Clean", "Strong suction to the counter"]
    assert merged[0].count == 6                                              # rid(4) counted once
    sent = json.loads(agent.dedupe.calls[0]["themes"])
    assert [t["index"] for t in sent] == [0, 1, 2] and all("examples" in t for t in sent)


def test_llm_duplicate_check_never_merges_strength_into_weakness():
    a, b = theme("Easy to clean", [rid(1), rid(2), rid(3)]), theme("Hard to clean", [rid(4), rid(5), rid(6)])
    a.kind, b.kind = "strength", "weakness"
    agent = make_agent(FakeTools([], OrthogonalEmbedder(["x"])), dedupe=lambda **kw: NS(duplicate_groups=[[0, 1]]))
    assert len(agent._llm_dedupe([a, b], {"title": "P"}, lambda m: None)) == 2


def test_no_review_is_cited_under_two_themes_when_avoidable():
    shared = [rid(1), rid(2), rid(3)]
    rows = {i: {"rating": 5.0, "text": "x", "helpful_vote": 100} for i in shared}     # most helpful: both want them
    a = theme("Fits perfectly", shared + [rid(4), rid(5), rid(6)], rows)
    b = theme("Easy to wipe clean", shared + [rid(7), rid(8)], rows)
    fa.FeedbackAnalyst._assign_citations([a, b])
    assert len(set(a.cite_ids())) == 3 and len(set(b.cite_ids())) == 3
    assert not set(a.cite_ids()) & set(b.cite_ids())
    assert set(a.cite_ids()) <= set(a.review_ids) and set(b.cite_ids()) <= set(b.review_ids)


def test_end_to_end_duplicate_clusters_become_one_theme():
    rows = [review(i, "leak") for i in range(30)] + [review(100 + i, "noise") for i in range(30)]

    def name(**kw):   # the LLM gives both clusters overlapping names in a different order
        first = json.loads(kw["reviews"])[0]["text"].split()[0]
        title = "Leaks and noise" if first == "leak" else "Noise and leaks"
        return NS(theme_name=title, description="d", kind="weakness", search_queries=[first])

    def verify(**kw):
        return NS(matching_ids=[c["review_id"] for c in json.loads(kw["candidates"])])

    agent = make_agent(FakeTools(rows, FakeEmbedder(["leak", "noise"])), name=name, verify=verify)
    res = agent.run("Why do customers dislike it?", min_evidence=3)
    assert len(res["themes"]) == 1 and res["themes"][0]["reviews"] == 60
    assert any("Merged duplicate theme" in t for t in res["trace"])
