"""
Product Feedback Analyst agent.

Answers product-team questions like "Why do customers dislike this ice maker?"

  TOOLS  (class ReviewTools)
    find_product        - match the product named in the question (embedding search over titles)
    load_reviews        - pull a product's reviews from Qdrant
    sentiment_summary   - counts of model-scored sentiment (scores were made by the
                          Hugging Face model in index_reviews.py)
    cluster_complaints  - group negative reviews into themes by meaning (Qdrant vectors + KMeans)
    search_theme        - semantic search in Qdrant for more reviews about one theme

  PLANNER (DSPy)
    reads the question, names each theme, plans follow-up searches, verifies evidence,
    and writes the report.

  LOOP
    any theme with fewer than MIN_EVIDENCE reviews is "thin": the agent writes new search
    queries, fetches more reviews, has DSPy verify which ones really match, and repeats
    (up to MAX_DIG_ROUNDS).

  CHECK
    every theme must show its review count and cited review IDs, and the report may only
    cite IDs the agent actually collected. If the check fails, the report is rewritten;
    if it still fails, a safe template report is used.
"""

import json
import os
import re
from dataclasses import dataclass, field

import dspy
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "reviews")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Which LLM DSPy uses. Any LiteLLM model string works, for example:
#   openai/gpt-4o-mini              (paid, needs OPENAI_API_KEY)  <- default
#   groq/llama-3.3-70b-versatile    (free tier, needs GROQ_API_KEY from console.groq.com)
#   gemini/gemini-2.0-flash         (free tier, needs GEMINI_API_KEY from aistudio.google.com)
#   ollama_chat/llama3.1            (free, runs locally with Ollama, no key)
LLM_MODEL = os.getenv("LLM_MODEL") or f"openai/{os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}"

MIN_EVIDENCE = int(os.getenv("MIN_EVIDENCE", "8"))
MAX_DIG_ROUNDS = int(os.getenv("MAX_DIG_ROUNDS", "3"))
MAX_THEMES = int(os.getenv("MAX_THEMES", "6"))
CITES_PER_THEME = 3

REVIEW_ID_RE = re.compile(r"R[0-9a-f]{10}")


# ============================================================
# 1. TOOLS
# ============================================================

class ReviewTools:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, timeout=60)
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.products = self._load_catalog()
        titles = [p["title"] for p in self.products]
        self.title_vectors = (
            self.embedder.encode(titles, normalize_embeddings=True) if titles else np.zeros((0, 384))
        )

    # ---------- catalog ----------
    def _load_catalog(self):
        """One entry per product: asin, title, review count."""
        seen = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                COLLECTION, limit=2000, offset=offset,
                with_payload=["parent_asin", "product_title"], with_vectors=False,
            )
            for p in points:
                asin = p.payload["parent_asin"]
                if asin not in seen:
                    seen[asin] = {"asin": asin, "title": p.payload.get("product_title", asin), "reviews": 0}
                seen[asin]["reviews"] += 1
            if offset is None:
                break
        return sorted(seen.values(), key=lambda x: -x["reviews"])

    def product_by_asin(self, asin):
        return next((p for p in self.products if p["asin"] == asin), None)

    # ---------- tool: find_product ----------
    def find_product(self, query, top_k=3):
        if not self.products:
            return []
        q = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.title_vectors @ q
        order = np.argsort(-scores)[:top_k]
        return [dict(self.products[i], match_score=round(float(scores[i]), 3)) for i in order]

    # ---------- filters ----------
    @staticmethod
    def _filter(asin, polarity):
        must = [FieldCondition(key="parent_asin", match=MatchValue(value=asin))]
        if polarity == "negative":
            # model said negative, OR the customer gave 1-2 stars
            should = [
                FieldCondition(key="sentiment", match=MatchValue(value="negative")),
                FieldCondition(key="rating", range=Range(lte=2)),
            ]
            return Filter(must=must, should=should)
        if polarity == "positive":
            must.append(FieldCondition(key="sentiment", match=MatchValue(value="positive")))
            must.append(FieldCondition(key="rating", range=Range(gte=4)))
        return Filter(must=must)

    # ---------- tool: load_reviews ----------
    def load_reviews(self, asin, polarity="all", limit=3000, with_vectors=False):
        rows, offset = [], None
        while len(rows) < limit:
            points, offset = self.client.scroll(
                COLLECTION, scroll_filter=self._filter(asin, polarity),
                limit=min(1000, limit - len(rows)), offset=offset,
                with_payload=True, with_vectors=with_vectors,
            )
            for p in points:
                row = dict(p.payload)
                if with_vectors:
                    row["_vector"] = np.asarray(p.vector, dtype=np.float32)
                rows.append(row)
            if offset is None:
                break
        return rows

    # ---------- tool: sentiment_summary ----------
    def sentiment_summary(self, asin):
        rows = self.load_reviews(asin, "all")
        counts = {"negative": 0, "mixed": 0, "positive": 0}
        for r in rows:
            counts[r.get("sentiment", "mixed")] = counts.get(r.get("sentiment", "mixed"), 0) + 1
        avg = float(np.mean([r["rating"] for r in rows])) if rows else 0.0
        return {"total": len(rows), "avg_rating": round(avg, 2), **counts}

    # ---------- tool: cluster_complaints ----------
    def cluster_complaints(self, asin, polarity="negative", max_k=MAX_THEMES, examples=8):
        rows = self.load_reviews(asin, polarity, with_vectors=True)
        if len(rows) < 6:
            return [], rows
        X = np.vstack([r["_vector"] for r in rows])

        # choose number of themes with silhouette score
        best_k, best_score = 2, -1
        for k in range(2, min(max_k, len(rows) // 3) + 1):
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
            s = silhouette_score(X, labels)
            if s > best_score:
                best_k, best_score = k, s
        km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)

        clusters = []
        for c in range(best_k):
            idx = np.where(km.labels_ == c)[0]
            dist = np.linalg.norm(X[idx] - km.cluster_centers_[c], axis=1)
            ordered = idx[np.argsort(dist)]
            clusters.append({
                "cluster_id": c,
                "review_ids": [rows[i]["review_id"] for i in ordered],
                "examples": [rows[i] for i in ordered[:examples]],
            })
        clusters.sort(key=lambda c: -len(c["review_ids"]))
        return clusters, rows

    # ---------- tool: search_theme ----------
    def search_theme(self, asin, query, polarity="negative", limit=30, min_score=0.35):
        vec = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        res = self.client.query_points(
            COLLECTION, query=vec, query_filter=self._filter(asin, polarity),
            limit=limit, score_threshold=min_score, with_payload=True,
        )
        return [dict(p.payload, _score=round(p.score, 3)) for p in res.points]


# ============================================================
# 2. DSPy SIGNATURES (the planning / reasoning steps)
# ============================================================

class ParseQuestion(dspy.Signature):
    """Read a product-team question about customer reviews and plan the analysis.
    Identify which product it is about and whether it asks about complaints, praise, or both."""
    question: str = dspy.InputField()
    product_query: str = dspy.OutputField(desc="short product description to look up, e.g. 'countertop ice maker'")
    focus: str = dspy.OutputField(desc="one of: complaints, praise, overall")
    plan: str = dspy.OutputField(desc="2-4 short steps describing how you will answer")


class NameTheme(dspy.Signature):
    """Given customer reviews that were grouped together by meaning, name the shared theme.
    Name a specific issue (e.g. 'Leaks water from the base'), not a vague label."""
    product: str = dspy.InputField()
    reviews: str = dspy.InputField(desc="JSON list of {review_id, rating, text}")
    theme_name: str = dspy.OutputField(desc="3-7 word theme name")
    description: str = dspy.OutputField(desc="one sentence explaining the issue")
    search_queries: list[str] = dspy.OutputField(desc="3 short phrases a customer might write about this theme")


class VerifyEvidence(dspy.Signature):
    """Decide which candidate reviews genuinely talk about the theme. Be strict."""
    theme_name: str = dspy.InputField()
    description: str = dspy.InputField()
    candidates: str = dspy.InputField(desc="JSON list of {review_id, text}")
    matching_ids: list[str] = dspy.OutputField(desc="review_ids that clearly discuss this theme")


class ExpandQueries(dspy.Signature):
    """A theme has too little evidence. Suggest new, different search phrases to find more reviews about it."""
    theme_name: str = dspy.InputField()
    description: str = dspy.InputField()
    queries_tried: list[str] = dspy.InputField()
    new_queries: list[str] = dspy.OutputField(desc="3 new phrases, different wording from those tried")


class WriteReport(dspy.Signature):
    """Write a concise markdown report for a product team answering their question.
    Rules:
    - One '### ' section per theme, in the order given. The heading must be exactly
      '### <theme_name> (<review_count> reviews)'.
    - Under each theme, explain the issue and cite at least 3 review IDs from that theme's
      'cite_ids', written in square brackets like [R1a2b3c4d5e].
    - Only cite review IDs that appear in the evidence. Never invent IDs.
    - Mark themes with status 'low evidence' as tentative.
    - Start with a 2-3 sentence summary and end with 2-4 recommended actions."""
    question: str = dspy.InputField()
    product: str = dspy.InputField()
    sentiment_summary: str = dspy.InputField()
    evidence: str = dspy.InputField(desc="JSON list of themes with counts, cite_ids and example texts")
    feedback: str = dspy.InputField(desc="problems found in a previous draft, or 'none'")
    report: str = dspy.OutputField(desc="markdown report")


# ============================================================
# 3. THE AGENT
# ============================================================

@dataclass
class Theme:
    name: str
    description: str
    review_ids: list = field(default_factory=list)
    reviews: dict = field(default_factory=dict)          # review_id -> row
    queries_tried: list = field(default_factory=list)
    search_queries: list = field(default_factory=list)
    added_by_digging: int = 0
    status: str = "ok"

    @property
    def count(self):
        return len(self.review_ids)

    def cite_ids(self, n=CITES_PER_THEME):
        # most helpful-voted first, so cited examples are the most credible ones
        ranked = sorted(self.review_ids, key=lambda i: -self.reviews[i].get("helpful_vote", 0))
        return ranked[:n]


def _short(text, n=350):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "..."


def _reviews_json(rows, n=350):
    return json.dumps(
        [{"review_id": r["review_id"], "rating": r.get("rating"), "text": _short(r.get("text"), n)} for r in rows],
        ensure_ascii=False,
    )


def make_llm():
    """The single place the agent connects to an LLM (all DSPy steps go through it)."""
    provider = LLM_MODEL.split("/")[0]
    kwargs = {"temperature": 0.2, "max_tokens": 3000}
    key_env = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider)
    if key_env and not os.getenv(key_env):
        raise RuntimeError(f"{key_env} is not set. Add it to your .env file (LLM_MODEL={LLM_MODEL}).")
    if provider.startswith("ollama"):
        kwargs["api_base"] = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    return dspy.LM(LLM_MODEL, **kwargs)


class FeedbackAnalyst:
    def __init__(self, tools=None):
        dspy.configure(lm=make_llm())
        self.tools = tools or ReviewTools()
        self.parse = dspy.ChainOfThought(ParseQuestion)
        self.name_theme = dspy.Predict(NameTheme)
        self.verify = dspy.Predict(VerifyEvidence)
        self.expand = dspy.Predict(ExpandQueries)
        self.write = dspy.ChainOfThought(WriteReport)

    # ---------------- main entry ----------------
    def run(self, question, asin=None, min_evidence=MIN_EVIDENCE, log=None):
        trace = []

        def step(msg):
            trace.append(msg)
            if log:
                log(msg)

        # PLAN
        plan = self.parse(question=question)
        focus = plan.focus.strip().lower()
        polarity = "positive" if focus.startswith("praise") else "negative"
        step(f"**Plan:** {plan.plan}")
        step(f"Focus: {focus} -> analysing {polarity} reviews")

        # TOOL: find_product
        if asin:
            product = self.tools.product_by_asin(asin)
            step(f"Tool `find_product`: product chosen by user -> {product['title'][:80]}")
        else:
            matches = self.tools.find_product(plan.product_query)
            if not matches:
                raise RuntimeError("No products are indexed. Run index_reviews.py first.")
            product = matches[0]
            step(f"Tool `find_product`('{plan.product_query}') -> {product['title'][:80]} "
                 f"(match {product['match_score']})")
        asin = product["asin"]

        # TOOL: sentiment_summary
        summary = self.tools.sentiment_summary(asin)
        step(f"Tool `sentiment_summary` -> {summary}")

        # TOOL: cluster_complaints
        clusters, pool = self.tools.cluster_complaints(asin, polarity)
        step(f"Tool `cluster_complaints` -> {len(pool)} {polarity} reviews grouped into {len(clusters)} clusters")
        if not clusters:
            return self._empty_result(question, product, summary, trace)

        # DSPy names each theme; DSPy verifies cluster members near the centre
        themes = []
        for c in clusters:
            named = self.name_theme(product=product["title"], reviews=_reviews_json(c["examples"]))
            t = Theme(name=named.theme_name.strip(), description=named.description.strip(),
                      search_queries=list(named.search_queries or []))
            pool_by_id = {r["review_id"]: r for r in pool}
            verified = self._verify(t, [pool_by_id[i] for i in c["review_ids"][:25]])
            # keep verified reviews near the centre, plus the rest of the cluster beyond the first 25
            keep = verified + [i for i in c["review_ids"][25:]]
            for i in keep:
                t.review_ids.append(i)
                t.reviews[i] = pool_by_id[i]
            themes.append(t)
            step(f"Theme '{t.name}': cluster of {len(c['review_ids'])}, "
                 f"{len(verified)}/{min(25, len(c['review_ids']))} centre reviews verified -> {t.count} reviews")

        themes = self._merge_duplicates(themes, step)

        # LOOP: dig deeper into thin themes
        for rnd in range(1, MAX_DIG_ROUNDS + 1):
            thin = [t for t in themes if t.count < min_evidence]
            if not thin:
                step(f"Loop round {rnd}: no thin themes, stop digging")
                break
            step(f"Loop round {rnd}: {len(thin)} thin theme(s) (< {min_evidence} reviews): "
                 + ", ".join(f"'{t.name}' ({t.count})" for t in thin))
            for t in thin:
                if rnd == 1:
                    queries = t.search_queries[:3] or [t.name]
                else:
                    queries = list(self.expand(theme_name=t.name, description=t.description,
                                               queries_tried=t.queries_tried).new_queries or [])[:3]
                candidates = {}
                for q in queries:
                    t.queries_tried.append(q)
                    for r in self.tools.search_theme(asin, q, polarity):
                        if r["review_id"] not in t.reviews:
                            candidates[r["review_id"]] = r
                cand = list(candidates.values())[:30]
                new_ids = self._verify(t, cand) if cand else []
                for i in new_ids:
                    t.review_ids.append(i)
                    t.reviews[i] = candidates[i]
                t.added_by_digging += len(new_ids)
                step(f"  Tool `search_theme` for '{t.name}' with {queries} -> {len(cand)} candidates, "
                     f"{len(new_ids)} verified, now {t.count} reviews")

        for t in themes:
            if t.count < min_evidence:
                t.status = "low evidence"
        themes = [t for t in themes if t.count >= 2]
        themes.sort(key=lambda t: -t.count)

        # REPORT + CHECK
        report, check = self._write_and_check(question, product, summary, themes, step)
        return self._result(question, product, summary, themes, report, check, trace, polarity, len(pool))

    # ---------------- helpers ----------------
    def _verify(self, theme, rows):
        if not rows:
            return []
        out = self.verify(theme_name=theme.name, description=theme.description,
                          candidates=_reviews_json(rows, 300))
        valid = {r["review_id"] for r in rows}
        return [i for i in (out.matching_ids or []) if i in valid]

    def _merge_duplicates(self, themes, step):
        """Merge themes whose names mean the same thing (embedding similarity > 0.85)."""
        if len(themes) < 2:
            return themes
        vecs = self.tools.embedder.encode([t.name + ". " + t.description for t in themes],
                                          normalize_embeddings=True)
        merged, used = [], set()
        for i, t in enumerate(themes):
            if i in used:
                continue
            for j in range(i + 1, len(themes)):
                if j not in used and float(vecs[i] @ vecs[j]) > 0.85:
                    for rid in themes[j].review_ids:
                        if rid not in t.reviews:
                            t.review_ids.append(rid)
                            t.reviews[rid] = themes[j].reviews[rid]
                    t.search_queries += themes[j].search_queries
                    used.add(j)
                    step(f"Merged duplicate theme '{themes[j].name}' into '{t.name}'")
            merged.append(t)
        return merged

    def _evidence(self, themes):
        return [{
            "theme_name": t.name,
            "description": t.description,
            "review_count": t.count,
            "status": t.status,
            "cite_ids": t.cite_ids(),
            "examples": [{"review_id": i, "rating": t.reviews[i].get("rating"),
                          "text": _short(t.reviews[i].get("text"), 300)} for i in t.cite_ids()],
        } for t in themes]

    def check_report(self, report, themes):
        """The CHECK: every theme shows its count and cited IDs; no unknown IDs."""
        issues = []
        known = {i for t in themes for i in t.review_ids}
        cited = set(REVIEW_ID_RE.findall(report))
        unknown = sorted(cited - known)
        if unknown:
            issues.append(f"Report cites review IDs that are not in the evidence: {unknown}")
        sections = re.split(r"\n(?=### )", report)
        for t in themes:
            sec = next((s for s in sections if s.startswith("### ") and t.name.lower() in s.lower()), None)
            if sec is None:
                issues.append(f"Theme '{t.name}' has no '### ' section.")
                continue
            heading = sec.splitlines()[0]
            if not re.search(rf"\b{t.count}\s+reviews?\b", heading):
                issues.append(f"Theme '{t.name}' heading must show its count: '({t.count} reviews)'.")
            ids_here = set(REVIEW_ID_RE.findall(sec)) & set(t.review_ids)
            needed = min(CITES_PER_THEME, t.count)
            if len(ids_here) < needed:
                issues.append(f"Theme '{t.name}' cites {len(ids_here)} of its own review IDs; needs {needed}.")
        return {"passed": not issues, "issues": issues,
                "cited_ids": len(cited), "themes_checked": len(themes)}

    def _template_report(self, question, product, summary, themes):
        lines = [f"## {question}", "",
                 f"**Product:** {product['title']}  ",
                 f"**Reviews analysed:** {summary['total']} (avg rating {summary['avg_rating']}; "
                 f"{summary['negative']} negative, {summary['mixed']} mixed, {summary['positive']} positive)", ""]
        for t in themes:
            tag = " - tentative, low evidence" if t.status == "low evidence" else ""
            lines += [f"### {t.name} ({t.count} reviews){tag}", t.description, ""]
            for i in t.cite_ids():
                lines.append(f"- [{i}] ({t.reviews[i].get('rating')} stars) \"{_short(t.reviews[i].get('text'), 200)}\"")
            lines.append("")
        return "\n".join(lines)

    def _write_and_check(self, question, product, summary, themes, step):
        evidence = json.dumps(self._evidence(themes), ensure_ascii=False)
        feedback = "none"
        for attempt in (1, 2):
            report = self.write(question=question, product=product["title"],
                                sentiment_summary=json.dumps(summary), evidence=evidence,
                                feedback=feedback).report
            check = self.check_report(report, themes)
            if check["passed"]:
                step(f"Check passed on draft {attempt}: every theme shows its count and cited review IDs")
                return report, check
            feedback = "\n".join(check["issues"])
            step(f"Check failed on draft {attempt}: {len(check['issues'])} issue(s) -> "
                 + ("rewriting" if attempt == 1 else "using template report"))
        report = self._template_report(question, product, summary, themes)
        check = self.check_report(report, themes)
        check["used_template"] = True
        step(f"Template report check passed: {check['passed']}")
        return report, check

    def _result(self, question, product, summary, themes, report, check, trace, polarity, pool_size):
        theme_rows = [{
            "theme": t.name, "reviews": t.count,
            "pct_of_" + polarity + "_reviews": round(100 * t.count / max(1, pool_size), 1),
            "avg_rating": round(float(np.mean([t.reviews[i]["rating"] for i in t.review_ids])), 2),
            "added_by_digging": t.added_by_digging, "status": t.status,
        } for t in themes]
        example_rows = [{
            "theme": t.name, "review_id": i, "rating": t.reviews[i].get("rating"),
            "helpful_votes": t.reviews[i].get("helpful_vote", 0),
            "review": _short(t.reviews[i].get("text"), 300),
        } for t in themes for i in t.cite_ids()]
        return {"question": question, "product": product, "summary": summary, "polarity": polarity,
                "themes": theme_rows, "examples": example_rows,
                "report": report, "check": check, "trace": trace}

    def _empty_result(self, question, product, summary, trace):
        report = (f"## {question}\n\nOnly {summary.get('negative', 0)} negative reviews were found for "
                  f"**{product['title']}**, too few to form themes.")
        return {"question": question, "product": product, "summary": summary, "themes": [],
                "examples": [], "report": report,
                "check": {"passed": True, "issues": [], "cited_ids": 0, "themes_checked": 0}, "trace": trace}
