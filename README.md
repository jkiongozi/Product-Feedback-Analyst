# Product Feedback Analyst

An AI agent that answers product-team questions such as **"Why do customers dislike this blender?"**
It pulls a product's reviews, scores sentiment with a model, groups complaints into themes, digs
deeper into themes with thin evidence, and writes a report that cites review IDs.

**Course:** BUAN 6341 Applied Machine Learning, by Janeth Kiongozi
**Category:** E-commerce
**Data:** Amazon Reviews 2023 (McAuley Lab, UC San Diego), Appliances category

---

## 1. Main purpose

Product teams have thousands of reviews per product, and reading them one by one doesn't scale.
Star ratings show *that* customers are unhappy, but not *why*.

This agent turns a plain-English question into an evidence-backed answer:

1. It finds the product the question is about.
2. It separates negative reviews using a sentiment model.
3. It groups those reviews into **themes**, specific issues such as "stops working after a few months".
4. It **checks its own evidence**: a theme with only a handful of reviews is treated as weak, so the
   agent searches for more examples before reporting it.
5. It writes a report in which **every theme shows how many reviews support it and cites real review IDs**,
   so anyone can trace a claim back to what customers actually wrote.

---

## 2. Why it is an agent (tools / loop / check)

| Requirement | How this project does it | Code |
|---|---|---|
| **Tool: review loader** | Loads a product's reviews from the Qdrant database (filtered by product and sentiment) | `load_reviews()` in `feedback_agent.py`; `prepare_data.py` |
| **Tool: sentiment model** | Hugging Face model `distilbert-base-uncased-finetuned-sst-2-english`, run with PyTorch in batches (CPU or GPU), labels every review negative / mixed / positive | `index_reviews.py`, `sentiment_summary()` |
| **Tool: semantic clustering** | Groups negative reviews by *meaning* using their embedding vectors stored in Qdrant + KMeans; the number of themes is chosen automatically (silhouette score) | `cluster_complaints()` |
| **Tool: theme search** | Meaning-based search in Qdrant for more reviews about a single theme | `search_theme()` |
| **Loop** | Every cluster member is verified by the LLM (in batches) before it counts. If a theme has fewer than 8 unique verified reviews (adjustable), the agent writes new search phrases, retrieves more reviews from Qdrant, verifies them, and repeats up to 3 rounds | `FeedbackAnalyst.run()` |
| **Check** | Each published theme needs its own heading with its exact name and unique verified review count, and at least 3 distinct bracketed citations from its own verified reviews. Unknown IDs and IDs from another theme are rejected. Themes with fewer than 3 verified reviews after the loop are left out and named under "Insufficient evidence". A failing draft is rewritten once; the fallback template report is checked by the same rules | `check_report()` |

---

## 3. How it works

```mermaid
flowchart TD
    Q[Question in Gradio] --> P[DSPy planner: read question, plan analysis]
    P --> F[find_product]
    F --> L[load_reviews + sentiment_summary]
    L --> C[cluster_complaints: group by meaning]
    C --> N[DSPy names each theme + verifies evidence]
    N --> T{Any theme with fewer than 8 reviews?}
    T -- yes --> S[search_theme: fetch more reviews] --> V[DSPy verifies matches] --> T
    T -- no / 3 rounds done --> W[DSPy writes report citing review IDs]
    W --> K{Check: counts + cited IDs valid?}
    K -- no --> W
    K -- yes --> R[Report, theme chart, example reviews, agent steps]
```

### Tech stack

| Tool | Role in this project |
|---|---|
| **DSPy** | The agent's "brain": parses the question, names themes, plans follow-up searches, verifies evidence, writes the report. The demo runs used OpenAI `gpt-4o-mini` (`openai/gpt-4o-mini`); a free Groq or local Ollama model can be set in `.env` |
| **Hugging Face** | Pretrained models: sentiment (`distilbert-base-uncased-finetuned-sst-2-english`) and embeddings (`sentence-transformers/all-MiniLM-L6-v2`) |
| **PyTorch** | Runs both models, batch scoring on CPU or GPU |
| **Qdrant** | Vector database: stores every review's meaning vector; used to cluster and search reviews by meaning |
| **Gradio** | Web app: question box, theme chart, example reviews, agent-steps log |
| **Docker** | Runs Qdrant and packages the whole app (`docker-compose.yml`) |

---

## 4. What we did (project log)

1. **Defined the agent** from the assignment: tools (review loader, sentiment model, semantic clustering,
   theme search), loop (fetch more reviews for thin themes), check (counts + cited examples).
2. **Set up Docker.** Installed and tested Docker Desktop, fixed `requirements.txt` (it had been saved in
   UTF-16, which made `pip` fail inside Docker), and excluded large/secret files from the image with `.dockerignore`.
3. **Downloaded the data.** The UCSD direct link returned "Not Found", so the files were downloaded from
   Hugging Face instead. Seven review categories were downloaded while exploring the dataset (18.6 GB in total).
4. **Chose Appliances and removed the rest.** Appliances was the best fit for the agent (see [Section 5](#5-data)),
   so the six unused categories (about 17.5 GB) were deleted. Only the Appliances files remain (about 1.1 GB).
5. **Built a working sample** with `prepare_data.py`: the 10 most-reviewed Appliances products, up to 500
   reviews each, reviews under 5 words removed, and a stable review ID for every review (e.g. `Ra0fb2b9fd3`).
   Product names were joined from `meta_Appliances.jsonl`.
6. **Built the agent pipeline** on the required stack: `index_reviews.py` (sentiment + embeddings into Qdrant),
   `feedback_agent.py` (tools, DSPy planner, loop, check), `app.py` (Gradio), `Dockerfile.agent` + `docker-compose.yml`.
7. **Tested the logic.** The loop and check were tested with stand-in tools: a 4-review theme triggered a search
   that found 6 more, a made-up review ID was rejected, and a draft with wrong counts failed the check and was rewritten.
8. **Installed the full stack locally** (PyTorch 2.15 CPU, DSPy 3.5, Gradio 6.33, Qdrant client 1.20,
   sentence-transformers, transformers) and started Qdrant in Docker.
9. **Published the code** to this GitHub repository (data and API keys excluded via `.gitignore`).

10. **Analysed all star ratings.** Sampling now keeps each product's real rating mix, and "overall" questions use
    every rating; reports show the star distribution as sample statistics.
11. **Fixed evidence counting and the check** (Dec 3): every cluster member is verified before it counts, IDs are
    de-duplicated, each theme needs 3 distinct verified citations under its own heading, thin themes are left out
    with an explanation, and identical embeddings no longer crash clustering. 21 regression tests cover these
    (`python -m pytest tests -q`, no API key needed).
12. **Rebuilt the sample and index** (4,992 reviews) and ran live demos in Gradio with `openai/gpt-4o-mini` (Section 6b).

Problems found along the way (and how they were fixed) are recorded in [`INCIDENT_REPORT.md`](INCIDENT_REPORT.md).

> The earlier Streamlit prototype (`agent_app.py`, `Dockerfile`, `requirements.txt`) is kept for reference.
> It uses OpenAI function calling on an uploaded file and does not use the required stack.

---

## 5. Data

**Source:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023),
McAuley Lab, UC San Diego. Free download, intended for research use.
Each review has: `rating`, `title`, `text`, `parent_asin` (product ID), `user_id`, `timestamp`,
`helpful_vote`, `verified_purchase`.

### Data used (stored locally in `data/`, not in this repo)

| File | Size | Contents | Role in the agent |
|---|---|---|---|
| `Appliances.jsonl` | 886 MB | **2,128,605 reviews** of **94,327 products** | Raw review data; `prepare_data.py` reads it |
| `meta_Appliances.jsonl` | 272 MB | Product details (titles, categories) for those 94,327 products | Gives each product its real name, so a question like "this coffee maker" finds the right product |
| `appliances_sample.jsonl` | 2.4 MB | **4,992 reviews** of the **10 most-reviewed products** | What the agent actually analyses (scored, embedded and stored in Qdrant) |
| **Total** | **about 1.1 GB** | | |

### What each file contains

**1. `Appliances.jsonl`: the reviews (2,128,605)**
One line per customer review, in JSON format. Fields:

| Field | Meaning | Example |
|---|---|---|
| `rating` | Star rating, 1–5 | `2.0` |
| `title` | Review headline | "Stopped working after 3 months" |
| `text` | Full review written by the customer | "The pump started making noise..." |
| `parent_asin` | Product ID; links the review to the product file | `B09YC8YCV6` |
| `asin` | ID of the exact variant bought (color/size) | `B09YC8YCV6` |
| `user_id` | Anonymous reviewer ID | `AGBFYI2DD...` |
| `timestamp` | When the review was posted (Unix time, ms) | `1588687728923` |
| `helpful_vote` | How many shoppers marked the review helpful | `32` |
| `verified_purchase` | Whether Amazon confirmed the purchase | `true` |
| `images` | Photos attached by the reviewer | `[]` |

**2. `meta_Appliances.jsonl`: the products (94,327)**
One line per product, with no reviews in it. Fields include `title` (product name), `store` (brand),
`main_category`, `categories` (e.g. Appliances › Refrigerators, Freezers & Ice Makers › Ice Makers),
`average_rating`, `rating_number` (Amazon's total ratings count), `price`, `features`, `description`,
`details` (brand, model, capacity, wattage...), `images`, `videos` and `bought_together`.
The agent uses it only for product names, joined to reviews through `parent_asin`.

**3. `appliances_sample.jsonl`: the working sample (4,992 reviews)**
Built by `prepare_data.py` from the two files above: the 10 most-reviewed products, up to 500 reviews each,
reviews under 5 words removed. Each row keeps `rating`, `title`, `text`, `parent_asin`, `helpful_vote`,
`verified_purchase` and `timestamp`, and adds:
- `review_id`: a stable ID such as `Ra0fb2b9fd3`, which the report cites
- `product_title`: the product name from the metadata file

When `index_reviews.py` stores these in Qdrant, each review also gets a `sentiment` label
(negative / mixed / positive) and `sentiment_score` from the Hugging Face model, plus a 384-number
meaning vector used for clustering and search.

### Total number of reviews

| | Reviews |
|---|---|
| Full Appliances dataset (`Appliances.jsonl`) | **2,128,605** |
| Analysed by the agent (`appliances_sample.jsonl`) | **4,992** (a subset of the 2,128,605, not extra reviews) |
| Product file (`meta_Appliances.jsonl`) | 0 (94,327 products, no reviews) |

The full-file count was measured by counting every line of `Appliances.jsonl` (one line = one review).

### Datasets removed, and why

Seven categories were originally downloaded while exploring the dataset. Six were removed because they
weren't used, freeing about 17.5 GB. They can be downloaded again from Hugging Face at any time.

| Removed category | Size | Reviews / products | Main reason not used |
|---|---|---|---|
| Beauty_and_Personal_Care | 10.3 GB | 23.9M / 1.0M | Far too large to score and embed on a laptop |
| Arts_Crafts_and_Sewing | 3.7 GB | 9.0M / 801K | Large, and only about 11 reviews per product |
| Baby_Products | 2.8 GB | 6.0M / 218K | Large; a different product domain from the assignment's example |
| All_Beauty | 312 MB | 702K / 113K | Only about 6 reviews per product; used only to test the download |
| Handmade_Products | 276 MB | 664K / 165K | Only about 4 reviews per product |
| Health_and_Personal_Care | 217 MB | 494K / 60K | Only about 8 reviews per product |

*Review and product counts are the dataset's published figures.*

### Why Appliances

1. **Enough reviews per product.** Appliances averages **about 22.6 reviews per product**
   (2,128,605 reviews ÷ 94,327 products), compared with 4–8 for the small categories. The agent groups *one product's*
   complaints into themes, so it needs many reviews per product. Each of the 10 products in the sample has
   497–500 reviews, of which 9–148 are 1–2 stars (the sample keeps each product's real rating mix).
2. **Concrete, fixable complaints.** Appliance reviews describe specific problems (leaks, pump failures,
   error codes, poor fit, weak filtration). These form clear themes a product team can act on.
3. **Closest to the assignment's example.** The prompt asks "Why do customers dislike this blender?"
   Small kitchen appliances such as the Cuisinart coffee maker are the nearest match among the downloaded categories.
4. **Manageable size.** At 886 MB, it can be processed on a laptop CPU, and the 4,992-review sample is scored,
   embedded and indexed in minutes rather than days.
5. **One domain keeps themes meaningful.** Questions are about a single product, so mixing unrelated
   categories (baby products, beauty, crafts) adds processing time without improving any answer.

### How the data supports the agent requirements

| Agent requirement | What the data provides |
|---|---|
| **Review loader** | `prepare_data.py` loads `Appliances.jsonl` and gives every review a stable ID (e.g. `Ra0fb2b9fd3`); `load_reviews()` pulls a product's reviews from Qdrant |
| **Sentiment model** | Review `text` + `title` are scored by the Hugging Face model; the star `rating` is a second signal (1–2 stars always count as complaints) |
| **Semantic clustering** | 820 one- and two-star reviews in the sample (9–148 per product), plus reviews the sentiment model marks negative, give the complaint-heavy products enough material to cluster into themes |
| **Theme search** | Each product's full set of about 500 reviews is searchable by meaning, so the loop has more reviews to find when a theme is thin |
| **Loop** (fetch more for thin themes) | Because each product has hundreds of reviews, a theme that starts with 3–4 examples can realistically be built up to 8+ |
| **Check** (counts + cited examples) | Stable `review_id`s let every theme cite real reviews; `helpful_vote` picks the most credible examples to cite |
| **Product lookup** | `meta_Appliances.jsonl` supplies product names so the planner can match "this coffee maker" to a product |

### Working sample (`appliances_sample.jsonl`)

Built with the demo settings, `python prepare_data.py` (10 products, up to 500 reviews each, proportional sampling).

- **4,992 reviews** across **10 products**, written between Nov 2006 and Aug 2023
- Average rating **4.18**; 97% verified purchases
- Rating distribution: 1★ 607 | 2★ 213 | 3★ 270 | 4★ 486 | 5★ 3,416
- **820 reviews (16.4%) are 1–2 stars.** Sampling keeps each product's real mix of ratings, so this reflects
  real customer opinion rather than a complaint-heavy selection
- Products have 497–500 reviews rather than exactly 500 because duplicate review IDs are removed after sampling

| Product | Reviews | Avg rating | 1–2★ reviews |
|---|---|---|---|
| Cuisinart SS-10P1 Premium 72-oz Single-Serve Coffeemaker | 499 | 3.63 | 148 |
| Keurig My K-Cup Reusable Coffee Filter (old model) | 500 | 3.69 | 129 |
| everydrop by Whirlpool Refrigerator Filter 1 (EDR1RXD1) | 500 | 3.87 | 122 |
| Kitchen Basics 101 Range Drip Pans (WB31M20/WB31M19) | 500 | 3.96 | 108 |
| iPartPlusMore Reusable Coffee Filters (Keurig 1.0/2.0) | 499 | 4.09 | 93 |
| SAMSUNG Genuine Refrigerator Water Filter | 500 | 4.18 | 82 |
| GE MWF Refrigerator Water Filter | 500 | 4.22 | 72 |
| Linda's Essentials Silicone Stove Gap Covers | 497 | 4.48 | 46 |
| K&J 12-Pack Keurig Filter Replacement | 499 | 4.85 | 11 |
| K&J 12-Pack Cuisinart Charcoal Water Filters | 498 | 4.85 | 9 |

### How to access and view the data

The data files are too large for GitHub (about 1.1 GB), so they are **not in this repo**. There are three ways to see the data:

**Option 1: Preview without downloading anything.**
[`sample_data/appliances_preview.csv`](sample_data/appliances_preview.csv) (77 KB) holds 100 real reviews:
the 10 most helpful-voted reviews for each of the 10 products. Click it on GitHub to see it as a table,
or open it in Excel.

**Option 2: Download the data and use the viewer script.**
Download the Appliances files into `data\` (commands in [Section 7](#7-how-to-run)), build the sample
with `python prepare_data.py --top-products 10 --max-per-product 500`, then:

```powershell
python view_data.py                        # summary: products, ratings, first reviews
python view_data.py --product B09YC8YCV6   # reviews for one product (Cuisinart SS-10P1)
python view_data.py --csv                  # save the sample as data\appliances_sample.csv for Excel
```
Without the downloaded data, `view_data.py` falls back to the preview file.

**Option 3: Look at the raw files directly.**
- In VS Code, open `data\appliances_sample.jsonl` (2.4 MB). Each line is one review in JSON.
  Don't open the full `Appliances.jsonl` (886 MB) in an editor, because it is too big.
- To peek at the first lines of a large file in PowerShell:
  ```powershell
  Get-Content data\Appliances.jsonl -TotalCount 3
  ```
- In Python:
  ```python
  import pandas as pd
  df = pd.read_json("data/appliances_sample.jsonl", lines=True)
  df.head()
  ```
- After running `index_reviews.py`, open the Qdrant dashboard at http://localhost:6333/dashboard
  and choose the `reviews` collection to browse every review with its sentiment label.

---

## 6. Example results

### 6a. Exploratory analysis of the data (Cuisinart SS-10P1 coffee maker)

A simple keyword count over the Cuisinart SS-10P1's **148 one- and two-star reviews** in the sample (499 reviews in total)
shows the kinds of complaints the agent should find:

| Signal in 1–2★ reviews | Reviews mentioning it |
|---|---|
| Returning the product ("return") | 47 |
| Noise ("loud", "noise") | 30 |
| Cleaning / descaling ("clean", "descal") | 18 / 9 |
| Leaking ("leak") | 17 |
| Stopped working | 13 |
| Customer service | 12 |
| Error codes | 11 |
| Comparisons with the older SS-700 model | 10 |
| Slow brewing ("slow") | 9 |

*These counts come from simple keyword matching, not from the agent.*

### 6b. Agent output (live runs in Gradio, December 3, 2026)

Both runs used the indexed sample (**4,992 reviews, 10 products**) and **`openai/gpt-4o-mini`**, with the default
minimum of 8 verified reviews per theme.

**Run 1: "Why do customers dislike this Cuisinart coffee maker?"**
Product found automatically: Cuisinart SS-10P1 (499 sample reviews, average 3.63★; model sentiment 221 negative,
22 mixed, 256 positive; stars 5★ 259 · 4★ 53 · 3★ 39 · 2★ 38 · 1★ 110).

| Theme | Verified reviews | Cluster size | % of negative reviews | Avg rating | Added by digging |
|---|---|---|---|---|---|
| Brewing Speed and Noise Issues | 29 | 168 | 12.8% | 2.07 | 0 |
| Frequent Mechanical Failures | 28 | 58 | 12.4% | 1.14 | 0 |

- The agent pulled 226 negative reviews (1–2★ or model-negative) and grouped them into 2 clusters. The LLM then checked
  **every** cluster member: 29 of 168 and 28 of 58 were confirmed, and only those count.
- Each theme's heading shows its exact count and cites **3 distinct verified reviews**: [R8811254c9a], [R66dfbe58e4],
  [R509b721152] (noise) and [R8c9b31de9e], [R5a846f9635], [R6bbbf9dfbc] (failures: dead on arrival, an "EEO" error
  after a year, smoking after 4 months). All six quotes in the report match the cited reviews' text.
- **Check passed on the first draft**: 2 themes, 6 distinct citations.
- **Follow-up search was not needed**: both themes already had more than 8 verified reviews ("Loop round 1: no thin themes").
- Note: all three noise citations are about noise; "slow" appears in only 9 of the 148 low-star reviews, so the
  "brewing speed" part of that theme name is weakly supported.

**Run 2 (shows the follow-up search): "What are the most common complaints about the K&J charcoal water filters for Cuisinart?"**
Product: K&J 12-Pack Cuisinart Charcoal Water Filters (498 sample reviews, 4.85★, 56 negative reviews, 2 clusters).

| Theme | Start | Round 1 | Round 2 | Final |
|---|---|---|---|---|
| Cost-effective and Compatible Filters | 12 verified (cluster of 36) | not thin | not thin | 12 |
| Compatibility and Size Issues | 4 verified (cluster of 20) | +3 → 7 | +1 → 8 | 8 |

- Round 1 searched Qdrant with 3 phrases ("filters too small for coffee maker", …), got 30 candidates, verified 3.
- Round 2 used 3 **new** phrases from the LLM ("replacement filters not fitting properly", …), got 30 candidates,
  verified 1. Round 3 found no thin theme and stopped.
- **The first draft failed the check (2 issues) and was rewritten; the second draft passed.**
- Note: for this highly rated product, the first theme's name sounds like praise, because some reviews flagged
  negative by the sentiment model are actually positive.

### 6c. Earlier run (December 2, 2026, previous sample)

On the earlier complaint-heavy sample, "What do customers love about this product?" for Linda's Essentials Stove Gap
Covers found two praise themes (68 and 65 reviews). That run used the code before the evidence-verification fixes.

---

## 7. How to run

The full fresh-checkout guide is [`RUN_STEPS.md`](RUN_STEPS.md). In order (Windows PowerShell):

```powershell
# 1. Environment and packages
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-agent.txt

# 2. LLM key: copy the template and fill in ONE option (OpenAI, Groq free tier, or local Ollama)
Copy-Item .env.example .env ; notepad .env

# 3. Download both Appliances files into data\
mkdir data -Force
$base = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
Invoke-WebRequest -Uri "$base/review_categories/Appliances.jsonl" -OutFile "data\Appliances.jsonl"
Invoke-WebRequest -Uri "$base/meta_categories/meta_Appliances.jsonl" -OutFile "data\meta_Appliances.jsonl"

# 4. Prepare the sample (defaults: 10 products, up to 500 reviews each)
python prepare_data.py

# 5. Start Qdrant (Docker Desktop running)
docker compose up -d qdrant

# 6. Index the reviews (must happen before the app starts)
python index_reviews.py --recreate

# 7. Launch Gradio -> http://localhost:7860
python app.py
```

**Free LLM option:** in `.env`, set `LLM_MODEL=groq/openai/gpt-oss-20b` and `GROQ_API_KEY=gsk_...`
(free key at console.groq.com). The older `groq/llama-3.3-70b-versatile` example was retired by Groq for
free/developer accounts on 16 August 2026. A fully local option is `LLM_MODEL=ollama_chat/llama3.1`.

**Docker Compose:** the app container does not index reviews itself. After steps 2–4, run
`docker compose up -d qdrant`, then `docker compose run --rm app python index_reviews.py`, then
`docker compose up --build app`.

**Tests:** `pip install pytest` then `python -m pytest tests -q` (no API key, Docker or data needed).

---

## 8. Project structure

```
Product_feedback_analyst/
├── prepare_data.py          # review loader: builds the working sample with review IDs
├── index_reviews.py         # sentiment model + embeddings -> Qdrant
├── feedback_agent.py        # tools, DSPy planner, dig-deeper loop, citation check
├── app.py                   # Gradio interface
├── view_data.py             # quick look at the data / export to CSV
├── sample_data/
│   └── appliances_preview.csv   # 100-review preview (in git)
├── requirements-agent.txt   # packages for the agent
├── Dockerfile.agent         # container for the agent app
├── docker-compose.yml       # runs Qdrant + the app together
├── RUN_STEPS.md             # fresh-checkout run instructions
├── .env.example             # template for .env (LLM options)
├── tests/                   # regression tests (fakes, no API key needed)
├── INCIDENT_REPORT.md       # problems found during the project and how they were fixed
├── agent_app.py, Dockerfile, requirements.txt   # earlier Streamlit prototype
└── data/                    # downloaded data (not in git)
```

---

## 9. Limitations and next steps

- The sentiment model is binary (positive/negative); low-confidence predictions are labelled "mixed".
  Reviews rated 1-2 stars are also treated as complaints even when the model disagrees.
- Sentiment is scored in batch when reviews are indexed, not live during each question.
- The current sample covers 10 products; more can be added with `prepare_data.py --top-products 30`.
- The assignment's example asks about a blender. Blenders are in the Home_and_Kitchen category
  (67M reviews), so this project demonstrates the same analysis on Appliances products instead.

## 10. Dataset citation

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for
Retrieval and Recommendation.* arXiv:2403.03952.
