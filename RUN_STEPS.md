# Product Feedback Analyst: how to run it (fresh checkout)

Run every command in a terminal (VS Code PowerShell on Windows) from the project folder.
Do the steps **in this order**: the app needs the reviews to be indexed in Qdrant before it can start.

| Step | What | Command |
|---|---|---|
| 1 | Python environment + packages | see below |
| 2 | Create `.env` (LLM key) | `Copy-Item .env.example .env` |
| 3 | Download both Appliances files | 2 × `Invoke-WebRequest` |
| 4 | Prepare the sample | `python prepare_data.py` |
| 5 | Start Qdrant | `docker compose up -d qdrant` |
| 6 | Index the reviews | `python index_reviews.py` |
| 7 | Launch Gradio | `python app.py` → http://localhost:7860 |

## 1. Python environment and packages
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-agent.txt
```
(With an NVIDIA GPU, use `pip install torch` instead of the first `pip` line.)

## 2. Create `.env`
```powershell
Copy-Item .env.example .env
notepad .env
```
Fill in **one** LLM option (details are in `.env.example`):

| Option | Lines in `.env` | Cost |
|---|---|---|
| OpenAI (default) | `OPENAI_API_KEY=sk-...` | paid, low cost |
| Groq free tier | `LLM_MODEL=groq/openai/gpt-oss-20b` and `GROQ_API_KEY=gsk_...` (free key at console.groq.com/keys) | free tier |
| Ollama (local) | `LLM_MODEL=ollama_chat/llama3.1` after `ollama pull llama3.1` | free |

The old example `groq/llama-3.3-70b-versatile` no longer works: Groq retired that model for free and
developer accounts on 16 August 2026 and recommends `openai/gpt-oss-20b` / `openai/gpt-oss-120b`.

## 3. Download both Appliances files (about 1.1 GB)
```powershell
mkdir data -Force
$base = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
Invoke-WebRequest -Uri "$base/review_categories/Appliances.jsonl" -OutFile "data\Appliances.jsonl"
Invoke-WebRequest -Uri "$base/meta_categories/meta_Appliances.jsonl" -OutFile "data\meta_Appliances.jsonl"
```
`Appliances.jsonl` holds the reviews (2,128,605); `meta_Appliances.jsonl` holds the product names (94,327 products).

## 4. Prepare the sample
```powershell
python prepare_data.py
```
Defaults are the demo settings: the **10** most-reviewed products, up to **500** reviews each, keeping each
product's real mix of 1–5 star reviews (`--sampling proportional`). If one rating group runs short, the unused
slots are filled from the remaining reviews, so each product gets 500 reviews when it has that many.
Other options: `--sampling balanced` (equal per star) or `--sampling negative` (complaint-heavy).
Check the result with `python view_data.py`.

## 5. Start Qdrant
Open Docker Desktop and wait for "Engine running", then:
```powershell
docker compose up -d qdrant
```
Check http://localhost:6333/dashboard.

## 6. Index the reviews
```powershell
python index_reviews.py --recreate
```
Scores sentiment and embeds every sampled review, then stores them in Qdrant. `--recreate` replaces any old
collection (it never touches the downloaded files). The dashboard should then show the `reviews` collection with
one point per sampled review.

## 7. Launch Gradio
```powershell
python app.py
```
Open http://localhost:7860. The header figures are **sample statistics** (the indexed sample, not all Amazon reviews).

## Running with Docker Compose instead
Docker Compose runs Qdrant and the app, but **the app container does not index the reviews by itself**:
the `reviews` collection must exist before the app starts, or it stops with
"Qdrant has no 'reviews' collection yet". Do steps 2–4 first (the container reads `.env` and `data/`), then:
```powershell
docker compose up -d qdrant                               # 1. database
docker compose run --rm app python index_reviews.py       # 2. index inside the app container
docker compose up --build app                             # 3. app -> http://localhost:7860
```
(Running `python index_reviews.py` on your computer in step 2 works too: Qdrant's port 6333 is published.)
The index is saved in `qdrant_storage/`, so later you only need `docker compose up`.
Stop everything with `docker compose down`.

## Tests
```powershell
pip install pytest
python -m pytest tests -q
```
The tests use fakes for the LLM and Qdrant, so they need no API key, no Docker and no downloaded data.

## How it meets "tools / loop / check"
- **Tools:** `find_product`, `load_reviews`, `sentiment_summary`, `cluster_complaints`, `search_theme`.
- **Loop:** a theme with fewer *verified* reviews than the slider value (default 8) is thin; the agent searches
  Qdrant for more, has the LLM verify them, and repeats up to 3 rounds.
- **Check:** `check_report()` requires each published theme to have its own heading with its exact name and
  unique verified review count, and at least 3 distinct bracketed citations from its own verified reviews.
  Unknown IDs and IDs from another theme are rejected. Themes with fewer than 3 verified reviews after the loop
  are left out and named under "Insufficient evidence". A failed draft is rewritten once; if it fails again,
  a template report is used, checked by the same rules.

## Troubleshooting
- `Cannot reach Qdrant at http://localhost:6333`: Docker Desktop is closed or Qdrant isn't running (step 5).
- `Qdrant has no 'reviews' collection yet`: run steps 4 and 6.
- `OPENAI_API_KEY is not set` (or `GROQ_API_KEY`): fill in `.env` (step 2).
