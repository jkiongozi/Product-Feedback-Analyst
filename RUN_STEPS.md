# Product Feedback Analyst: how to run it

Run every command from the VS Code terminal inside `C:\Users\Janeth\Product_feedback_analyst`
with your `.venv` active. Docker Desktop must be open ("Engine running").

## Files

| File | What it does | Required tool it uses |
|---|---|---|
| `prepare_data.py` | Review loader: cuts `data/Appliances.jsonl` down to the top products and gives every review an ID | Hugging Face dataset (Amazon Reviews 2023) |
| `index_reviews.py` | Scores sentiment and embeds every review, stores them in Qdrant | Hugging Face models, PyTorch, Qdrant |
| `feedback_agent.py` | The agent: tools, DSPy planner, dig-deeper loop, citation check | DSPy, Qdrant |
| `app.py` | Question box, theme chart, example reviews, agent steps | Gradio |
| `Dockerfile.agent`, `docker-compose.yml` | Run Qdrant and package the app | Docker |

Your old Streamlit app (`agent_app.py`, `Dockerfile`, `requirements.txt`) is untouched.

## One-time setup

**1. Start Qdrant**
```powershell
docker compose up -d qdrant
```
Check it at http://localhost:6333/dashboard

**2. Install the packages**
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-agent.txt
```
(If your computer has an NVIDIA GPU, run `pip install torch` instead of the first line.)

**3. Get product names (recommended)**
Without this file, products show only as IDs like `B07XYZ...`.
```powershell
Invoke-WebRequest -Uri "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Appliances.jsonl" -OutFile "data\meta_Appliances.jsonl"
```

**4. Build the working sample** (scans 2.1M reviews twice; a few minutes)
```powershell
python prepare_data.py
```
This creates `data\appliances_sample.jsonl` (30 products, up to 1,000 reviews each) and prints the product list.
For a quicker first test: `python prepare_data.py --top-products 10 --max-per-product 500`

**5. Score sentiment and load into Qdrant** (the first run downloads two models)
```powershell
python index_reviews.py
```
On a laptop CPU, expect very roughly 20–40 minutes for 30,000 reviews; the smaller test sample takes a few minutes.
Add `--recreate` if you re-run it after changing the sample.

## Run the app

**Option A: on your computer (fastest while developing)**
```powershell
python app.py
```
Open http://localhost:7860

**Option B: everything in Docker (for the final demo)**
```powershell
docker compose up --build
```
Open http://localhost:7860. Inside Docker the app reaches Qdrant at `http://qdrant:6333` (set in `docker-compose.yml`).
Your `.env` (with `OPENAI_API_KEY`) is passed in at run time and is never copied into the image.

Stop everything with `docker compose down`. Your Qdrant data stays in the `qdrant_storage` folder.

## How it meets "tools / loop / check"

- **Tools:** `find_product`, `load_reviews`, `sentiment_summary`, `cluster_complaints`, `search_theme` (in `ReviewTools`).
- **Loop:** any theme with fewer reviews than the slider value (default 8) is "thin". The agent writes new search
  phrases, searches Qdrant, has DSPy verify which results really match, and repeats up to 3 rounds.
  The "Agent steps" tab shows each round.
- **Check:** `check_report()` confirms that every theme heading shows its review count, every theme cites at least 3 of its
  own review IDs, and no cited ID is made up. A failed draft is rewritten; if it fails again, a template report is used.

## Settings you can change in `.env`

```
OPENAI_MODEL=gpt-4o-mini
MIN_EVIDENCE=8
MAX_DIG_ROUNDS=3
MAX_THEMES=6
```

## Troubleshooting

- `Connection refused ... 6333`: Qdrant isn't running. Run `docker compose up -d qdrant`.
- App says no products are indexed: run step 5.
- `OPENAI_API_KEY is not set`: add it to `.env`.
- Docker build is slow the first time: it downloads PyTorch (about 200 MB, CPU version). Later builds reuse it.
