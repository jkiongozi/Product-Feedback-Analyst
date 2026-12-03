# Incident Report: Product Feedback Analyst

**Project:** Product Feedback Analyst agent (BUAN 6341 Applied Machine Learning)
**Author:** Janeth Kiongozi
**Period covered:** November 30 – December 3, 2026
**Status:** All incidents resolved

This report records the problems found while building and deploying the agent: what happened, why,
how it was fixed, and what was changed to stop it happening again.

---

## Summary

| ID | Date | Incident | Severity | Status |
|---|---|---|---|---|
| INC-01 | Nov 30 | Agent didn't use the required tech stack | High | Resolved |
| INC-02 | Nov 30 | `requirements.txt` saved in UTF-16, which breaks `pip` in Docker | High | Resolved |
| INC-03 | Nov 30 | Dataset loading code (`trust_remote_code`) no longer supported | Medium | Resolved |
| INC-04 | Nov 30 | UCSD download link returned "404 Not Found" | Medium | Resolved |
| INC-05 | Dec 1 | 18.6 GB of data at risk of being copied into the Docker image and git | High | Resolved |
| INC-06 | Dec 1 | Product names missing (metadata file not downloaded) | Medium | Resolved |
| INC-07 | Dec 1 | The assignment's example product (blender) is not in the chosen category | Low | Resolved (documented) |
| INC-08 | Dec 1 | Remote test shell blocked, so the new code couldn't be run by the assistant | Medium | Worked around |
| INC-09 | Dec 2 | Risk of exposing the OpenAI API key in a public GitHub repo | High | Prevented |
| INC-10 | Dec 2 | Agent not yet run end-to-end with the real models | Medium | Resolved |
| INC-11 | Dec 3 | Evidence counting and report check could over-count or accept weak citations | High | Resolved |
| INC-12 | Dec 3 | Qdrant not running during indexing ("connection refused") | Low | Resolved |

Severity: **High** = would break the build, expose secrets, or fail the assignment requirements;
**Medium** = blocks progress but has a workaround; **Low** = documentation or scope issue.

---

## INC-01: Agent didn't use the required tech stack

- **What happened:** A review of the first version (`agent_app.py`) found that it was a Streamlit app using
  OpenAI function calling and keyword search on an uploaded file. The assignment requires DSPy, Hugging Face,
  PyTorch, Qdrant, Gradio and Docker, plus a loop and a citation check.
- **Impact:** A grader checking the listed tools would have found most of them missing.
- **Root cause:** The prototype was built before the stack requirements were finalized.
- **Resolution:** Rebuilt the agent on the required stack in new files (`prepare_data.py`, `index_reviews.py`,
  `feedback_agent.py`, `app.py`, `Dockerfile.agent`, `docker-compose.yml`). The prototype was kept for reference.
- **Prevention:** README Section 2 maps every requirement to the code that meets it.

## INC-02: `requirements.txt` saved in UTF-16

- **What happened:** `requirements.txt` was created with PowerShell's `echo ... > file`, which saves in UTF-16.
  `pip` can't read UTF-16, so `docker build` would fail at the install step.
- **Impact:** The Docker image would not build.
- **Root cause:** PowerShell's default file encoding.
- **Resolution:** Rewrote the file as plain UTF-8 with the same 8 packages. The next `docker build` succeeded
  (all packages installed in 48.7 s).
- **Prevention:** Edit requirement files in VS Code, or use `Add-Content requirements.txt "package"` instead of `echo >`.

## INC-03: Dataset loading code no longer supported

- **What happened:** The dataset page's example code,
  `load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_review_All_Beauty", trust_remote_code=True)`,
  relies on dataset scripts, which current versions of the `datasets` library no longer support.
- **Impact:** The data could not be loaded with the recommended code.
- **Resolution:** Downloaded the raw `.jsonl` files directly and read them with pandas / line-by-line in `prepare_data.py`.
- **Prevention:** `prepare_data.py` reads the raw files (plain `.jsonl` or `.jsonl.gz`) with no dependency on `datasets`.

## INC-04: UCSD download link returned 404

- **What happened:** `Invoke-WebRequest` against
  `https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz`
  returned "Not Found".
- **Impact:** The download failed, and `RUN_STEPS.md` contained the same broken link for the metadata file.
- **Root cause:** The link given in the instructions was wrong (it was not checked before it was shared).
- **Resolution:** Switched to the Hugging Face URL
  (`https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/...`), which worked.
  `RUN_STEPS.md` and the README were corrected.
- **Prevention:** All download commands in the docs now use the tested Hugging Face links.

## INC-05: 18.6 GB of data at risk of entering the Docker image and git

- **What happened:** Seven review categories (18.6 GB) were downloaded into `data/`. The Dockerfile uses
  `COPY . .`, and neither `.dockerignore` nor `.gitignore` excluded `data/`.
- **Impact:** The next `docker build` would have tried to copy 18.6 GB into the image, and `git add .` would have
  tried to commit it (GitHub rejects files over 100 MB).
- **Resolution:** Added `data/`, `qdrant_storage/` and `.hf_cache/` to `.dockerignore` and `.gitignore`.
  The six unused categories (about 17.5 GB) were then deleted, leaving only the Appliances files (about 1.1 GB).
- **Prevention:** Large data stays outside the image and repo; the app gets it at run time through a Docker volume
  (`-v ./data:/app/data`). A 100-review preview (`sample_data/appliances_preview.csv`, 83 KB) is committed instead.

## INC-06: Product names missing

- **What happened:** Only the review files had been downloaded. Reviews contain product IDs (`parent_asin`) but no
  product names.
- **Impact:** Products would appear as IDs like `B09YC8YCV6`, and the agent could not match a question such as
  "this coffee maker" to the right product.
- **Resolution:** Downloaded `meta_Appliances.jsonl` (272 MB, 94,327 products). `prepare_data.py` joins product
  titles through `parent_asin`.
- **Prevention:** `prepare_data.py` prints a warning when the metadata file is missing.

## INC-07: Example product (blender) not in the chosen category

- **What happened:** After building the sample, it was found that the Appliances category contains no blenders.
  The 10 most-reviewed products are coffee makers, coffee filters, refrigerator water filters and stove accessories.
  Blenders are in Home_and_Kitchen (67 million reviews).
- **Impact:** The demo question can't use the assignment's exact wording.
- **Resolution:** Kept Appliances; the assignment's blender question is an example ("such as"). The demo uses the
  closest match: "Why do customers dislike this Cuisinart coffee maker?" (500 reviews, 226 of them 1–2 stars).
  The reasoning is documented in the README (Section 5 and Section 9).
- **Prevention:** If needed, a `--keyword blender` filter could be added to `prepare_data.py` for Home_and_Kitchen.

## INC-08: Remote test shell blocked

- **What happened:** The AI assistant used during development could not run commands on the development PC.
  The connection reported that a Windows update released September 8 blocks it. Its own workspace had no network
  access to install DSPy, PyTorch, Qdrant or Gradio.
- **Impact:** The new code could not be run by the assistant with the real libraries.
- **Workaround:**
  - The agent's loop and check were tested in isolation with stand-in tools. A 4-review theme triggered a search
    that found 6 more; a made-up review ID was rejected; a draft with wrong counts failed the check and was
    rewritten; the template fallback passed the check.
  - `prepare_data.py` and `view_data.py` were tested on real data.
  - The full stack was installed and verified on the PC (`torch 2.15.0+cpu`, `dspy 3.5.0`, `gradio 6.33.0`: "ALL OK"),
    and the remaining steps are run from the VS Code terminal.
- **Prevention:** Install the latest Windows update and restart to restore the remote shell.

## INC-09: Risk of exposing the OpenAI API key

- **What happened:** The GitHub repository (`jkiongozi/Product-Feedback-Analyst`) is **public**, and the project folder
  contains `.env` with the OpenAI API key.
- **Impact if it had happened:** Anyone could have used the key and run up charges.
- **Resolution:** `.env` was already listed in `.gitignore` and `.dockerignore`. Before the first commit, `git status` was
  checked and confirmed that only the 13 code/config files were staged, with no `.env`, `data/`, `.venv/` or `qdrant_storage/`.
  The key is passed to Docker at run time (`--env-file .env`), never built into the image.
- **Prevention:** Check `git status` before every commit. If a key is ever pushed, revoke it immediately in the
  OpenAI dashboard; deleting the file afterwards is not enough, because it stays in the git history.

## INC-10: First end-to-end run with the real models

- **What happened:** The agent had only been tested with stand-in tools (INC-08).
- **Resolution:** On December 2, `index_reviews.py` loaded all 4,982 reviews into Qdrant (collection `reviews`,
  4,982 points, 384-dimension cosine vectors, status green). `app.py` then answered "What do customers love about this
  product?" for Linda's Essentials Silicone Stove Gap Covers: model sentiment 278 negative / 19 mixed / 199 positive,
  two praise themes found (68 and 65 reviews). The result is recorded in README Section 6b.
- **Status:** Resolved.

---

## INC-11: Evidence counting and report check

- **What happened:** A code review found that cluster members beyond the first 25 were counted without verification,
  duplicate IDs from the LLM could be counted twice, the check accepted a theme name appearing inside another heading,
  counted unbracketed IDs, and allowed duplicate headings. Identical embeddings could crash clustering, and balanced
  sampling could under-fill (493 instead of 500 reviews).
- **Resolution:** Every cluster member is verified in batches; IDs are de-duplicated and restricted to the batch shown;
  each theme needs its own heading with its exact verified count and 3 distinct verified bracketed citations; unknown
  and cross-theme citations fail; themes with fewer than 3 verified reviews are left out and explained; clustering
  returns "insufficient evidence" instead of crashing; sampling fills unused slots. 21 regression tests were added.
- **Verified live (Dec 3):** Cuisinart run passed the check with 3 distinct citations per theme; K&J run showed the
  follow-up search (4 → 7 → 8 verified reviews) and a failed first draft being rewritten and passing.

## INC-12: Qdrant not running during indexing

- **What happened:** `index_reviews.py` failed with "No connection could be made because the target machine actively
  refused it" after Docker Desktop had been closed.
- **Resolution:** Started Docker Desktop and `docker compose up -d qdrant`. The script now checks Qdrant first and
  prints a one-line instruction instead of a long traceback.

## Lessons learned

1. **Check the requirements against the code early.** The stack mismatch (INC-01) was the most costly issue.
2. **Test every link and command before putting it in the docs** (INC-04).
3. **Exclude data and secrets before the first build or commit**, not after (INC-05, INC-09).
4. **Download only what the analysis needs.** 17.5 GB of the 18.6 GB downloaded was never used.
5. **Watch file encodings on Windows** (INC-02).
