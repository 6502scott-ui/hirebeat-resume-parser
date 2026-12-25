# HireBeat Resume Parser & Matching Service

A FastAPI service that extracts text from PDF resumes and scores a resume against human-defined job criteria. A hiring manager defines the criteria, weights and eligible resume sections; the service returns scores and the best matching text for each criterion.

This repository provides parsing and single-resume scoring. Candidate-level ranking, deduplication, storage and a reviewer interface are outside these endpoints. Scores support human review; they are not hiring decisions or automatic rejection rules.

## How it works
PDF text is extracted with PyMuPDF. The parser detects resume sections and creates token-safe chunks; Experience and Projects are split further into evidence units. For each criterion, the matcher compares its text to chunks in allowed sections using remote MiniLM embeddings and cosine similarity, then returns the best match. The overall score is the weighted sum of criterion scores divided by the total weight. With no eligible chunk, the criterion receives zero and null evidence.

## Configuration
The included `config/bda_job_config.json` defines role ID 1 (Business & Data Analyst) and eight criteria. Each criterion supplies `name`, `text`, `weight` and `allowed_sections`. JSON configurations in `config/` are loaded by role ID. Define and validate criteria, weights and sections with the hiring manager for each new role; use section names recognized by the parser.

## Run locally
Use Python 3.10 or later. From the repository root, create and activate a virtual environment, install dependencies with `pip install -r requirements.txt`, set the `HF_TOKEN` environment variable securely, and run `uvicorn app:app --reload`. Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The tokenizer may need network access on first use; scoring requires a working Hugging Face inference service and token. Do not commit tokens.

## API
`GET /health` returns service status and supported matching role IDs. `POST /parse-pdf` accepts a multipart `file` with PDF content type. `POST /parse-url` accepts JSON with `url` and optional `filename`, downloads the PDF and returns extracted text. `POST /score` accepts JSON with integer `role_id` and `resume_text`, and returns the overall score and criterion evidence. Empty text or an unknown role returns an error; text with no matchable sections returns `no_matchable_sections`.

Example `/score` body (synthetic): `{"role_id": 1, "resume_text": "Education\nBSc in Mathematics\nExperience\nUsed Python and SQL to analyze data."}`. The exact similarity values depend on the inference service and input; inspect the returned `evidence` rather than treating a score as a verified fact.

## Data handling and limitations
Scoring sends criterion text and resume chunks to Hugging Face for remote inference. Use synthetic data for testing and assess privacy, consent and deployment controls before processing real resumes. `/parse-url` fetches a supplied URL. PDFs without a text layer return `ocr_required`, not OCR output. Parsing and section detection can fail on unusual layouts; fine-grained splits may lose context, and cosine similarity can produce false positives or false negatives. Human review of the original evidence remains essential.

## Evaluation context
The development report describes a BDA experiment with 15 development diagnostic resumes used during tuning and 20 holdout resumes sampled across model-ranking bands after freezing. It reports Spearman rho = 0.6553 (p = 0.0017) against a human rubric. This small, single-role study uses a proxy rather than real hiring outcomes and reported false negatives. It is historical context, not an independently reproduced benchmark of this repository. Evaluate on representative data for each role and retain human review of evidence and decisions.
