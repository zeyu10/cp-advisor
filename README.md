# CP Advisor — Algorithm Contest Recommendation & Pass-Prediction Advisor

CP Advisor is a full-stack AI study assistant for algorithm-contest learners. A learner enters a Codeforces handle (optional), a target algorithm tag, a rating and a difficulty band. The application:

1. **Predicts** the probability that the learner solves each candidate problem with a trained data-mining model.
2. **Retrieves** grounded study guidance from a document collection of CP-Algorithms pages and curated guides using a RAG pipeline.
3. **Plans, calls tools and acts** through a LangGraph agent: it calls the prediction API, the retrieval pipeline, saves a 7-day study plan and generates a Markdown practice report.
4. **Stores** requests, predictions, answers, plans, reports and feedback in MongoDB and exposes everything through a FastAPI backend and a React frontend, deployed with Docker Compose.

## 1. Repository structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app factory, lifespan, routers
│   │   ├── config.py               # environment-driven settings
│   │   ├── schemas.py              # Pydantic request/response models
│   │   ├── routes/                 # core, rag, agent, records endpoints
│   │   ├── agent/                  # LangGraph workflow, tools, Gemini client, prompts, offline fallback
│   │   ├── rag/                    # chunking, fastembed embeddings, Qdrant store, pipeline, prompts
│   │   ├── model/                  # shared feature engineering, predictor, problem catalogue
│   │   └── database/               # Motor client (+mongomock local fallback), repositories
│   ├── tests/                      # pytest integration tests (offline modes)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/                        # React application (six study and insights pages)
│   ├── package.json                # Vite build and development scripts
│   ├── nginx.conf                  # Static app + same-origin backend proxy
│   └── Dockerfile                  # Multi-stage React build and Nginx runtime
├── submission/
│   ├── DSC2409006_SWE402_Assignment.pdf          # cover page + marking rubric
│   ├── DSC2409006_SWE402_Jupyter_Notebook.ipynb  # executed notebook
│   ├── DSC2409006_SWE402_Report.pdf              # report
│   └── DSC2409006_SWE402_Demo_Video.mp4          # demonstration video
├── scripts/
│   ├── scrape_codeforces.py        # rate-limited Codeforces API collection (resumable)
│   ├── fetch_documents.py          # downloads 26 CP-Algorithms pages
│   ├── prepare_documents.py        # HTML -> clean text -> heading-aware chunks
│   ├── build_dataset.py            # cleaning, leak-free point-in-time features, negative sampling
│   ├── evaluate_rag.py             # RAG evaluation on 9 test questions
│   └── e2e_check.py                # end-to-end smoke check against running services
├── data/
│   ├── raw/                        # Codeforces API cache (large user files git-ignored)
│   ├── documents/                  # raw HTML, curated guides, cleaned markdown
│   ├── processed/                  # parquet datasets, chunks.jsonl, catalog, profiles
│   ├── eval/                       # rag_eval_results.json, e2e_results.json
│   └── insights/                   # insights.json + figures for the dashboard
├── models/
│   ├── problem_success_model.joblib
│   └── model_metadata.json
├── docker-compose.yml              # pulls published images, starts frontend+backend+mongodb+qdrant
├── docker-compose.build.yml        # optional local-build override
├── .env.example                    # template – copy to .env (never commit .env)
├── requirements-dev.txt            # notebook / data scripts dependencies
└── README.md
```

## 2. Architecture

```text
Browser
  │  HTTP
  ▼
[frontend container :8501]  React UI (Study advisor · Knowledge base · Problem predictor · Plans & history · Model insights · About & API)
  │  REST/JSON
  ▼
[backend container :8000]  FastAPI
  ├── /predict ──────────────► Prediction model (joblib Pipeline: imputer → scaler → XGBoost classifier)
  ├── /rag/query ────────────► RAG pipeline: fastembed MiniLM (384-d) → Qdrant cosine search → answer + [n] citations
  │                                   │                              │
  │                                   │                              └──► [qdrant container :6333]  cp_knowledge_chunks (645 chunks)
  │                                   └──► Google Gemini API (hosted, answer generation when GEMINI_API_KEY is set)
  ├── /agent/chat ───────────► LangGraph StateGraph agent
  │        understand_request → predict_candidates → retrieve_knowledge → act → compose_answer → finalize
  │        tools: predict_problem_success (HTTP POST /predict), retrieve_algorithm_knowledge (RAG),
  │               save_study_plan, generate_practice_report
  └── Motor driver ──────────► [mongodb container :27017]  agent_runs · predictions · rag_queries · plans · reports · feedback
```

All four tiers run in separate Docker containers (`frontend`, `backend`, `mongodb`, `qdrant`); the backend container bundles the model artefact, feature code, chunk corpus and agent because they are lightweight Python modules that share one FastAPI process. Every external dependency (MongoDB, Qdrant, Gemini) is addressed through environment variables.

## 3. Data sources

### 3.1 Structured dataset (Codeforces public API)

Collected by `scripts/scrape_codeforces.py` using the endpoints:

| Endpoint | Use |
| --- | --- |
| `problemset.problems` | problem ratings, topic tags, solved counts (11,612 problems; 11,082 kept after dropping problems without rating/tags) |
| `user.ratedList?activeOnly=true` | pool of 33,823 active rated users for stratified sampling |
| `user.info` | profile features (rating, maxRating, rank) |
| `user.rating` | full rating history (leak-free rating before each first attempt) |
| `user.status` | full submission history per user |

Protocol: 300 eligible active users (≥ 20 valid submissions) stratified over eight rating bands, **one request every ~2.1 s** with exponential back-off and checkpoint/resume. Cleaned, leak-free modelling table: **216,056 (user, problem) records** from **300 users** and **10,229 problems** (time range Jun 2015 – Dec 2026), including 75,182 attempted pairs and 140,874 sampled unattempted negatives (explicit 1 : 2 ratio of accepted anchor to sampled negatives).

### 3.2 Document collection (RAG knowledge base)

* **26 CP-Algorithms pages** (dynamic programming, graphs, data structures, binary/ternary search, strings, number theory, combinatorics) — license **CC BY-SA 4.0**, attribution and URL kept in every chunk's metadata. Downloaded by `scripts/fetch_documents.py`.
* **7 curated guides** written for this project (original text, CC BY 4.0): interval DP and complexity, debugging checklist / array out-of-bounds causes, graph-algorithm selection (Dijkstra applicability), study-planning guide, contest rules & fair play summary, Codeforces tag reference, reading constraints for complexity.

Preprocessing (`scripts/prepare_documents.py`): HTML navigation/scripts removed; headings, paragraphs, lists, tables and code blocks preserved; boilerplate removed; heading-aware chunking **600–1,000 characters (target 900), 150-character overlap, minimum 100 characters** → **645 chunks** stored in `data/processed/chunks.jsonl` with `source_title`, `source_url`, `section`, `license`, `author`, `tags` metadata.

## 4. Quick start with Docker (recommended)

Prerequisites: Docker Desktop / Docker Engine with Compose v2.

```bash
# 1. Configure environment variables (never commit .env)
cp .env.example .env
# edit .env only if needed: set GEMINI_API_KEY to enable hosted Gemini
# (the offline fallback works without it; DOCKERHUB_USER is set to zeyu10 by default)

# 2. Pull the published frontend/backend images and start all four containers
docker compose up -d

# 3. Wait for healthy containers
docker compose ps
```

| Service | URL |
| --- | --- |
| React frontend | [http://localhost:8501](http://localhost:8501) |
| FastAPI backend (Swagger UI) | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Backend health | [http://localhost:8000/health](http://localhost:8000/health) |
| MongoDB | [mongodb://localhost:27017](mongodb://localhost:27017) |
| Qdrant dashboard / API | [http://localhost:6333/dashboard](http://localhost:6333/dashboard) |

To stop: `docker compose down` (add `-v` to also delete the MongoDB/Qdrant volumes).

The published frontend image is the React/Vite build served by Nginx on port 8501; by default the Compose stack pulls both published images. To run this React version from source, build the local images with the override below.

### 4.1 Docker Hub images

| Image | Link |
| --- | --- |
| Backend | [https://hub.docker.com/r/zeyu10/cp-advisor-backend](https://hub.docker.com/r/zeyu10/cp-advisor-backend) |
| Frontend | [https://hub.docker.com/r/zeyu10/cp-advisor-frontend](https://hub.docker.com/r/zeyu10/cp-advisor-frontend) |

Build and publish (after `docker login`):

```bash
docker build -f backend/Dockerfile  -t zeyu10/cp-advisor-backend:latest  .
docker build -f frontend/Dockerfile -t zeyu10/cp-advisor-frontend:latest .
docker push zeyu10/cp-advisor-backend:latest
docker push zeyu10/cp-advisor-frontend:latest
```

For a local build without pushing (still uses `docker-compose.yml`):

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

The backend image pre-downloads the embedding model (`sentence-transformers/all-MiniLM-L6-v2` via fastembed) at build time; on first start the backend waits for Qdrant and ingests the bundled `chunks.jsonl` automatically (idempotent). MongoDB data and Qdrant vectors persist in named volumes.

## 5. Local development (without Docker)

Requires Python 3.12 and Node.js 20+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt -r requirements-dev.txt
npm --prefix frontend install
```

For local runs, set `MONGODB_URI` and `QDRANT_URL` to empty in `.env` (or leave them unset) to use the built-in **mongomock** fallback and **embedded Qdrant** storage under `data/qdrant_local/` (no external services needed). If you copied `.env.example`, clear those two values first. Without `GEMINI_API_KEY` the agent runs a deterministic rule-based planner and the RAG pipeline uses extractive answers with the same citations; the UI shows `Offline AI` / `Offline mode` and the backend mode `offline_extractive`.

```powershell
# Terminal 1 – backend (from repository root)
.venv\Scripts\python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# Terminal 2 – frontend
$env:BACKEND_URL="http://127.0.0.1:8000"
npm --prefix frontend run dev
```

With real services (optional, without Docker): set `MONGODB_URI=mongodb://localhost:27017`, `QDRANT_URL=http://localhost:6333`, `GEMINI_API_KEY=...` in `.env`.

### 5.1 Reproducing the data, notebook, model and evaluation

Run from the repository root with the venv active:

```bash
python scripts/scrape_codeforces.py --users 300 --reserve 120 --delay 2.1   # ~25–35 min, resumable
python scripts/fetch_documents.py                                          # download CP-Algorithms pages
python scripts/prepare_documents.py                                        # clean + chunk -> 645 chunks
python scripts/build_dataset.py --neg-ratio 2 --neg-window 150             # cleaned, leak-free dataset
python -m jupyter nbconvert --to notebook --execute --inplace submission/DSC2409006_SWE402_Jupyter_Notebook.ipynb
python scripts/evaluate_rag.py                                             # RAG evaluation + figure
# start backend & frontend, then:
python scripts/e2e_check.py --backend http://127.0.0.1:8000 --frontend http://127.0.0.1:8501
```

## 6. Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Hosted Google Gemini API key. Empty → deterministic offline planner/extractive RAG. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model for planning, synthesis and RAG answers. |
| `GEMINI_FALLBACK_MODELS` | `gemini-flash-lite-latest` | Comma-separated fallback model(s) tried when the primary model returns a temporary 503. |
| `LLM_TEMPERATURE` | `0.15` | Sampling temperature. |
| `MONGODB_URI` | *(empty)* | e.g. `mongodb://mongodb:27017` in Compose. Empty → mongomock fallback. |
| `MONGODB_DB` | `cp_advisor` | Database name. |
| `QDRANT_URL` | *(empty)* | e.g. `http://qdrant:6333` in Compose. Empty → embedded local Qdrant at `QDRANT_LOCAL_PATH`. |
| `QDRANT_LOCAL_PATH` | `data/qdrant_local` | Local storage path used when `QDRANT_URL` is empty. |
| `QDRANT_API_KEY` | *(empty)* | Optional Qdrant Cloud key. |
| `QDRANT_COLLECTION` | `cp_knowledge_chunks` | Qdrant collection name. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | fastembed model (384-d). |
| `FASTEMBED_CACHE_PATH` | *(fastembed default)* | Model cache directory (Docker image uses `/opt/fastembed_cache`). |
| `RAG_TOP_K` | `5` | Default retrieval depth (API accepts 1–10). |
| `RAG_MIN_SCORE` | `0.25` | Minimum cosine similarity; below it the RAG pipeline abstains. |
| `SELF_BASE_URL` | `http://127.0.0.1:8000` | Base URL used by the agent's prediction tool to call `POST /predict`. |
| `BACKEND_URL` | `http://localhost:8000` | Backend URL used by the Vite development proxy. |
| `DOCKERHUB_USER` | `zeyu10` | Namespace used by `docker-compose.yml` for image names. |
| `IMAGE_TAG` | `latest` | Tag used by `docker-compose.yml`. |
| `ALLOWED_ORIGINS` | `*` | CORS origins (comma-separated). |
| `ALLOW_AUTO_SAVE` | `true` | Server-side permission for the plan-saving action tool. |
| `DATA_DIR`, `MODEL_DIR`, `INSIGHTS_DIR`, `REPORTS_DIR` | `./data`, `./models`, ... | Paths overridden in Docker. |

## 7. Backend API (Swagger: `http://localhost:8000/docs`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Component status (model, DB, Qdrant chunks, LLM mode). |
| POST | `/predict` | Prediction model. Saves a prediction record in MongoDB. |
| POST | `/rag/query` | RAG question answering with citations; saves the query. |
| POST | `/rag/retrieve` | Retrieval only (passages + cosine scores). |
| POST | `/agent/chat` | LangGraph agent: plan → predict → retrieve → act → answer. |
| GET | `/agent/tools` | Tool catalogue (prediction, retrieval, two action tools). |
| GET | `/agent/graph` | LangGraph node/edge description. |
| POST | `/plans` · GET `/plans/{user_id}` · GET `/plans/detail/{plan_id}` | Study plan records. |
| GET | `/reports` · GET `/reports/{report_id}` | Practice reports (Markdown). |
| POST | `/feedback` · GET `/feedback` | Learner feedback. |
| GET | `/questions` | Problem catalogue search (`tag`, `min_rating`, `max_rating`, `search`, `limit`). |
| GET | `/history` · GET `/history/{run_id}` | Agent run history and full tool traces. |
| GET | `/predictions` · GET `/rag/history` | Stored prediction and RAG records. |
| GET | `/users/{handle}` | Stored learner profile used for feature enrichment. |
| GET | `/insights/summary` · GET `/insights/figures/{file}` | EDA/model/RAG dashboard data and figures. |
| GET | `/rag/evaluation` · GET `/rag/documents` | RAG evaluation results and document index. |

### 7.1 Sample prediction request and response

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "user_rating": 1800, "problem_rating": 1900, "tag": "dynamic programming",
  "user_tag_acceptance_rate": 0.42, "user_tag_attempt_count": 35, "user_overall_acceptance_rate": 0.61
}'
```

Response (real value from the trained v1.0 model — see `models/model_metadata.json`):

```json
{
  "success_probability": 0.3825,
  "recommendation": "Too Difficult",
  "confidence": "High",
  "model_version": "v1.0"
}
```

### 7.2 Sample agent request

```bash
curl -X POST http://localhost:8000/agent/chat -H "Content-Type: application/json" -d '{
  "handle": "tkt0506tkt", "target_tag": "dynamic programming", "user_rating": 1800,
  "difficulty_min": 1800, "difficulty_max": 2100, "daily_problems": 3, "top_k": 5,
  "save_plan": true, "generate_report": true, "use_llm": true,
  "message": "Target tag: dynamic programming. Please recommend practice problems with explanations."
}'
```

The response contains `plan_steps`, the executed `tool_calls` trace (with timings), ranked `recommendations` (probability, suitability label, confidence, reason), `knowledge` (answer + citations), the saved `study_plan` (items + 7-day schedule), the Markdown `report`, warnings (e.g. cold-start) and the final `answer`. Free-text-only requests are also parsed (handle, rating, difficulty range, tag, daily count).

## 8. Results summary

| Result | Value |
| --- | --- |
| Structured dataset | 216,056 records · 300 users · 10,229 problems · 75,182 attempted pairs + 140,874 sampled negatives |
| Final model | XGBoost (uncalibrated, refit train+val) (selection: highest ROC-AUC on the chronological validation set; sigmoid calibration kept if test Brier improves without ROC-AUC loss > 0.005) |
| Test metrics | ROC-AUC 0.7333 · PR-AUC 0.5925 · F1 0.5824 · accuracy 0.7067 · Brier 0.1961 · log loss 0.5802 |
| Top-K hit rates (test) | Top-3 0.9416 · Top-5 0.9752 · Top-10 0.9955 (random baseline 0.3289) |
| RAG evaluation (9 questions, Gemini answers + LLM judge) | Precision@3 0.958 · Hit@3 100% · grounded 100% · citations/answer 3.0 · keyword coverage 0.896 · LLM-judge relevance 5.00/5 · correct abstention 100% |
| RAG corpus | 33 documents → 645 chunks (min 127, median 781, mean 702.8, max 1045 characters) · fastembed all-MiniLM-L6-v2 (384-d) · Qdrant cosine |
| Agent run (E2E, Docker Compose + Gemini) | handle `tkt0506tkt` · 13 tool calls · plan `6b2a9288cb6a39cb87f2a50f` · report `6b2a9288cb6a39cb87f2a510` · 2302-char Gemini answer · latency 15564 ms |
| E2E checks (Docker Compose stack pulled from Docker Hub: frontend + backend + MongoDB + Qdrant + Gemini) | 35/35 passed in 85.2 s |

Run the notebook for the full tables and figures, and see `submission/DSC2409006_SWE402_Report.pdf` for the complete report.

## 9. Testing

```powershell
# Integration tests (offline, mongomock + embedded Qdrant; skipped if model artefacts are missing)
.venv\Scripts\python -m pytest backend/tests -q

# End-to-end check against running services (writes data/eval/e2e_results.json)
.venv\Scripts\python scripts\e2e_check.py
```

Latest end-to-end run: **35/35 checks passed in 85.2 s on the Docker Compose stack (Docker Desktop, images pulled from Docker Hub; agent latency 15564 ms, mode `gemini`)**.

## 10. License

This project is released under the [MIT License](LICENSE).
