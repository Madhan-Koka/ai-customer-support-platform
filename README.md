# AI Conversational Intelligence & Agentic Customer Support Platform

A production-ready Python backend built with **FastAPI**, **SQLAlchemy (SQLite/PostgreSQL)**, **Scikit-learn**, **Sentence-Transformers**, **FAISS**, and **LangGraph**. It classifies customer intent, discovers emerging issues via semantic clustering, answers policy/FAQ questions using Retrieval-Augmented Generation (RAG), executes multi-step SQL-backed tools via a stateful LangGraph agent, and tracks quality with an automated evaluation pipeline.

> **Zero Paid API Keys Required:** Runs completely locally out of the box using a smart deterministic grounded response generator. Set `OPENAI_API_KEY` in `.env` at any time to switch seamlessly to live OpenAI generation.

---

## Architecture & Folder Structure

```text
ai-customer-support-platform/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI entry point, CORS, lifespan warmup, REST endpoints
│   ├── config.py            # Environment config, paths, model names, thresholds
│   ├── database.py          # SQLAlchemy schema (SQLite/Postgres) & idempotent seed data
│   ├── intent_router.py     # TF-IDF + LogisticRegression/LinearSVC classifier & queue router
│   ├── clustering.py        # Sentence-Transformers + KMeans/HDBSCAN analytics on SQL logs
│   ├── rag_engine.py        # Markdown chunking, embeddings, FAISS IndexFlatIP & grounded RAG
│   ├── agent_graph.py       # Stateful LangGraph workflow + SQL tools + MemorySaver
│   ├── evaluator.py         # Automated Precision/Recall/F1, hit-rate, grounding & latency suite
│   └── schemas.py           # Pydantic v2 request/response schemas
├── data/
│   ├── knowledge_base/      # Policy & FAQ markdown docs indexed into FAISS
│   │   ├── refund_policy.md
│   │   ├── shipping_faq.md
│   │   ├── troubleshooting_guide.md
│   │   └── billing_and_account.md
│   └── intent_training.csv  # Labeled dataset for intent classification
├── scripts/
│   └── seed_and_train.py    # One-command DB seed, intent training & FAISS index build
├── tests/
│   └── test_pipeline.py     # Pytest suite verifying API, router, RAG, tools & agent
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` if you want to configure `OPENAI_API_KEY` or a PostgreSQL `DATABASE_URL`.

### 2. Seed the database, train the intent classifier & build the FAISS index

```bash
python scripts/seed_and_train.py
```

This creates:
- `data/support_platform.db` with customers, 10 realistic orders (`ORD-1001`–`ORD-1010`), 36 historical chat logs, 6 support tickets, and synced policy metadata
- `artifacts/intent_router.joblib` (TF-IDF + LogisticRegression pipeline)
- `artifacts/kb_faiss.index` and `artifacts/kb_metadata.json` (FAISS `IndexFlatIP` vector index)

> **Offline Resilience:** The embedding provider loads `sentence-transformers/all-MiniLM-L6-v2` by default. If the machine is offline and the Hugging Face model isn't cached yet, it automatically falls back to a persisted TF-IDF + SVD normalized dense encoder inside FAISS, reporting the active backend in `/api/v1/health`.

### 3. Start the FastAPI server

```bash
uvicorn app.main:app --reload
```

Open the web console and API docs at:
- **Web UI Console:** http://127.0.0.1:8000/ui
- **Swagger UI:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/v1/health

---

## Run with Docker

### Option A: Docker Compose (Recommended)

```bash
docker compose up --build
```

Open:
- **Simple Chat UI:** http://127.0.0.1:8000/ui
- **Swagger API Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/v1/health

To run in the background or stop:
```bash
docker compose up -d --build
docker compose down
```

### Option B: Plain Docker

```bash
docker build -t ai-customer-support-platform .
docker run -d --name support-api -p 8000:8000 -v support_storage:/app/storage ai-customer-support-platform
```

*(Optional)* Pass `-e OPENAI_API_KEY=sk-...` (or put it in `.env` when using Docker Compose) to enable live OpenAI generation.

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service, DB, classifier, FAISS index & LLM readiness check |
| `POST` | `/api/v1/chat` | Runs full LangGraph agent workflow (intent -> RAG -> tools -> reply -> SQL log) |
| `POST` | `/api/v1/intent/predict` | Standalone intent classification & support queue routing |
| `POST` | `/api/v1/rag/query` | Direct FAISS semantic retrieval + grounded policy answer |
| `GET` | `/api/v1/analytics/clusters` | Semantic clustering (`kmeans` or `hdbscan`) & SQL aggregations |
| `POST` | `/api/v1/evaluate` | Runs automated evaluation suite & persists metrics in SQL |

### Example `curl` Requests

**Chat with LangGraph Agent (Order Lookup + Refund Check):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"sess-01","customer_id":"CUST-101","message":"I want a refund for order ORD-1001"}'
```

**Intent Prediction:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/intent/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"My mobile app keeps crashing after updating"}'
```

**Direct RAG Query:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"How long do credit card refunds take?","top_k":3}'
```

**Clustering Analytics:**
```bash
curl "http://127.0.0.1:8000/api/v1/analytics/clusters?num_clusters=5&algorithm=kmeans"
```

**Run Evaluation Suite:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{"run_agent_e2e":true}'
```

---

## LangGraph Workflow

```text
START
  └─▶ classify_intent_node   (TF-IDF + Scikit-learn + escalation safeguard)
        └─▶ retrieve_rag_node (FAISS semantic search over policy docs)
              ├─▶ tool_execution_node      (conditional: order/refund/escalation)
              │     └─▶ synthesize_response_node
              └─▶ synthesize_response_node (direct when no tool is needed)
                    └─▶ log_interaction_node (persists trace & latency to SQL)
                          └─▶ END
```

---

## Seeded Test Orders

| Order ID | Status | Amount | Expected Refund Outcome |
| :--- | :--- | ---: | :--- |
| `ORD-1001` | `delivered` (8 days ago) | $199.99 | Eligible for full refund |
| `ORD-1002` | `shipped` | $149.00 | Cannot refund while in transit |
| `ORD-1003` | `delivered` (10 days ago) | $629.00 | High-value (>$500) -> human escalation |
| `ORD-1004` | `processing` | $289.50 | Can be cancelled before shipment |
| `ORD-1005` | `delivered` (gift card) | $100.00 | Non-refundable digital item |
| `ORD-1006` | `delivered` (37 days ago) | $89.99 | Store credit or exchange only (31–45 days) |
| `ORD-1007` | `delivered` (60 days ago) | $179.00 | Outside 45-day window |
| `ORD-1009` | `cancelled` | $119.00 | Auto-refund in 3–5 business days |

---

## Running Tests

```bash
pytest -v
```
