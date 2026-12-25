# Multi-Agent Customer Support Ticket Automation System

An end-to-end **e-commerce customer support intelligence platform** powered by a 6-agent **LangGraph** workflow, **scikit-learn** ticket classifiers, pretrained **VADER** sentiment analysis, **FAISS** Retrieval-Augmented Generation (RAG), **SQLite** persistence with a continuous human-feedback learning loop, an in-notebook **FastAPI** backend, and an interactive **Streamlit** chat console.

---

## Key Features

- **6-Agent LangGraph Orchestration** — Sequential `StateGraph` pipeline handling intake, classification, retrieval, response drafting, escalation gating, and audit logging/learning.
- **ML Classification + Pretrained Sentiment** — TF-IDF + Logistic Regression pipelines for **Category** (`Delivery`, `Payment`, `Product Issue`, `Refund`) and **Priority** (`High`, `Medium`, `Low`), paired with **VADER** sentiment analysis (with optional Hugging Face DistilBERT support) and anger/urgency cues.
- **FAISS RAG Vector Store** — Dense 128-dim L2-normalized TF-IDF + SVD embeddings indexed with `IndexFlatIP` (`441` vectors currently indexed: `24` curated FAQs, `416` resolved training tickets, and `1` learned resolution) with category- and feedback-aware re-ranking.
- **Grounded Response Generation** — Prompt-engineered responses using a local grounded synthesizer by default, with an optional toggle for **OpenAI `gpt-4o-mini`** when `OPENAI_API_KEY` is set.
- **Risk-Based Escalation Engine** — Combines model confidence, angry/negative sentiment, legal/fraud/safety keywords, repeat-contact cues, high-value orders (`>= $300`), ticket complexity, and RAG similarity to decide `AUTO_RESOLVE` vs. `ESCALATE`.
- **3-Tier Memory & Continuous Learning** — Short-term session buffer, FAISS long-term vector memory, and SQLite audit tables (`tickets`, `agent_logs`, `resolutions`, `feedback`) plus persistent `data/prompt_hints.json` hints. Human corrections are indexed live into FAISS and boost/penalize retrieved sources.
- **Interactive Web UI & API** — Full multi-tab Streamlit app (`app/streamlit_app.py`) with chat console, live agent traces, analytics dashboard, and ticket/log explorer, plus in-notebook FastAPI endpoints (`notebooks/06_fastapi_backend_and_chat_ui.ipynb`).

---

## Architecture

```text
Customer Ticket (Streamlit Chat UI / Notebook Console / FastAPI Request)
        │
        ▼
  1. IntakeAgent             -> Text cleaning, intent rules, VADER sentiment, urgency, entity extraction
        ▼
  2. ClassificationAgent     -> Category (4 classes), Priority (3 classes), confidence, team routing & SLA
        ▼
  3. RetrievalAgent (RAG)    -> FAISS IndexFlatIP search over FAQs, resolved tickets & learned fixes
        ▼
  4. ResponseAgent           -> Prompt engineering (context + tone + constraints + hints) -> draft reply
        ▼
  5. EscalationAgent         -> Confidence + sentiment + fraud/safety + value + RAG score -> AUTO_RESOLVE / ESCALATE
        ▼
  6. LearningLoggingAgent    -> Persist ticket/logs/resolution in SQLite & update short-term memory
        │
        ▼
  Human Feedback Loop        -> Boost/penalize FAISS doc scores, index corrected replies & save prompt hints
```

### Team Routing & SLAs

| Category | Assigned Team |
|---|---|
| `Delivery` | Logistics & Delivery Team |
| `Refund` | Refunds & Returns Team |
| `Payment` | Payments & Billing Team |
| `Product Issue` | Product Quality Team |

| Priority | SLA Target |
|---|---|
| `High` | 2 hours (Priority Queue) |
| `Medium` | 12 hours (Standard Queue) |
| `Low` | 24 hours (General Queue) |

---

## Repository Structure

```text
Multi-Agent Support Ticket Automation System/
├── app/
│   └── streamlit_app.py                          # Standalone Streamlit web UI reusing saved artifacts & DB
├── notebooks/
│   ├── 00_overview_and_architecture.ipynb        # Architecture overview & artifact verification
│   ├── 01_data_preparation_and_eda.ipynb         # Synthetic dataset (520 tickets), 24 FAQs, EDA & 80/20 split
│   ├── 02_baseline_ml_and_sentiment.ipynb        # Logistic Regression vs Random Forest + VADER sentiment
│   ├── 03_rag_faiss_pipeline.ipynb               # TF-IDF+SVD embeddings, FAISS IndexFlatIP & Hit@K/MRR eval
│   ├── 04_multi_agent_langgraph_and_learning.ipynb # SQLite DB, 3-tier memory, 6 agents, LangGraph & feedback loop
│   ├── 05_evaluation_and_business_impact.ipynb   # Held-out test evaluation (n=104), metrics & impact dashboard
│   └── 06_fastapi_backend_and_chat_ui.ipynb      # FastAPI REST endpoints (TestClient) & ipywidgets console
├── artifacts/
│   ├── category_model.joblib                     # TF-IDF + LogisticRegression (4 categories)
│   ├── priority_model.joblib                     # TF-IDF + LogisticRegression (3 priorities)
│   ├── rag_embedder.joblib                       # Fitted 128-dim TF-IDF + SVD embedder
│   ├── rag_faiss.index                           # FAISS IndexFlatIP vector index (441 x 128)
│   └── rag_metadata.json                         # Metadata & feedback boosts for indexed documents
├── data/
│   ├── support_tickets.csv                       # Full synthetic dataset (520 rows)
│   ├── train_tickets.csv                         # Training split (416 rows)
│   ├── test_tickets.csv                          # Held-out test split (104 rows)
│   ├── faq_knowledge_base.json                   # Curated e-commerce FAQ entries (24 items)
│   ├── evaluation_results.csv                    # Per-ticket held-out evaluation output (104 rows)
│   ├── scorecard.csv                             # Summary benchmark scorecard (12 metrics)
│   ├── prompt_hints.json                         # Learned per-category prompt strategy hints
│   └── support_platform.db                       # SQLite database (tickets, agent_logs, resolutions, feedback)
├── docker/
│   └── Dockerfile                                # Container image for the Streamlit app
├── docs/
│   └── Multi-Agent Support Ticket Automation System.pdf # Project documentation
├── .dockerignore
├── compose.yaml                                  # Docker Compose service & bind-mount config
├── requirements.txt                              # Pinned runtime dependencies
└── README.md
```

---

## Quickstart

### 1. Activate the Virtual Environment (Windows PowerShell)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\.venv\Scripts\Activate.ps1"
```

### 2. Launch the Streamlit Web App

Pre-trained artifacts and data files are already included in `artifacts/` and `data/`, so you can launch the UI right away:

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

The app provides three tabs:
- **Support Chat Console** — Submit custom tickets or click quick sample tickets, inspect live agent traces, retrieved RAG sources, engineered prompts, and submit feedback to update FAISS memory live.
- **Analytics & Evaluation** — Live SQLite KPIs, category/decision and sentiment charts, held-out benchmark scorecard, and top escalation drivers.
- **Ticket & Log Explorer** — Browse persisted tickets and step-by-step agent execution logs from `data/support_platform.db`.

#### Optional: Enable OpenAI LLM Responses

To let `ResponseAgent` call OpenAI (`gpt-4o-mini`) instead of the default local grounded synthesizer, set `OPENAI_API_KEY` before launching and toggle **"Use OpenAI LLM"** in the sidebar:

```powershell
$env:OPENAI_API_KEY = "sk-..."
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

If no key is configured or the request fails, the app falls back automatically to the local grounded synthesizer.

### 3. Run with Docker (Optional)

Requires Docker Desktop (or Docker Engine with Compose). The container serves `app/streamlit_app.py` on port `8501` and bind-mounts `./data` and `./artifacts` so SQLite tickets, `prompt_hints.json`, and live FAISS feedback updates persist across restarts:

```powershell
docker compose up --build
```

Then open `http://localhost:8501`. To enable optional OpenAI responses in Docker, set `OPENAI_API_KEY` in your shell or a local `.env` file before running `docker compose up --build`.

To stop the container:

```powershell
docker compose down
```

### 4. Re-Run the Notebook Pipeline (Optional)

To regenerate all datasets, models, FAISS index, database records, and evaluation reports from scratch, execute the notebooks sequentially:

1. `notebooks/00_overview_and_architecture.ipynb`
2. `notebooks/01_data_preparation_and_eda.ipynb`
3. `notebooks/02_baseline_ml_and_sentiment.ipynb`
4. `notebooks/03_rag_faiss_pipeline.ipynb`
5. `notebooks/04_multi_agent_langgraph_and_learning.ipynb`
6. `notebooks/05_evaluation_and_business_impact.ipynb`
7. `notebooks/06_fastapi_backend_and_chat_ui.ipynb`

---

## Benchmark Evaluation Scorecard

Results recorded in [`data/scorecard.csv`](data/scorecard.csv) from the held-out test split (`n = 104`, Notebook `05`):

| Dimension | Metric | Value | Target | Status |
|---|---|---|---|---|
| Classification | Category Accuracy (Test) | 100.00% | > 85% | PASS |
| Classification | Priority Accuracy (Test) | 96.15% | > 80% | PASS |
| Retrieval (RAG) | Category Hit@3 | 95.19% | > 90% | PASS |
| Retrieval (RAG) | Intent Hit@3 / MRR | 95.19% / 0.952 | High | PASS |
| Retrieval (RAG) | Mean Top-1 Cosine Sim | 0.816 | > 0.45 | PASS |
| Response Quality | BLEU (smoothed) | 0.424 | Higher is better | OK |
| Response Quality | ROUGE-1 / ROUGE-2 / ROUGE-L | 0.630 / 0.591 / 0.593 | Higher is better | OK |
| Response Quality | Order-ID Grounding Rate | 100.00% | > 90% | PASS |
| Operations | Auto-Resolve Rate | 70.19% | >= 50% | PASS |
| Operations | Escalation Rate | 29.81% | <= 50% | PASS |
| Operations | Avg Pipeline Latency | 11.9 ms | < 500 ms | PASS |
| Business Impact | Est. Time Reduction | 79.2% (18m -> 3.7m) | 40%–70% | PASS |

> **Note:** The ticket dataset (`520` unique tickets) is synthetic, so benchmark scores reflect performance on that controlled split rather than noisy production traffic.

---

## FastAPI Endpoints (`notebooks/06_fastapi_backend_and_chat_ui.ipynb`)

Notebook `06` defines and tests the following REST endpoints via FastAPI `TestClient`:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check API & artifact health status |
| `POST` | `/ticket` | Submit a new support ticket |
| `GET` | `/ticket/{ticket_id}` | Retrieve stored ticket details |
| `POST` | `/process` | Run the full 6-agent pipeline on a ticket |
| `GET` | `/logs/{ticket_id}` | Retrieve step-by-step agent execution logs |
| `POST` | `/feedback` | Submit human feedback & trigger FAISS/hint updates |
| `GET` | `/metrics` | Fetch live SQLite operational metrics |

---

## Tech Stack

Verified in the local `.venv` (**Python 3.12.16**):

- **Orchestration:** `langgraph` (`1.3.6`)
- **ML & NLP:** `scikit-learn` (`1.10.0`), `vaderSentiment` (`3.3.2`), `scipy` (`1.18.1`), `joblib` (`1.6.0`)
- **Vector Search (RAG):** `faiss-cpu` (`1.16.1`)
- **Data & Storage:** `pandas` (`3.1.2`), `numpy` (`2.5.5`), SQLite (`sqlite3`)
- **UI & API:** `streamlit` (`1.69.0`), `fastapi` (`0.168.4`), `pydantic` (`2.14.4`), `ipywidgets` (`8.1.9`)
