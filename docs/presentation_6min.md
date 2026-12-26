# 6-Minute Presentation Guide — Multi-Agent Support Ticket Automation System

**Total time:** 6:00 (4:30 walkthrough + 1:00 live demo + 0:30 close)  
**Target pace:** ~130 words/minute (calm, clear, pause on key numbers)

## Quick Timing Map

| Time | Segment | What to Show on Screen |
|---|---|---|
| `0:00 – 0:35` | 1. Problem & Goal | `README.md` or `00_overview_and_architecture.ipynb` |
| `0:35 – 1:15` | 2. 6-Agent Architecture | Architecture diagram |
| `1:15 – 1:50` | 3. Data & EDA (`NB 01`) | `notebooks/01_data_preparation_and_eda.ipynb` (EDA chart) |
| `1:50 – 2:30` | 4. ML & Sentiment (`NB 02`) | `notebooks/02_baseline_ml_and_sentiment.ipynb` (model table + chart) |
| `2:30 – 3:10` | 5. RAG with FAISS (`NB 03`) | `notebooks/03_rag_faiss_pipeline.ipynb` (retrieval chart + sample query) |
| `3:10 – 4:00` | 6. LangGraph & Learning (`NB 04`) | `notebooks/04_multi_agent_langgraph_and_learning.ipynb` (demos + feedback) |
| `4:00 – 4:30` | 7. Impact & Metrics (`NB 05`) | `notebooks/05_evaluation_and_business_impact.ipynb` (2×2 dashboard) |
| `4:30 – 5:30` | 8. API & Live UI Demo (`NB 06` + App) | `notebooks/06_fastapi_backend_and_chat_ui.ipynb` + Streamlit (`:8501`) |
| `5:30 – 6:00` | 9. Deployment, Limits & Close | `compose.yaml` / `docker/Dockerfile` |

### Before You Start (30 seconds prep)
- Launch the Streamlit app in a background tab:
  ```powershell
  .\.venv\Scripts\streamlit.exe run app/streamlit_app.py
  ```
- Keep notebooks `00`–`06` open in VS Code tabs (outputs and charts are already saved inside them).
- Open `http://localhost:8501` in a browser tab ready for the `4:30` live demo.

---

## Speaker Script

### 1. Problem & Goal (`0:00 – 0:35`, ~35s)
> "Hi everyone. Today I'm presenting the **Multi-Agent Customer Support Ticket Automation System** for e-commerce.
>
> Support teams spend most of their time answering repetitive tickets—order tracking, refunds, pending payments—while urgent issues like double charges or safety hazards wait in the same queue.
>
> My goal was to build a system that automatically resolves routine tickets with grounded answers, immediately escalates high-risk or angry tickets to the right team, and continuously improves from human feedback—without sending every message to a slow, expensive LLM."

---

### 2. 6-Agent Architecture (`0:35 – 1:15`, ~40s)
*Point to the flow diagram.*
> "Instead of one monolithic prompt, the pipeline uses **six specialized agents** orchestrated with **LangGraph**:
> 1. **Intake Agent** cleans the text, detects intent, runs VADER sentiment, scores urgency, and extracts entities like Order ID and dollar amount.
> 2. **Classification Agent** predicts Category and Priority, computes confidence, and assigns the team and SLA.
> 3. **Retrieval Agent** searches our FAISS vector database for the top 3 matching FAQs, resolved tickets, and learned fixes.
> 4. **Response Agent** drafts a tone-aware, grounded reply—using a local synthesizer by default, with an optional OpenAI `gpt-4o-mini` toggle.
> 5. **Escalation Agent** gates risk using confidence, sentiment, fraud/safety keywords, order value, and RAG similarity to decide `AUTO_RESOLVE` or `ESCALATE`.
> 6. **Learning & Logging Agent** saves every ticket, agent trace, and human correction to SQLite and updates FAISS live."

---

### 3. Data & EDA — Notebook 01 (`1:15 – 1:50`, ~35s)
*Switch to `notebooks/01_data_preparation_and_eda.ipynb` and show the EDA chart.*
> "Starting in Notebook 01, we built a clean dataset of **520 unique synthetic e-commerce tickets** plus **24 curated FAQ entries**.
>
> Zero missing values, zero duplicates, average length about **20 words**. We used a stratified **80/20 split**—**416 training** and **104 held-out test** tickets—so every ML, RAG, and evaluation metric later is measured fairly with no leakage."

---

### 4. Baseline ML & Sentiment — Notebook 02 (`1:50 – 2:30`, ~40s)
*Switch to `notebooks/02_baseline_ml_and_sentiment.ipynb` and show the comparison table & chart.*
> "In Notebook 02, we compared **Logistic Regression** and **Random Forest** using TF-IDF and 5-fold cross-validation.
>
> Logistic Regression came out ahead on CV for both tasks: **100% test accuracy on Category** (4 classes) and **97.1% on Priority** (3 classes).
>
> For sentiment, we used pretrained **VADER** tuned with anger cues. Overall 4-class accuracy is **69.2%**, and more importantly, **Angry-case recall is 100%**—so frustrated customers never slip past escalation. And it runs fast on CPU with no GPU needed."

---

### 5. RAG Pipeline with FAISS — Notebook 03 (`2:30 – 3:10`, ~40s)
*Switch to `notebooks/03_rag_faiss_pipeline.ipynb` and point at the retrieval metrics and sample query.*
> "To prevent hallucinated replies, Notebook 03 builds a **RAG pipeline** with **128-dimensional L2-normalized TF-IDF + SVD embeddings** stored in **FAISS `IndexFlatIP`**.
>
> We indexed **440 documents**—the 24 FAQs plus all 416 resolved training tickets—and re-ranked results using category match and feedback boosts.
>
> On the held-out test set, **Category Hit@1 is 94.2%**, **Hit@3 is 95.2%**, **MRR is 0.947**, and mean top-1 cosine similarity is **0.816**. For example, a query about a failed payment with money deducted pulls `FAQ-PAY-01` right to the top."

---

### 6. LangGraph & Continuous Learning — Notebook 04 (`3:10 – 4:00`, ~50s)
*Switch to `notebooks/04_multi_agent_langgraph_and_learning.ipynb`. Show showcase tickets, then the feedback cell.*
> "Notebook 04 wires all six agents into a LangGraph `StateGraph`. Here are three contrasting showcase runs:
> - **DEMO-1** — a neutral order-tracking request: **AUTO_RESOLVE**, risk `0.12`, routed to Logistics & Delivery.
> - **DEMO-3** — an angry double-charge complaint for `$349 × 2`: **ESCALATE**, risk `1.00`, flagged for Payments & Billing with Priority SLA.
> - **DEMO-5** — an overheating air purifier with a burning smell: **ESCALATE**, risk `1.00`, flagged as a safety hazard for Product Quality.
>
> And the best part is the **continuous learning loop**. When a human corrects a reply, we penalize the old source (`FAQ-PAY-01`, `-0.05`), insert the verified fix live into FAISS—taking it from **440 to 441 docs**—and store a prompt hint for the `Payment` category. The very next query retrieves the **new fix as #1 immediately**, with zero model retraining."

---

### 7. Evaluation & Business Impact — Notebook 05 (`4:00 – 4:30`, ~30s)
*Switch to `notebooks/05_evaluation_and_business_impact.ipynb` and show the 2×2 dashboard.*
> "Across all **104 held-out test tickets** in Notebook 05:
> - **Category Accuracy:** `100%` | **Priority Accuracy:** `96.15%`
> - **Order-ID Grounding:** `100%` | **ROUGE-L:** `0.593` | **BLEU:** `0.424`
> - **Auto-Resolve Rate:** **70.2%** vs. **29.8%** escalated
> - **Average Latency:** **11.4 milliseconds** per ticket—well under our 500 ms target
> - Estimated handling time drops **79.2%**, from **18 minutes down to 3.7 minutes** per ticket."

---

### 8. FastAPI Backend & Live Streamlit Demo (`4:30 – 5:30`, ~60s)
*Briefly flash `notebooks/06_fastapi_backend_and_chat_ui.ipynb` (5s), then switch to Streamlit at `http://localhost:8501` (55s).*
> "Notebook 06 wraps the pipeline in a **FastAPI** backend—`/health`, `/ticket`, `/process`, `/logs/{id}`, `/feedback`, and `/metrics`—all verified via `TestClient`.
>
> Now let's look at the live **Streamlit Console**:"
1. *(15s)* Click **Delivery (Auto-Resolve)** in the sidebar → show the green badge, then expand **Agent Logs** and **RAG Sources**.
2. *(15s)* Click **Product (Escalate - Safety)** → point to risk `1.00`, `ESCALATED TO HUMAN`, and the 2-hour Priority SLA.
3. *(15s)* Scroll to the **Feedback** form → type a short note or correction → submit and show the updated FAISS doc count live.
4. *(10s)* Click **Analytics & Evaluation** and **Ticket & Log Explorer** to show live SQLite persistence.

---

### 9. Deployment, Honest Limits & Close (`5:30 – 6:00`, ~30s)
> "Finally, the repo is organized cleanly into `app/`, `notebooks/`, `data/`, `artifacts/`, `docker/`, and `docs/`, and it's **Docker-ready** via `docker compose up --build` with persistent volumes for SQLite and FAISS.
>
> To be transparent about current limitations: the 520-ticket dataset is synthetic, so real production traffic will be noisier; dense neural embeddings would improve paraphrase recall; and enabling `OPENAI_API_KEY` unlocks more natural phrasing beyond the grounded template synthesizer.
>
> Thank you—I'm happy to take questions."

---

## Quick Q&A Cheat Sheet

- **"Why not send every ticket directly to an LLM?"**  
  Local ML + FAISS + rules give **11.4 ms** latency, minimal cost, deterministic safety/escalation guardrails, and full step-by-step audit logs.
- **"How do you stop bad automated replies?"**  
  Multi-signal escalation (`confidence < 0.60`, angry sentiment, fraud/legal/safety terms, `>= $300` orders, repeat complaints, weak RAG similarity) sends risky cases to humans.
- **"Does feedback retrain the ML models?"**  
  No full retrain needed: feedback immediately boosts/penalizes FAISS scores, indexes the verified resolution into long-term memory, and saves per-category prompt hints.
- **"What's in Docker?"**  
  A slim Python 3.12 container running `app/streamlit_app.py` on port `8501` with non-root `appuser`, a `/_stcore/health` check, and bind mounts for `./data` and `./artifacts`.
