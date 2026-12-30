"""FastAPI backend + live Swagger UI for the Multi-Agent Customer Support Platform.

Run locally:
    .venv/Scripts/uvicorn.exe app.api:app --host 0.0.0.0 --port 8000

Endpoints:
    - Swagger UI:    http://localhost:8000/docs
    - ReDoc:         http://localhost:8000/redoc
    - OpenAPI JSON:  http://localhost:8000/openapi.json
"""

from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.streamlit_app import (
    CAT_MODEL_PATH,
    DB_PATH,
    FAISS_EMB_PATH,
    FAISS_INDEX_PATH,
    FAISS_META_PATH,
    HINTS_PATH,
    PRI_MODEL_PATH,
    ClassificationAgent,
    EscalationAgent,
    FAISSVectorStore,
    EmbeddingEngine,
    IntakeAgent,
    LearningLoggingAgent,
    MemoryManager,
    PretrainedSentimentAnalyzer,
    ResponseAgent,
    RetrievalAgent,
    SupportDatabase,
    TicketState,
    _now_iso,
)


def _build_runtime() -> Dict[str, Any]:
    missing = [
        p.name
        for p in (CAT_MODEL_PATH, PRI_MODEL_PATH, FAISS_INDEX_PATH, FAISS_META_PATH, FAISS_EMB_PATH)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing artifacts: {', '.join(missing)}. Run notebooks 01 -> 03 first to generate them."
        )

    # rag_embedder.joblib was pickled from notebook 03 as __main__.EmbeddingEngine
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "EmbeddingEngine"):
        setattr(main_mod, "EmbeddingEngine", EmbeddingEngine)

    cat_model = joblib.load(CAT_MODEL_PATH)
    pri_model = joblib.load(PRI_MODEL_PATH)
    sentiment_engine = PretrainedSentimentAnalyzer(use_hf=False)
    vector_store = FAISSVectorStore.load(FAISS_INDEX_PATH, FAISS_META_PATH, FAISS_EMB_PATH)
    db = SupportDatabase(DB_PATH)
    memory = MemoryManager(vector_store=vector_store, db=db, hints_path=HINTS_PATH)

    intake_agent = IntakeAgent(sentiment_engine)
    clf_agent = ClassificationAgent(cat_model, pri_model)
    ret_agent = RetrievalAgent(vector_store, top_k=3)
    resp_agent = ResponseAgent(memory)
    esc_agent = EscalationAgent(sim_threshold=0.28)
    learn_agent = LearningLoggingAgent(db, memory)

    def node_intake(s):
        o, l = intake_agent.run(s["raw_text"], supplied_order_id=s.get("supplied_order_id"))
        return {"intake": o, "agent_logs": list(s.get("agent_logs", [])) + [l]}

    def node_clf(s):
        o, l = clf_agent.run(
            s["intake"]["cleaned_text"],
            s["intake"]["urgency"],
            s["intake"]["sentiment"]["label"],
        )
        return {"classification": o, "agent_logs": list(s["agent_logs"]) + [l]}

    def node_ret(s):
        o, l = ret_agent.run(s["raw_text"], category_hint=s["classification"]["category"])
        return {"retrieval": o, "agent_logs": list(s["agent_logs"]) + [l]}

    def node_resp(s):
        o, l = resp_agent.run(
            s["raw_text"],
            s["intake"],
            s["classification"],
            s["retrieval"]["retrieved_docs"],
            s["session_id"],
            use_openai=s.get("use_openai", False),
        )
        return {"response": o, "agent_logs": list(s["agent_logs"]) + [l]}

    def node_esc(s):
        o, l = esc_agent.run(
            s["raw_text"],
            s["intake"],
            s["classification"],
            s["retrieval"],
            conf_threshold=s.get("conf_threshold", 0.60),
            high_value_usd=s.get("high_value_usd", 300.0),
        )
        return {"escalation": o, "agent_logs": list(s["agent_logs"]) + [l]}

    def node_log(s):
        o, l = learn_agent.run(s)
        return {"persistence": o, "agent_logs": list(s["agent_logs"]) + [l]}

    wf = StateGraph(TicketState)
    wf.add_node("intake", node_intake)
    wf.add_node("classification", node_clf)
    wf.add_node("retrieval", node_ret)
    wf.add_node("response", node_resp)
    wf.add_node("escalation", node_esc)
    wf.add_node("learning_logging", node_log)
    wf.add_edge(START, "intake")
    wf.add_edge("intake", "classification")
    wf.add_edge("classification", "retrieval")
    wf.add_edge("retrieval", "response")
    wf.add_edge("response", "escalation")
    wf.add_edge("escalation", "learning_logging")
    wf.add_edge("learning_logging", END)

    return {
        "graph": wf.compile(),
        "db": db,
        "vector_store": vector_store,
        "learn_agent": learn_agent,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = _build_runtime()
    yield


def _get_runtime() -> Dict[str, Any]:
    return app.state.runtime


app = FastAPI(
    title="Multi-Agent Customer Support Intelligence Platform API",
    version="1.0.0",
    description=(
        "FastAPI backend for the 6-agent LangGraph customer support automation pipeline "
        "(Intake, Classification, FAISS RAG Retrieval, Response, Risk-Gated Escalation, "
        "and SQLite Learning/Logging). Interactive Swagger UI is served at `/docs`."
    ),
    lifespan=lifespan,
)


class TicketSubmitRequest(BaseModel):
    ticket_id: Optional[str] = None
    customer_id: str = "GUEST"
    order_id: Optional[str] = None
    ticket_text: str = Field(..., min_length=5)
    session_id: str = "api-session"


class FeedbackRequest(BaseModel):
    ticket_id: str
    is_correct: bool
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    corrected_response: Optional[str] = None
    comment: str = ""
    reviewer: str = "api_reviewer"


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def api_health() -> Dict[str, Any]:
    rt = _get_runtime()
    return {"status": "ok", "agents": 6, "faiss_docs": rt["vector_store"].index.ntotal}


@app.post("/ticket", tags=["Tickets"])
def api_submit_ticket(payload: TicketSubmitRequest) -> Dict[str, Any]:
    rt = _get_runtime()
    tid = payload.ticket_id or f"API-{uuid.uuid4().hex[:8].upper()}"
    rt["db"].upsert_ticket({
        "ticket_id": tid,
        "session_id": payload.session_id,
        "customer_id": payload.customer_id,
        "order_id": payload.order_id,
        "raw_text": payload.ticket_text,
        "status": "RECEIVED",
        "created_at": _now_iso(),
    })
    return {"ticket_id": tid, "status": "RECEIVED"}


@app.get("/ticket/{ticket_id}", tags=["Tickets"])
def api_get_ticket(ticket_id: str) -> Dict[str, Any]:
    rt = _get_runtime()
    row = rt["db"].get_ticket(ticket_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return row


@app.post("/process", tags=["Tickets"])
def api_process_ticket(payload: TicketSubmitRequest) -> Dict[str, Any]:
    rt = _get_runtime()
    tid = payload.ticket_id or f"LIVE-{uuid.uuid4().hex[:8].upper()}"
    res = rt["graph"].invoke({
        "ticket_id": tid,
        "session_id": payload.session_id,
        "customer_id": payload.customer_id,
        "supplied_order_id": payload.order_id,
        "raw_text": payload.ticket_text,
        "use_openai": False,
        "conf_threshold": 0.60,
        "high_value_usd": 300.0,
        "agent_logs": [],
    })
    return {
        "ticket_id": res["ticket_id"],
        "category": res["classification"]["category"],
        "priority": res["classification"]["priority"],
        "assigned_team": res["classification"]["assigned_team"],
        "confidence_score": res["classification"]["confidence_score"],
        "sentiment": res["intake"]["sentiment"]["label"],
        "decision": res["escalation"]["decision"],
        "escalation_reasons": res["escalation"]["escalation_reasons"],
        "final_response": res["response"]["response_text"],
        "rag_sources": [d["doc_id"] for d in res["retrieval"]["retrieved_docs"]],
        "processing_ms": res["persistence"]["total_pipeline_ms"],
    }


@app.get("/logs/{ticket_id}", tags=["Audit"])
def api_get_logs(ticket_id: str) -> Dict[str, Any]:
    rt = _get_runtime()
    logs: List[Dict[str, Any]] = rt["db"].get_logs(ticket_id)
    if not logs:
        raise HTTPException(status_code=404, detail="No logs found")
    return {"ticket_id": ticket_id, "step_count": len(logs), "logs": logs}


@app.post("/feedback", tags=["Feedback"])
def api_feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    rt = _get_runtime()
    try:
        result = rt["learn_agent"].record_feedback(
            ticket_id=payload.ticket_id,
            is_correct=payload.is_correct,
            corrected_response=payload.corrected_response,
            comment=payload.comment,
            reviewer=payload.reviewer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    if payload.rating is not None:
        with rt["db"]._connect() as conn:
            conn.execute(
                "UPDATE feedback SET rating = ? WHERE feedback_id = ?",
                (payload.rating, result["feedback_id"]),
            )
    result["is_correct"] = payload.is_correct
    return result


@app.get("/metrics", tags=["System"])
def api_metrics() -> Dict[str, Any]:
    rt = _get_runtime()
    return rt["db"].get_stats()
