"""FastAPI entry point for the AI Conversational Intelligence & Agentic Customer Support Platform."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select

from app.agent_graph import run_support_agent
from app.clustering import analyze_conversation_clusters
from app.config import settings
from app.database import (
    ConversationLog,
    Order,
    SupportTicket,
    get_db_session,
    init_db,
    seed_database,
)
from app.evaluator import run_evaluation_suite
from app.intent_router import intent_router
from app.rag_engine import rag_engine
from app.schemas import (
    AnalyticsClustersResponse,
    ChatRequest,
    ChatResponse,
    EvaluateRequest,
    EvaluateResponse,
    HealthResponse,
    IntentPredictRequest,
    IntentPredictResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize DB, seed defaults if empty, and warm up NLP & FAISS models on startup."""
    init_db()
    seed_database()
    intent_router.load(auto_train=True)
    rag_engine.load_index(auto_build=True)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-ready backend combining Scikit-learn intent routing, "
        "Sentence-Transformers semantic clustering, FAISS RAG, stateful LangGraph orchestration, "
        "and automated evaluation metrics."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.CORS_ORIGINS),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", tags=["root"])
def root() -> dict[str, str]:
    """Service overview banner."""
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "ui": "/ui",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/ui", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the built-in HTML/CSS/JS intelligence console."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Report service, database, intent classifier, FAISS index, and LLM readiness."""
    db_ready = False
    total_logs = 0
    total_orders = 0
    total_tickets = 0
    try:
        with get_db_session() as session:
            total_logs = int(session.scalar(select(func.count(ConversationLog.id))) or 0)
            total_orders = int(session.scalar(select(func.count(Order.order_id))) or 0)
            total_tickets = int(session.scalar(select(func.count(SupportTicket.ticket_id))) or 0)
        db_ready = True
    except Exception:
        db_ready = False

    overall = "healthy" if (db_ready and intent_router.is_ready and rag_engine.is_ready) else "degraded"
    return HealthResponse(
        status=overall,
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database_ready=db_ready,
        intent_router_ready=intent_router.is_ready,
        rag_engine_ready=rag_engine.is_ready,
        embedding_backend=rag_engine.embedding_backend,
        llm_mode="openai" if settings.OPENAI_API_KEY else "deterministic_grounded_fallback",
        indexed_chunks=len(rag_engine.chunks),
        total_logs=total_logs,
        total_orders=total_orders,
        total_tickets=total_tickets,
    )


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["agent"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Run the stateful LangGraph customer support agent and persist trace to SQL."""
    try:
        result = run_support_agent(
            session_id=payload.session_id,
            customer_id=payload.customer_id,
            message=payload.message,
        )
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/v1/intent/predict", response_model=IntentPredictResponse, tags=["nlp"])
def predict_intent(payload: IntentPredictRequest) -> IntentPredictResponse:
    """Classify customer message intent and assign a support routing queue."""
    try:
        prediction = intent_router.predict(payload.text)
        return IntentPredictResponse(**prediction)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Intent prediction failed: {exc}") from exc


@app.post("/api/v1/rag/query", response_model=RAGQueryResponse, tags=["rag"])
def query_rag(payload: RAGQueryRequest) -> RAGQueryResponse:
    """Run direct FAISS semantic retrieval and generate a grounded policy answer."""
    start = time.perf_counter()
    try:
        result = rag_engine.query(payload.query, top_k=payload.top_k)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RAGQueryResponse(**result, latency_ms=latency_ms)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc


@app.get("/api/v1/analytics/clusters", response_model=AnalyticsClustersResponse, tags=["analytics"])
def get_clusters(
    num_clusters: int = Query(default=settings.DEFAULT_CLUSTERS, ge=2, le=15),
    algorithm: str = Query(default="kmeans", pattern="^(kmeans|hdbscan)$"),
) -> AnalyticsClustersResponse:
    """Cluster historical SQL conversation logs to surface recurring and emerging issues."""
    try:
        analytics = analyze_conversation_clusters(num_clusters=num_clusters, algorithm=algorithm)
        return AnalyticsClustersResponse(**analytics)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Clustering analytics failed: {exc}") from exc


@app.post("/api/v1/evaluate", response_model=EvaluateResponse, tags=["evaluation"])
def evaluate_system(payload: EvaluateRequest | None = None) -> EvaluateResponse:
    """Execute automated evaluation suite and store summary metrics in SQL."""
    run_e2e = True if payload is None else payload.run_agent_e2e
    try:
        report = run_evaluation_suite(run_agent_e2e=run_e2e, persist_to_db=True)
        return EvaluateResponse(**report)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
