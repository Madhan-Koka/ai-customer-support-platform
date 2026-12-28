"""Pydantic v2 request and response schemas for the REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, examples=["sess-demo-001"])
    customer_id: str = Field(..., min_length=1, max_length=64, examples=["CUST-101"])
    message: str = Field(..., min_length=1, max_length=4000, examples=["Where is my order ORD-1001 and can I get a refund?"])


class RetrievedSource(BaseModel):
    source: str
    title: str
    score: float
    snippet: str


class ChatResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    route_queue: str
    tools_used: list[str]
    retrieved_sources: list[RetrievedSource]
    needs_escalation: bool = False
    latency_ms: float


class IntentPredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000, examples=["My package is delayed and tracking is stuck"])


class IntentPredictResponse(BaseModel):
    text: str
    intent: str
    confidence: float
    route_queue: str
    low_confidence_fallback: bool
    top_predictions: list[dict[str, float | str]]


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["How long do credit card refunds take?"])
    top_k: int = Field(default=3, ge=1, le=10)


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[RetrievedSource]
    embedding_backend: str
    grounded_prompt: str
    latency_ms: float


class ClusterSummary(BaseModel):
    cluster_id: int
    label: str
    size: int
    share_pct: float
    top_keywords: list[str]
    dominant_intent: str
    escalation_rate: float
    sample_messages: list[str]


class AnalyticsClustersResponse(BaseModel):
    total_logs: int
    num_clusters: int
    embedding_backend: str
    clusters: list[ClusterSummary]
    intent_distribution: dict[str, int]
    queue_distribution: dict[str, int]
    emerging_issues: list[dict[str, Any]]
    avg_latency_ms: float


class EvaluateRequest(BaseModel):
    run_agent_e2e: bool = Field(
        default=True,
        description="When true, runs the full LangGraph agent pipeline for grounding, latency, and E2E success rate.",
    )


class EvaluateSampleDetail(BaseModel):
    query: str
    expected_intent: str
    predicted_intent: str
    intent_correct: bool
    expected_source: str | None
    top_source: str | None
    retrieval_hit: bool
    grounding_score: float
    hallucination_flagged: bool
    latency_ms: float
    e2e_success: bool


class EvaluateResponse(BaseModel):
    precision_macro: float
    recall_macro: float
    f1_macro: float
    retrieval_relevance: float
    hallucination_rate: float
    avg_latency_ms: float
    end_to_end_success_rate: float
    total_samples: int
    details: list[EvaluateSampleDetail]


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database_ready: bool
    intent_router_ready: bool
    rag_engine_ready: bool
    embedding_backend: str
    llm_mode: str
    indexed_chunks: int
    total_logs: int
    total_orders: int
    total_tickets: int
