"""Pytest verification suite covering API endpoints, intent routing, RAG, clustering, and agent flow."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.agent_graph import check_refund_eligibility, lookup_order, run_support_agent
from app.database import seed_database
from app.intent_router import intent_router
from app.main import app
from app.rag_engine import rag_engine


@pytest.fixture(scope="session", autouse=True)
def setup_artifacts() -> None:
    seed_database()
    intent_router.train(save=True)
    rag_engine.build_index()


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["database_ready"] is True
    assert data["intent_router_ready"] is True
    assert data["rag_engine_ready"] is True
    assert data["indexed_chunks"] > 0
    assert data["total_orders"] >= 10


def test_ui_endpoint_serves_console(client: TestClient) -> None:
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "AI Customer Support" in resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200


def test_intent_prediction_and_routing(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/intent/predict",
        json={"text": "Where is my order ORD-1001? Has my package shipped yet?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] in {"order_status", "shipping_delivery"}
    assert data["route_queue"] == "orders"
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_predictions"]) >= 2


def test_rag_query_returns_grounded_policy(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/rag/query",
        json={"query": "How long do credit card refunds take to appear?", "top_k": 3},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"]
    assert len(data["sources"]) == 3
    assert any(src["source"] == "refund_policy.md" for src in data["sources"])


def test_sql_tools_order_and_refund_eligibility() -> None:
    ord_ok = lookup_order("ORD-1001")
    assert ord_ok["found"] is True
    assert ord_ok["status"] == "delivered"

    ref_full = check_refund_eligibility("ORD-1001")
    assert ref_full["eligible"] is True
    assert ref_full["refund_type"] == "full_refund"

    ref_high = check_refund_eligibility("ORD-1003")
    assert ref_high["needs_escalation"] is True

    ref_non = check_refund_eligibility("ORD-1005")
    assert ref_non["eligible"] is False
    assert ref_non["refund_type"] == "non_refundable"


def test_agent_chat_order_refund_and_escalation(client: TestClient) -> None:
    # 1. Refund + Order Lookup flow
    resp = client.post(
        "/api/v1/chat",
        json={
            "session_id": "test-sess-refund",
            "customer_id": "CUST-101",
            "message": "I want a refund for order ORD-1001 please",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "lookup_order" in data["tools_used"]
    assert "check_refund_eligibility" in data["tools_used"]
    assert "ORD-1001" in data["response"]
    assert data["latency_ms"] >= 0

    # 2. Explicit escalation flow
    esc_resp = run_support_agent(
        session_id="eval-escalation-check",
        customer_id="CUST-103",
        message="Transfer me to a human supervisor immediately, I want to escalate.",
    )
    assert esc_resp["needs_escalation"] is True
    assert esc_resp["route_queue"] == "human_escalation"
    assert "escalate_to_human" in esc_resp["tools_used"]


def test_analytics_clusters_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/analytics/clusters?num_clusters=5&algorithm=kmeans")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_logs"] > 0
    assert data["num_clusters"] == 5
    assert len(data["clusters"]) == 5
    assert len(data["emerging_issues"]) > 0


def test_evaluate_endpoint(client: TestClient) -> None:
    resp = client.post("/api/v1/evaluate", json={"run_agent_e2e": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_samples"] >= 10
    assert 0.0 <= data["precision_macro"] <= 1.0
    assert 0.0 <= data["recall_macro"] <= 1.0
    assert 0.0 <= data["f1_macro"] <= 1.0
    assert 0.0 <= data["retrieval_relevance"] <= 1.0
    assert 0.0 <= data["hallucination_rate"] <= 1.0
    assert 0.0 <= data["end_to_end_success_rate"] <= 1.0
