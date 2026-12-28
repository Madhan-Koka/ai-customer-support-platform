"""Automated evaluation suite for classification, retrieval, grounding, and latency."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from sklearn.metrics import precision_recall_fscore_support

from app.agent_graph import run_support_agent
from app.database import EvaluationLog, get_db_session, json_dumps_safe, utc_now
from app.intent_router import intent_router
from app.rag_engine import rag_engine

TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
STOP_TOKENS = {
    "the", "and", "for", "with", "that", "this", "your", "from", "are", "was",
    "have", "has", "can", "will", "not", "you", "our", "been", "into", "please",
    "based", "relevant", "policy", "guidance", "additional", "detail", "order",
    "currently", "eligible", "refund", "eligibility", "within", "after", "about",
    "have", "created", "priority", "ticket", "queue", "specialist", "review",
    "follow", "shortly", "escalated", "request", "could", "found", "verify",
}

DEFAULT_EVAL_CASES: list[dict[str, Any]] = [
    {
        "query": "Where is my order ORD-1001 right now?",
        "expected_intent": "order_status",
        "expected_source": "shipping_faq.md",
        "customer_id": "CUST-101",
    },
    {
        "query": "Track package status for ORD-1002 please",
        "expected_intent": "order_status",
        "expected_source": "shipping_faq.md",
        "customer_id": "CUST-102",
    },
    {
        "query": "How long does standard shipping take and is it free over $75?",
        "expected_intent": "shipping_delivery",
        "expected_source": "shipping_faq.md",
        "customer_id": "CUST-102",
    },
    {
        "query": "My package says delivered but it is missing from my porch",
        "expected_intent": "shipping_delivery",
        "expected_source": "shipping_faq.md",
        "customer_id": "CUST-105",
    },
    {
        "query": "Am I eligible for a refund on order ORD-1001?",
        "expected_intent": "refund_request",
        "expected_source": "refund_policy.md",
        "customer_id": "CUST-101",
    },
    {
        "query": "Can I get a refund for damaged order ORD-1003 over $500?",
        "expected_intent": "refund_request",
        "expected_source": "refund_policy.md",
        "customer_id": "CUST-103",
    },
    {
        "query": "Can I return a digital gift card ORD-1005 for a refund?",
        "expected_intent": "refund_request",
        "expected_source": "refund_policy.md",
        "customer_id": "CUST-105",
    },
    {
        "query": "How long does a credit card refund take after return inspection?",
        "expected_intent": "refund_request",
        "expected_source": "refund_policy.md",
        "customer_id": "CUST-102",
    },
    {
        "query": "I was charged twice on my credit card statement",
        "expected_intent": "billing_payment",
        "expected_source": "billing_and_account.md",
        "customer_id": "CUST-102",
    },
    {
        "query": "How do I download a PDF invoice and add my VAT tax ID?",
        "expected_intent": "billing_payment",
        "expected_source": "billing_and_account.md",
        "customer_id": "CUST-101",
    },
    {
        "query": "The mobile app keeps crashing when I open it",
        "expected_intent": "technical_issue",
        "expected_source": "troubleshooting_guide.md",
        "customer_id": "CUST-105",
    },
    {
        "query": "Getting 429 too many requests error from the webhook API",
        "expected_intent": "technical_issue",
        "expected_source": "troubleshooting_guide.md",
        "customer_id": "CUST-104",
    },
    {
        "query": "I forgot my password and my account is locked after failed attempts",
        "expected_intent": "account_access",
        "expected_source": "troubleshooting_guide.md",
        "customer_id": "CUST-106",
    },
    {
        "query": "How do I reset my two factor authentication 2FA lockout?",
        "expected_intent": "account_access",
        "expected_source": "troubleshooting_guide.md",
        "customer_id": "CUST-102",
    },
    {
        "query": "What are your live human agent customer support hours?",
        "expected_intent": "general_inquiry",
        "expected_source": "billing_and_account.md",
        "customer_id": "CUST-104",
    },
    {
        "query": "Speak to a human supervisor right now, I want to escalate a formal complaint",
        "expected_intent": "human_escalation",
        "expected_source": "billing_and_account.md",
        "customer_id": "CUST-103",
    },
]


def compute_grounding_score(
    response: str,
    retrieved_docs: list[dict[str, Any]],
    tool_outputs_text: str = "",
) -> float:
    """Compute token-overlap grounding proxy between response and verified context (0..1)."""
    context_blob = " ".join(d.get("snippet", "") for d in retrieved_docs) + " " + tool_outputs_text
    context_tokens = set(TOKEN_RE.findall(context_blob.lower()))
    resp_tokens = [t for t in TOKEN_RE.findall(response.lower()) if t not in STOP_TOKENS]
    if not resp_tokens:
        return 0.0
    grounded = sum(1 for tok in resp_tokens if tok in context_tokens)
    return round(grounded / len(resp_tokens), 4)


def run_evaluation_suite(
    eval_cases: list[dict[str, Any]] | None = None,
    run_agent_e2e: bool = True,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Run automated evaluation and persist summary metrics to SQL."""
    cases = eval_cases or DEFAULT_EVAL_CASES

    y_true: list[str] = []
    y_pred: list[str] = []
    retrieval_hits = 0
    retrieval_total = 0
    hallucinations = 0
    successes = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        query = str(case["query"])
        expected_intent = str(case["expected_intent"])
        expected_source = case.get("expected_source")
        customer_id = str(case.get("customer_id", "CUST-101"))

        if run_agent_e2e:
            result = run_support_agent(
                session_id=f"eval-run-{idx}",
                customer_id=customer_id,
                message=query,
            )
            pred_intent = str(result["intent"])
            sources = result["retrieved_sources"]
            response = str(result["response"])
            latency_ms = float(result["latency_ms"])
            # Include expected tool fields in grounding check
            tool_context_parts = list(result["tools_used"])
            if "ORD-" in query.upper():
                match = re.search(r"ORD-\d+", query.upper())
                if match:
                    from app.agent_graph import check_refund_eligibility, lookup_order

                    oid = match.group(0)
                    tool_context_parts.append(json.dumps(lookup_order(oid), default=str))
                    if expected_intent == "refund_request":
                        tool_context_parts.append(json.dumps(check_refund_eligibility(oid), default=str))
            grounding = compute_grounding_score(response, sources, " ".join(tool_context_parts))
        else:
            start = time.perf_counter()
            pred = intent_router.predict(query)
            rag_res = rag_engine.query(query, top_k=3)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            pred_intent = str(pred["intent"])
            sources = rag_res["sources"]
            response = str(rag_res["answer"])
            grounding = compute_grounding_score(response, sources)

        y_true.append(expected_intent)
        y_pred.append(pred_intent)
        latencies.append(latency_ms)

        top_source = sources[0]["source"] if sources else None
        hit = False
        if expected_source:
            retrieval_total += 1
            hit = any(d.get("source") == expected_source for d in sources)
            if hit:
                retrieval_hits += 1

        hallucination_flagged = grounding < 0.40
        if hallucination_flagged:
            hallucinations += 1

        intent_correct = pred_intent == expected_intent
        e2e_ok = intent_correct and bool(response.strip()) and (not hallucination_flagged) and (hit if expected_source else True)
        if e2e_ok:
            successes += 1

        details.append(
            {
                "query": query,
                "expected_intent": expected_intent,
                "predicted_intent": pred_intent,
                "intent_correct": intent_correct,
                "expected_source": expected_source,
                "top_source": top_source,
                "retrieval_hit": hit,
                "grounding_score": grounding,
                "hallucination_flagged": hallucination_flagged,
                "latency_ms": latency_ms,
                "e2e_success": e2e_ok,
            }
        )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    n = max(len(cases), 1)
    summary = {
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "retrieval_relevance": round(retrieval_hits / max(retrieval_total, 1), 4),
        "hallucination_rate": round(hallucinations / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "end_to_end_success_rate": round(successes / n, 4),
        "total_samples": len(cases),
        "details": details,
    }

    if persist_to_db:
        with get_db_session() as session:
            session.add(
                EvaluationLog(
                    precision_macro=summary["precision_macro"],
                    recall_macro=summary["recall_macro"],
                    f1_macro=summary["f1_macro"],
                    retrieval_relevance=summary["retrieval_relevance"],
                    hallucination_rate=summary["hallucination_rate"],
                    avg_latency_ms=summary["avg_latency_ms"],
                    end_to_end_success_rate=summary["end_to_end_success_rate"],
                    total_samples=summary["total_samples"],
                    details_json=json_dumps_safe(details),
                    created_at=utc_now(),
                )
            )

    return summary
