"""Stateful LangGraph agent orchestrating intent routing, RAG, SQL tools, and logging."""

from __future__ import annotations

import operator
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from app.config import settings
from app.database import (
    ConversationLog,
    Order,
    SupportTicket,
    get_db_session,
    json_dumps_safe,
    utc_now,
)
from app.intent_router import intent_router
from app.rag_engine import generate_llm_or_fallback, rag_engine

ORDER_ID_PATTERN = re.compile(r"\bORD-\d{3,6}\b", re.IGNORECASE)
ESCALATION_KEYWORDS = (
    "human agent",
    "live agent",
    "supervisor",
    "manager",
    "chargeback",
    "legal action",
    "lawsuit",
    "security breach",
    "fraud",
    "escalate",
)


class AgentState(TypedDict):
    """Typed state passed across LangGraph nodes."""

    messages: Annotated[list[dict[str, str]], operator.add]
    session_id: str
    customer_id: str
    intent: str
    confidence: float
    route_queue: str
    retrieved_docs: list[dict[str, Any]]
    tool_results: dict[str, Any]
    final_response: str
    needs_escalation: bool
    latency_ms: float


# ---------------------------------------------------------------------------
# SQL-backed agent tools
# ---------------------------------------------------------------------------


def lookup_order(order_id: str) -> dict[str, Any]:
    """Fetch an order record from SQL by Order ID."""
    normalized = order_id.strip().upper()
    with get_db_session() as session:
        order = session.get(Order, normalized)
        if order is None:
            return {
                "found": False,
                "order_id": normalized,
                "message": f"Order `{normalized}` was not found. Please verify the Order ID and try again.",
            }
        return {
            "found": True,
            "order_id": order.order_id,
            "customer_id": order.customer_id,
            "item_name": order.item_name,
            "amount": float(order.amount),
            "status": order.status,
            "order_date": order.order_date.strftime("%Y-%m-%d"),
            "delivery_date": order.delivery_date.strftime("%Y-%m-%d") if order.delivery_date else None,
            "tracking_number": order.tracking_number,
            "is_refundable": bool(order.is_refundable),
        }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Evaluate refund eligibility against SQL order data and policy thresholds."""
    order = lookup_order(order_id)
    if not order.get("found"):
        return {
            "checked": True,
            "eligible": False,
            "refund_type": "none",
            "needs_escalation": False,
            "reason": order["message"],
        }

    if not order["is_refundable"]:
        return {
            "checked": True,
            "eligible": False,
            "refund_type": "non_refundable",
            "needs_escalation": False,
            "reason": f"{order['item_name']} (`{order['order_id']}`) is marked non-refundable under our policy.",
        }

    status = order["status"]
    amount = float(order["amount"])

    if status == "cancelled":
        return {
            "checked": True,
            "eligible": True,
            "refund_type": "auto_cancelled_refund",
            "needs_escalation": False,
            "reason": f"Order `{order['order_id']}` is already cancelled and auto-refunds within 3–5 business days.",
        }

    if status in {"processing", "shipped", "in_transit"}:
        return {
            "checked": True,
            "eligible": False,
            "refund_type": "in_progress_order",
            "needs_escalation": False,
            "reason": (
                f"Order `{order['order_id']}` is currently `{status}` and cannot be refunded directly while in progress. "
                "Processing orders can be cancelled; shipped orders can be returned after delivery."
            ),
        }

    # Delivered order — compute days since delivery
    delivery_str = order.get("delivery_date")
    if not delivery_str:
        return {
            "checked": True,
            "eligible": False,
            "refund_type": "manual_review",
            "needs_escalation": True,
            "reason": f"Delivery date for `{order['order_id']}` is missing; escalating for manual review.",
        }

    delivery_dt = datetime.strptime(delivery_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    days_since = (datetime.now(timezone.utc) - delivery_dt).days

    if amount > settings.HIGH_VALUE_REFUND_THRESHOLD:
        return {
            "checked": True,
            "eligible": True,
            "refund_type": "high_value_manual_review",
            "needs_escalation": True,
            "reason": (
                f"Order `{order['order_id']}` (${amount:.2f}) was delivered {days_since} day(s) ago. "
                f"Because refunds over ${settings.HIGH_VALUE_REFUND_THRESHOLD:.0f} require specialist approval, "
                "I am escalating this request to a senior billing specialist."
            ),
        }

    if days_since <= settings.REFUND_WINDOW_DAYS:
        return {
            "checked": True,
            "eligible": True,
            "refund_type": "full_refund",
            "needs_escalation": False,
            "reason": (
                f"Order `{order['order_id']}` (${amount:.2f}) was delivered {days_since} day(s) ago, "
                f"within the {settings.REFUND_WINDOW_DAYS}-day window, and is eligible for a **full refund**."
            ),
        }

    if days_since <= settings.STORE_CREDIT_WINDOW_DAYS:
        return {
            "checked": True,
            "eligible": True,
            "refund_type": "store_credit_only",
            "needs_escalation": False,
            "reason": (
                f"Order `{order['order_id']}` was delivered {days_since} day(s) ago (31–45 days), "
                "so it is eligible for **store credit or exchange only**."
            ),
        }

    return {
        "checked": True,
        "eligible": False,
        "refund_type": "expired_window",
        "needs_escalation": False,
        "reason": (
            f"Order `{order['order_id']}` was delivered {days_since} day(s) ago, outside the "
            f"{settings.STORE_CREDIT_WINDOW_DAYS}-day return window. Warranty claims may still apply for defects."
        ),
    }


def create_escalation_ticket(
    session_id: str,
    customer_id: str,
    subject: str,
    description: str,
    intent: str,
    route_queue: str = "human_escalation",
    priority: str = "high",
    persist: bool = True,
) -> dict[str, Any]:
    """Create a support escalation ticket in SQL (or return dry-run ticket for eval sessions)."""
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    if persist:
        with get_db_session() as session:
            session.add(
                SupportTicket(
                    ticket_id=ticket_id,
                    session_id=session_id,
                    customer_id=customer_id,
                    subject=subject[:200],
                    description=description,
                    intent=intent,
                    route_queue=route_queue,
                    priority=priority,
                    status="escalated",
                    created_at=utc_now(),
                )
            )
    return {
        "ticket_id": ticket_id,
        "route_queue": route_queue,
        "priority": priority,
        "status": "escalated",
    }


def escalate_to_human(
    session_id: str,
    customer_id: str,
    message: str,
    intent: str,
    reason: str = "Customer requested human specialist escalation.",
) -> dict[str, Any]:
    """Wrapper tool to escalate an active conversation to a human queue."""
    persist = not session_id.startswith("eval-")
    priority = "urgent" if any(k in message.lower() for k in ("chargeback", "legal", "breach", "fraud", "urgent")) else "high"
    return create_escalation_ticket(
        session_id=session_id,
        customer_id=customer_id,
        subject=f"Escalated: {intent.replace('_', ' ').title()}",
        description=f"{reason}\n\nCustomer message: {message}",
        intent=intent,
        route_queue="human_escalation",
        priority=priority,
        persist=persist,
    )


def _latest_user_message(state: AgentState) -> str:
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def _extract_order_id_from_context(state: AgentState) -> str | None:
    """Find Order ID in latest user message or fall back to most recent mention in session."""
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            match = ORDER_ID_PATTERN.search(msg.get("content", ""))
            if match:
                return match.group(0).upper()
    return None


def _lookup_latest_customer_order(customer_id: str) -> str | None:
    with get_db_session() as session:
        order = session.scalars(
            select(Order).where(Order.customer_id == customer_id).order_by(Order.order_date.desc())
        ).first()
        return order.order_id if order else None


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------


def classify_intent_node(state: AgentState) -> dict[str, Any]:
    """Predict intent, confidence, route queue, and escalation flag."""
    user_msg = _latest_user_message(state)
    pred = intent_router.predict(user_msg)
    msg_lower = user_msg.lower()
    explicit_escalation = any(kw in msg_lower for kw in ESCALATION_KEYWORDS)
    needs_escalation = (
        pred["intent"] == "human_escalation"
        or pred["route_queue"] == "human_escalation"
        or explicit_escalation
    )
    route_queue = "human_escalation" if needs_escalation else pred["route_queue"]

    return {
        "intent": pred["intent"],
        "confidence": float(pred["confidence"]),
        "route_queue": route_queue,
        "needs_escalation": needs_escalation,
    }


def retrieve_rag_node(state: AgentState) -> dict[str, Any]:
    """Query FAISS vector index for grounded policy/FAQ context."""
    user_msg = _latest_user_message(state)
    docs = rag_engine.retrieve(user_msg, top_k=settings.RAG_TOP_K)
    return {"retrieved_docs": docs}


def tool_execution_node(state: AgentState) -> dict[str, Any]:
    """Invoke SQL-backed tools based on extracted Order IDs, intent, and escalation rules."""
    user_msg = _latest_user_message(state)
    intent = state.get("intent", "general_inquiry")
    customer_id = state.get("customer_id", "")
    needs_escalation = bool(state.get("needs_escalation", False))
    tool_results: dict[str, Any] = {}

    order_id = _extract_order_id_from_context(state)
    if not order_id and intent == "order_status" and customer_id:
        order_id = _lookup_latest_customer_order(customer_id)

    if order_id and (intent in {"order_status", "shipping_delivery", "refund_request"} or ORDER_ID_PATTERN.search(user_msg)):
        tool_results["lookup_order"] = lookup_order(order_id)

    if intent == "refund_request" and order_id:
        refund_res = check_refund_eligibility(order_id)
        tool_results["check_refund_eligibility"] = refund_res
        if refund_res.get("needs_escalation"):
            needs_escalation = True

    if needs_escalation:
        reason = (
            tool_results["check_refund_eligibility"]["reason"]
            if tool_results.get("check_refund_eligibility", {}).get("needs_escalation")
            else "Automated escalation triggered by intent, confidence threshold, or urgency keywords."
        )
        tool_results["escalate_to_human"] = escalate_to_human(
            session_id=state["session_id"],
            customer_id=customer_id,
            message=user_msg,
            intent=intent,
            reason=reason,
        )

    updates: dict[str, Any] = {
        "tool_results": tool_results,
        "needs_escalation": needs_escalation,
    }
    if needs_escalation:
        updates["route_queue"] = "human_escalation"
    return updates


def synthesize_response_node(state: AgentState) -> dict[str, Any]:
    """Produce a grounded, concise customer reply from RAG snippets and tool outputs."""
    user_msg = _latest_user_message(state)
    docs = state.get("retrieved_docs", [])
    tool_results = state.get("tool_results", {})

    tool_context = json_dumps_safe(tool_results) if tool_results else None
    prompt = rag_engine.build_grounded_prompt(user_msg, docs, tool_context=tool_context)
    reply = generate_llm_or_fallback(
        query=user_msg,
        prompt=prompt,
        retrieved_docs=docs,
        tool_results=tool_results,
    )
    return {
        "final_response": reply,
        "messages": [{"role": "assistant", "content": reply}],
    }


def log_interaction_node(state: AgentState) -> dict[str, Any]:
    """Persist interaction trace, latency, and metadata to SQL."""
    session_id = state["session_id"]
    if session_id.startswith("eval-"):
        return {}

    user_msg = _latest_user_message(state)
    tools_used = list(state.get("tool_results", {}).keys())
    sources = [d.get("source", "") for d in state.get("retrieved_docs", [])]

    with get_db_session() as session:
        session.add(
            ConversationLog(
                session_id=session_id,
                customer_id=state["customer_id"],
                user_message=user_msg,
                assistant_response=state.get("final_response", ""),
                intent=state.get("intent", "unknown"),
                confidence=float(state.get("confidence", 0.0)),
                route_queue=state.get("route_queue", "general"),
                tools_used=json_dumps_safe(tools_used),
                retrieved_sources=json_dumps_safe(sources),
                needs_escalation=bool(state.get("needs_escalation", False)),
                latency_ms=float(state.get("latency_ms", 0.0)),
                created_at=utc_now(),
            )
        )
    return {}


# ---------------------------------------------------------------------------
# Conditional graph edges & compiled workflow
# ---------------------------------------------------------------------------


def route_after_rag(state: AgentState) -> str:
    """Decide whether tool execution is needed after RAG retrieval."""
    intent = state.get("intent", "general_inquiry")
    user_msg = _latest_user_message(state)
    if (
        state.get("needs_escalation")
        or intent in {"order_status", "shipping_delivery", "refund_request", "human_escalation"}
        or bool(ORDER_ID_PATTERN.search(user_msg))
    ):
        return "tool_execution_node"
    return "synthesize_response_node"


def build_agent_graph():
    """Compile the stateful LangGraph customer support workflow with MemorySaver checkpointer."""
    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent_node", classify_intent_node)
    workflow.add_node("retrieve_rag_node", retrieve_rag_node)
    workflow.add_node("tool_execution_node", tool_execution_node)
    workflow.add_node("synthesize_response_node", synthesize_response_node)
    workflow.add_node("log_interaction_node", log_interaction_node)

    workflow.add_edge(START, "classify_intent_node")
    workflow.add_edge("classify_intent_node", "retrieve_rag_node")
    workflow.add_conditional_edges(
        "retrieve_rag_node",
        route_after_rag,
        {
            "tool_execution_node": "tool_execution_node",
            "synthesize_response_node": "synthesize_response_node",
        },
    )
    workflow.add_edge("tool_execution_node", "synthesize_response_node")
    workflow.add_edge("synthesize_response_node", "log_interaction_node")
    workflow.add_edge("log_interaction_node", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


agent_graph = build_agent_graph()


def run_support_agent(session_id: str, customer_id: str, message: str) -> dict[str, Any]:
    """Execute one turn of the LangGraph support agent and return structured trace data."""
    start = time.perf_counter()

    initial_state: AgentState = {
        "messages": [{"role": "user", "content": message}],
        "session_id": session_id,
        "customer_id": customer_id,
        "intent": "",
        "confidence": 0.0,
        "route_queue": "general",
        "retrieved_docs": [],
        "tool_results": {},
        "final_response": "",
        "needs_escalation": False,
        "latency_ms": 0.0,
    }

    result = agent_graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": session_id}},
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    # Update the persisted log row latency accurately when not an eval session
    if not session_id.startswith("eval-"):
        with get_db_session() as session:
            latest_log = session.scalars(
                select(ConversationLog)
                .where(ConversationLog.session_id == session_id)
                .order_by(ConversationLog.id.desc())
            ).first()
            if latest_log is not None:
                latest_log.latency_ms = elapsed_ms

    return {
        "response": result.get("final_response", ""),
        "intent": result.get("intent", "general_inquiry"),
        "confidence": round(float(result.get("confidence", 0.0)), 4),
        "route_queue": result.get("route_queue", "general"),
        "tools_used": list(result.get("tool_results", {}).keys()),
        "retrieved_sources": result.get("retrieved_docs", []),
        "needs_escalation": bool(result.get("needs_escalation", False)),
        "latency_ms": elapsed_ms,
    }
