"""SQLAlchemy database models, session management, and idempotent seed data."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.config import settings


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy models."""


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(180), unique=True, nullable=False)
    tier: Mapped[str] = mapped_column(String(32), default="standard", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    item_name: Mapped[str] = mapped_column(String(200), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    order_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    delivery_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    tracking_number: Mapped[str | None] = mapped_column(String(80), nullable=True)
    is_refundable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class ConversationLog(Base):
    __tablename__ = "conversation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    assistant_response: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    route_queue: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    tools_used: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    retrieved_sources: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    needs_escalation: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class SupportTicket(Base):
    __tablename__ = "support_tickets"

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    subject: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(64), nullable=False)
    route_queue: Mapped[str] = mapped_column(String(64), nullable=False)
    priority: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class KnowledgeDoc(Base):
    __tablename__ = "knowledge_docs"

    doc_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    filename: Mapped[str] = mapped_column(String(200), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class EvaluationLog(Base):
    __tablename__ = "evaluation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    precision_macro: Mapped[float] = mapped_column(Float, nullable=False)
    recall_macro: Mapped[float] = mapped_column(Float, nullable=False)
    f1_macro: Mapped[float] = mapped_column(Float, nullable=False)
    retrieval_relevance: Mapped[float] = mapped_column(Float, nullable=False)
    hallucination_rate: Mapped[float] = mapped_column(Float, nullable=False)
    avg_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    end_to_end_success_rate: Mapped[float] = mapped_column(Float, nullable=False)
    total_samples: Mapped[int] = mapped_column(Integer, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


_connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Create all database tables if they do not exist."""
    settings.ensure_directories()
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager yielding a SQLAlchemy session with automatic rollback on error."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _seed_knowledge_docs(session: Session, kb_dir: Path) -> int:
    """Sync markdown/text knowledge base files into the knowledge_docs table."""
    count = 0
    if not kb_dir.exists():
        return count

    for path in sorted(kb_dir.glob("*.md")) + sorted(kb_dir.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        first_line = next((ln.strip().lstrip("# ") for ln in content.splitlines() if ln.strip()), path.stem)
        doc_id = path.stem
        existing = session.get(KnowledgeDoc, doc_id)
        if existing is None:
            session.add(
                KnowledgeDoc(
                    doc_id=doc_id,
                    filename=path.name,
                    title=first_line,
                    content=content,
                    updated_at=utc_now(),
                )
            )
            count += 1
        elif existing.content != content:
            existing.title = first_line
            existing.content = content
            existing.updated_at = utc_now()
    return count


def seed_database() -> dict[str, int]:
    """Seed mock customers, orders, conversation logs, tickets, and knowledge docs idempotently."""
    init_db()
    now = utc_now()
    stats = {"customers": 0, "orders": 0, "logs": 0, "tickets": 0, "knowledge_docs": 0}

    with get_db_session() as session:
        # 1. Customers
        customers_seed = [
            ("CUST-101", "Alice Morgan", "alice.morgan@example.com", "enterprise"),
            ("CUST-102", "Brian Chen", "brian.chen@example.com", "standard"),
            ("CUST-103", "Priya Patel", "priya.patel@example.com", "standard"),
            ("CUST-104", "David Kim", "david.kim@example.com", "enterprise"),
            ("CUST-105", "Sofia Martinez", "sofia.martinez@example.com", "standard"),
            ("CUST-106", "Liam O'Connor", "liam.oconnor@example.com", "standard"),
        ]
        for cid, name, email, tier in customers_seed:
            if session.get(Customer, cid) is None:
                session.add(Customer(customer_id=cid, name=name, email=email, tier=tier, created_at=now - timedelta(days=90)))
                stats["customers"] += 1

        # 2. Orders (relative dates ensure refund eligibility rules remain accurate)
        orders_seed = [
            ("ORD-1001", "CUST-101", "Noise-Cancelling Headphones Pro", 199.99, "delivered", now - timedelta(days=12), now - timedelta(days=8), "TRK-9901001", True),
            ("ORD-1002", "CUST-102", "Ergonomic Mechanical Keyboard", 149.00, "shipped", now - timedelta(days=4), None, "TRK-9901002", True),
            ("ORD-1003", "CUST-103", "4K USB-C Docking Station", 629.00, "delivered", now - timedelta(days=15), now - timedelta(days=10), "TRK-9901003", True),
            ("ORD-1004", "CUST-104", "Smart Mesh Wi-Fi Router Kit", 289.50, "processing", now - timedelta(days=1), None, None, True),
            ("ORD-1005", "CUST-105", "Digital Gift Card ($100)", 100.00, "delivered", now - timedelta(days=5), now - timedelta(days=5), None, False),
            ("ORD-1006", "CUST-106", "Ultrawide Monitor Stand", 89.99, "delivered", now - timedelta(days=42), now - timedelta(days=37), "TRK-9901006", True),
            ("ORD-1007", "CUST-101", "Portable SSD 2TB", 179.00, "delivered", now - timedelta(days=65), now - timedelta(days=60), "TRK-9901007", True),
            ("ORD-1008", "CUST-102", "Wireless Presenter Remote", 49.99, "in_transit", now - timedelta(days=7), None, "TRK-9901008", True),
            ("ORD-1009", "CUST-103", "Webcam 1080p Studio", 119.00, "cancelled", now - timedelta(days=3), None, None, True),
            ("ORD-1010", "CUST-104", "Smart Conference Speakerphone", 249.00, "delivered", now - timedelta(days=18), now - timedelta(days=14), "TRK-9901010", True),
        ]
        for oid, cid, item, amount, status, odate, ddate, trk, refundable in orders_seed:
            if session.get(Order, oid) is None:
                session.add(
                    Order(
                        order_id=oid,
                        customer_id=cid,
                        item_name=item,
                        amount=amount,
                        status=status,
                        order_date=odate,
                        delivery_date=ddate,
                        tracking_number=trk,
                        is_refundable=refundable,
                    )
                )
                stats["orders"] += 1

        # 3. Historical conversation logs for semantic clustering & analytics
        existing_logs_count = session.scalar(select(func.count(ConversationLog.id))) or 0
        if existing_logs_count == 0:
            historical_logs: list[tuple[str, str, str, str, str, float, str, bool]] = [
                # Cluster A: Mobile app crashes / freezes
                ("HIST-01", "CUST-102", "The mobile app crashes immediately after the latest update on iOS.", "Please update the app, clear cached data, and restart your device.", "technical_issue", 0.91, "technical", False),
                ("HIST-02", "CUST-103", "App keeps freezing on the checkout screen when I tap pay.", "Try force-closing the app, clearing cache, and testing on Wi-Fi.", "technical_issue", 0.88, "technical", False),
                ("HIST-03", "CUST-105", "Android app crashes every time I open order history.", "We recommend clearing storage cache and reinstalling the latest version.", "technical_issue", 0.89, "technical", False),
                ("HIST-04", "CUST-106", "Desktop app hangs and freezes during file upload.", "Ensure your OS is updated and at least 500 MB storage is available.", "technical_issue", 0.85, "technical", False),
                ("HIST-05", "CUST-101", "Dashboard loads a blank white screen after update.", "Clear browser/app cache and let us know your OS version if it persists.", "technical_issue", 0.87, "technical", False),
                ("HIST-06", "CUST-104", "Notifications stopped working in the mobile app yesterday.", "Check notification permissions and update to the newest app build.", "technical_issue", 0.83, "technical", False),
                # Cluster B: API & webhook errors
                ("HIST-07", "CUST-101", "We are getting 429 too many requests from the webhook API.", "Standard plans allow 60 req/min; implement exponential backoff retries.", "technical_issue", 0.92, "technical", False),
                ("HIST-08", "CUST-104", "Our backend receives 401 unauthorized when calling the API.", "Rotate your API key and confirm the API_KEY header is valid.", "technical_issue", 0.90, "technical", False),
                ("HIST-09", "CUST-101", "Intermittent 500 internal server errors on webhook endpoint.", "Check our status page; if ongoing we can escalate to Tier 2 engineering.", "technical_issue", 0.86, "technical", True),
                ("HIST-10", "CUST-104", "API rate limit hit even under enterprise quota.", "Let us escalate your API key quota check to a Tier 2 engineer.", "technical_issue", 0.84, "technical", True),
                # Cluster C: Shipping delays & tracking scans
                ("HIST-11", "CUST-102", "My package tracking has not updated for five business days.", "Domestic delays over 4 business days qualify for a carrier trace.", "shipping_delivery", 0.93, "orders", False),
                ("HIST-12", "CUST-103", "Order ORD-1008 has been stuck in transit all week.", "We can check live carrier status and open a trace after 4 business days.", "shipping_delivery", 0.90, "orders", False),
                ("HIST-13", "CUST-105", "Package says delivered but nothing is at my porch or mailroom.", "Wait 24 hours, check neighbors, then reply within 72 hours for a replacement.", "shipping_delivery", 0.91, "orders", False),
                ("HIST-14", "CUST-106", "Carrier tracking link shows no scans 36 hours after shipping.", "Initial carrier scans can take up to 24 hours; we will trace this delay.", "shipping_delivery", 0.88, "orders", False),
                ("HIST-15", "CUST-102", "Where is my order ORD-1002? Has it left the warehouse?", "Order ORD-1002 is currently shipped with tracking TRK-9901002.", "order_status", 0.94, "orders", False),
                ("HIST-16", "CUST-104", "Can I change the shipping address on order ORD-1004?", "Because ORD-1004 is still processing, we can update the address.", "shipping_delivery", 0.86, "orders", False),
                ("HIST-17", "CUST-106", "International shipment delayed at customs clearance.", "International deliveries take 7-14 business days depending on customs.", "shipping_delivery", 0.87, "orders", False),
                # Cluster D: Refunds, returns & damaged items
                ("HIST-18", "CUST-101", "I want a full refund for order ORD-1001 delivered last week.", "Order ORD-1001 is within the 30-day window and eligible for a full refund.", "refund_request", 0.95, "billing", False),
                ("HIST-19", "CUST-103", "My docking station ORD-1003 arrived damaged, refund over $500.", "Damaged items and refunds over $500 are escalated to a billing specialist.", "refund_request", 0.92, "billing", True),
                ("HIST-20", "CUST-105", "Can I return a digital gift card ORD-1005 for a refund?", "Digital gift cards are non-refundable once fulfilled.", "refund_request", 0.91, "billing", False),
                ("HIST-21", "CUST-106", "Can I get a refund or store credit for ORD-1006 after 37 days?", "Orders delivered 31-45 days ago qualify for store credit or exchange.", "refund_request", 0.89, "billing", False),
                ("HIST-22", "CUST-102", "How long does a credit card refund take after warehouse inspection?", "Credit and debit card refunds appear in 5-7 business days.", "refund_request", 0.90, "billing", False),
                ("HIST-23", "CUST-103", "Wrong item was delivered in my parcel, need prepaid return label.", "Report wrong items within 7 days for a free replacement and prepaid label.", "refund_request", 0.88, "billing", False),
                # Cluster E: Duplicate charges & billing disputes
                ("HIST-24", "CUST-102", "I see a duplicate charge on my credit card statement.", "Pending holds drop in 2-5 business days; finalized duplicates are refunded.", "billing_payment", 0.93, "billing", False),
                ("HIST-25", "CUST-105", "My card was declined at checkout twice with a pending hold.", "Please verify ZIP/CVV; pending holds drop automatically in 2-5 days.", "billing_payment", 0.89, "billing", False),
                ("HIST-26", "CUST-101", "How do I download my PDF invoice and add a company VAT ID?", "Invoices are in Account > Billing > Invoice History.", "billing_payment", 0.91, "billing", False),
                ("HIST-27", "CUST-104", "I want to file a bank chargeback for an unexpected charge.", "I am escalating your billing dispute to our compliance team.", "human_escalation", 0.94, "human_escalation", True),
                ("HIST-28", "CUST-106", "Promo code failed to apply during checkout for my order.", "Confirm the code is valid, meets minimums, and excludes final-sale items.", "billing_payment", 0.85, "billing", False),
                ("HIST-29", "CUST-103", "Cancel my monthly subscription before auto-renewal.", "You can cancel auto-renewal anytime under Account > Billing > Manage Plan.", "billing_payment", 0.90, "billing", False),
                # Cluster F: Password reset & 2FA account lockouts
                ("HIST-30", "CUST-105", "I forgot my password and never received the reset link email.", "Check spam/junk folders; password reset links expire after 30 minutes.", "account_access", 0.94, "technical", False),
                ("HIST-31", "CUST-106", "My account is locked after too many failed login attempts.", "Security lockouts automatically clear after 15 minutes.", "account_access", 0.92, "technical", False),
                ("HIST-32", "CUST-102", "Lost my authenticator phone and need to reset 2FA.", "Sync your device clock or contact support with ID verification to reset 2FA.", "account_access", 0.93, "technical", False),
                ("HIST-33", "CUST-101", "SSO login fails with invalid token error on our enterprise team.", "Verify your IdP clock and token expiration; escalating if persistent.", "account_access", 0.87, "technical", False),
                ("HIST-34", "CUST-103", "Transfer me to a human supervisor right now, this is urgent.", "I have created an escalated priority ticket for a human specialist.", "human_escalation", 0.96, "human_escalation", True),
                ("HIST-35", "CUST-104", "What are your live human agent support hours?", "AI support is 24/7; live agents are available 6 AM - 10 PM PT daily.", "general_inquiry", 0.92, "general", False),
                ("HIST-36", "CUST-105", "Do you offer free shipping over a certain order amount?", "Yes, standard shipping is free on orders over $75.", "shipping_delivery", 0.88, "orders", False),
            ]
            for idx, (sid, cid, msg, resp, intent, conf, queue, esc) in enumerate(historical_logs):
                session.add(
                    ConversationLog(
                        session_id=sid,
                        customer_id=cid,
                        user_message=msg,
                        assistant_response=resp,
                        intent=intent,
                        confidence=conf,
                        route_queue=queue,
                        tools_used=json.dumps([]),
                        retrieved_sources=json.dumps([]),
                        needs_escalation=esc,
                        latency_ms=42.0 + (idx % 7) * 8.5,
                        created_at=now - timedelta(hours=idx * 6),
                    )
                )
                stats["logs"] += 1

        # 4. Seed sample support tickets
        tickets_seed = [
            ("TKT-2001", "HIST-09", "CUST-101", "Webhook 500 errors", "Intermittent 500 errors reported on enterprise webhook.", "technical_issue", "technical", "high", "escalated"),
            ("TKT-2002", "HIST-19", "CUST-103", "High-value damaged refund", "ORD-1003 ($629.00) arrived damaged and requires specialist review.", "refund_request", "human_escalation", "high", "escalated"),
            ("TKT-2003", "HIST-27", "CUST-104", "Billing chargeback threat", "Customer intends to file a bank chargeback on duplicate charge.", "human_escalation", "human_escalation", "urgent", "escalated"),
            ("TKT-2004", "HIST-34", "CUST-103", "Supervisor requested", "Customer explicitly requested immediate transfer to human agent.", "human_escalation", "human_escalation", "urgent", "open"),
            ("TKT-2005", "HIST-11", "CUST-102", "Carrier trace needed", "Package tracking stuck for 5 business days.", "shipping_delivery", "orders", "medium", "open"),
            ("TKT-2006", "HIST-32", "CUST-102", "2FA lockout recovery", "Lost authenticator device, needs identity verification.", "account_access", "technical", "medium", "open"),
        ]
        for tid, sid, cid, subj, desc, intent, queue, prio, status in tickets_seed:
            if session.get(SupportTicket, tid) is None:
                session.add(
                    SupportTicket(
                        ticket_id=tid,
                        session_id=sid,
                        customer_id=cid,
                        subject=subj,
                        description=desc,
                        intent=intent,
                        route_queue=queue,
                        priority=prio,
                        status=status,
                        created_at=now - timedelta(days=1),
                    )
                )
                stats["tickets"] += 1

        # 5. Knowledge base metadata
        stats["knowledge_docs"] = _seed_knowledge_docs(session, settings.KNOWLEDGE_BASE_DIR)

    return stats


def json_dumps_safe(value: Any) -> str:
    """Serialize helper objects cleanly for SQL text columns."""
    return json.dumps(value, default=str, ensure_ascii=False)
