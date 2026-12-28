"""Semantic clustering and SQL analytics over historical conversation logs."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import func, select

from app.config import settings
from app.database import ConversationLog, get_db_session
from app.rag_engine import rag_engine


def _extract_cluster_keywords(texts: list[str], top_n: int = 4) -> list[str]:
    """Return representative keywords for a cluster using TF-IDF weights."""
    if not texts:
        return []
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=200)
        mat = vec.fit_transform(texts)
        scores = np.asarray(mat.mean(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [str(terms[int(i)]) for i in top_idx if scores[int(i)] > 0]
    except ValueError:
        return []


def analyze_conversation_clusters(
    num_clusters: int | None = None,
    algorithm: str = "kmeans",
) -> dict[str, Any]:
    """Cluster SQL conversation logs using Sentence-Transformers embeddings + KMeans/HDBSCAN."""
    with get_db_session() as session:
        logs = session.scalars(select(ConversationLog).order_by(ConversationLog.created_at.desc())).all()
        intent_rows = session.execute(
            select(ConversationLog.intent, func.count(ConversationLog.id)).group_by(ConversationLog.intent)
        ).all()
        queue_rows = session.execute(
            select(ConversationLog.route_queue, func.count(ConversationLog.id)).group_by(ConversationLog.route_queue)
        ).all()
        avg_latency = float(session.scalar(select(func.avg(ConversationLog.latency_ms))) or 0.0)

    total_logs = len(logs)
    intent_distribution = {str(intent): int(cnt) for intent, cnt in intent_rows}
    queue_distribution = {str(queue): int(cnt) for queue, cnt in queue_rows}

    if total_logs == 0:
        return {
            "total_logs": 0,
            "num_clusters": 0,
            "embedding_backend": rag_engine.embedding_backend,
            "clusters": [],
            "intent_distribution": intent_distribution,
            "queue_distribution": queue_distribution,
            "emerging_issues": [],
            "avg_latency_ms": 0.0,
        }

    messages = [log.user_message for log in logs]
    embeddings = rag_engine.embedder.encode(messages)

    target_k = min(max(num_clusters or settings.DEFAULT_CLUSTERS, 1), total_logs)
    labels: np.ndarray

    if algorithm.lower() == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN

            clusterer = HDBSCAN(min_cluster_size=max(2, total_logs // 10))
            labels = clusterer.fit_predict(embeddings)
        except Exception:
            kmeans = KMeans(n_clusters=target_k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
    else:
        kmeans = KMeans(n_clusters=target_k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

    grouped: dict[int, list[ConversationLog]] = {}
    for log, lbl in zip(logs, labels):
        grouped.setdefault(int(lbl), []).append(log)

    clusters: list[dict[str, Any]] = []
    for cid, items in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
        cluster_texts = [it.user_message for it in items]
        keywords = _extract_cluster_keywords(cluster_texts, top_n=4)
        dominant_intent = Counter(it.intent for it in items).most_common(1)[0][0]
        esc_rate = sum(1 for it in items if it.needs_escalation) / len(items)
        label_name = (
            f"Noise / Outliers"
            if cid == -1
            else (
                " / ".join(kw.title() for kw in keywords[:2])
                if keywords
                else dominant_intent.replace("_", " ").title()
            )
        )
        clusters.append(
            {
                "cluster_id": cid,
                "label": label_name,
                "size": len(items),
                "share_pct": round((len(items) / total_logs) * 100.0, 2),
                "top_keywords": keywords,
                "dominant_intent": dominant_intent,
                "escalation_rate": round(esc_rate, 4),
                "sample_messages": cluster_texts[:3],
            }
        )

    emerging_issues = [
        {
            "cluster_id": c["cluster_id"],
            "issue_theme": c["label"],
            "dominant_intent": c["dominant_intent"],
            "ticket_volume": c["size"],
            "escalation_rate": c["escalation_rate"],
            "priority_signal": "high" if (c["escalation_rate"] >= 0.3 or c["share_pct"] >= 20.0) else "medium",
        }
        for c in sorted(clusters, key=lambda x: (x["escalation_rate"], x["size"]), reverse=True)[:5]
    ]

    return {
        "total_logs": total_logs,
        "num_clusters": len(clusters),
        "embedding_backend": rag_engine.embedding_backend,
        "clusters": clusters,
        "intent_distribution": intent_distribution,
        "queue_distribution": queue_distribution,
        "emerging_issues": emerging_issues,
        "avg_latency_ms": round(avg_latency, 2),
    }
