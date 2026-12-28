"""Document chunking, embedding generation, FAISS vector indexing, and grounded RAG."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings


def _normalize_l2(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 vectors so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


class EmbeddingProvider:
    """Dense encoder using Sentence-Transformers with a deterministic local TF-IDF+SVD fallback."""

    def __init__(self, model_name: str | None = None, fallback_path: Path | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.fallback_path = fallback_path or settings.EMBEDDING_FALLBACK_PATH
        self._st_model: Any = None
        self._st_failed: bool = False
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self.backend_name: str = "uninitialized"

    def _try_load_sentence_transformers(self) -> bool:
        if self._st_model is not None:
            return True
        if self._st_failed:
            return False
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self.backend_name = f"sentence-transformers/{self.model_name}"
            return True
        except Exception:
            self._st_failed = True
            return False

    def _load_fallback(self) -> bool:
        if self._vectorizer is not None:
            return True
        if self.fallback_path.exists():
            payload = joblib.load(self.fallback_path)
            self._vectorizer = payload["vectorizer"]
            self._svd = payload["svd"]
            self.backend_name = "tfidf-svd-fallback"
            return True
        return False

    def fit_encode(self, texts: list[str], allow_sentence_transformers: bool = True) -> np.ndarray:
        """Fit encoder (if using fallback) and return L2-normalized float32 embeddings."""
        if allow_sentence_transformers and self._try_load_sentence_transformers():
            embeddings = self._st_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return _normalize_l2(embeddings)

        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        matrix = vectorizer.fit_transform(texts)
        max_dim = min(64, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if max_dim >= 4:
            svd = TruncatedSVD(n_components=max_dim, random_state=42)
            dense = svd.fit_transform(matrix)
        else:
            svd = None
            dense = matrix.toarray()

        self._vectorizer = vectorizer
        self._svd = svd
        self.backend_name = "tfidf-svd-fallback"
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vectorizer, "svd": svd}, self.fallback_path)
        return _normalize_l2(dense)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if self.backend_name == "tfidf-svd-fallback" and self._load_fallback():
            assert self._vectorizer is not None
            matrix = self._vectorizer.transform(texts)
            dense = self._svd.transform(matrix) if self._svd is not None else matrix.toarray()
            return _normalize_l2(dense)

        if self._try_load_sentence_transformers():
            embeddings = self._st_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return _normalize_l2(embeddings)

        if self._load_fallback():
            assert self._vectorizer is not None
            matrix = self._vectorizer.transform(texts)
            dense = self._svd.transform(matrix) if self._svd is not None else matrix.toarray()
            return _normalize_l2(dense)

        return self.fit_encode(texts, allow_sentence_transformers=False)


def chunk_markdown_document(
    filename: str,
    content: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, str]]:
    """Split markdown documents into section-aware overlapping text chunks."""
    max_len = chunk_size or settings.RAG_CHUNK_SIZE
    overlap = chunk_overlap or settings.RAG_CHUNK_OVERLAP

    doc_title = filename.replace("_", " ").replace(".md", "").replace(".txt", "").title()
    sections = re.split(r"\n(?=##\s+)", content.strip())
    chunks: list[dict[str, str]] = []

    for section in sections:
        sec_text = section.strip()
        if not sec_text:
            continue
        lines = sec_text.splitlines()
        heading_line = lines[0].strip()
        if heading_line.startswith("#"):
            sec_title = heading_line.lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
            if heading_line.startswith("# ") and not body:
                doc_title = sec_title
                continue
        else:
            sec_title = doc_title
            body = sec_text

        full_text = f"{sec_title}: {body}" if body else sec_title
        if len(full_text) <= max_len:
            chunks.append(
                {
                    "source": filename,
                    "title": f"{doc_title} — {sec_title}" if sec_title != doc_title else doc_title,
                    "text": full_text,
                }
            )
            continue

        # Sliding character window respecting word boundaries
        start = 0
        while start < len(full_text):
            end = min(len(full_text), start + max_len)
            if end < len(full_text):
                split_at = full_text.rfind(" ", start + max_len // 2, end)
                if split_at != -1:
                    end = split_at
            snippet = full_text[start:end].strip()
            if snippet:
                chunks.append(
                    {
                        "source": filename,
                        "title": f"{doc_title} — {sec_title}" if sec_title != doc_title else doc_title,
                        "text": snippet,
                    }
                )
            if end >= len(full_text):
                break
            start = max(end - overlap, start + 1)

    return chunks


class RAGEngine:
    """FAISS-backed retrieval and grounded prompt/answer engine."""

    def __init__(
        self,
        kb_dir: Path | None = None,
        index_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        self.kb_dir = kb_dir or settings.KNOWLEDGE_BASE_DIR
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.metadata_path = metadata_path or settings.FAISS_METADATA_PATH
        self.embedder = EmbeddingProvider()
        self.index: faiss.Index | None = None
        self.chunks: list[dict[str, str]] = []

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    @property
    def embedding_backend(self) -> str:
        return self.embedder.backend_name

    def build_index(self, kb_dir: Path | None = None) -> dict[str, Any]:
        """Chunk knowledge base documents, embed them, build FAISS IndexFlatIP, and save."""
        target_dir = kb_dir or self.kb_dir
        files = sorted(target_dir.glob("*.md")) + sorted(target_dir.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No markdown/text knowledge base files found in {target_dir}")

        chunks: list[dict[str, str]] = []
        for path in files:
            content = path.read_text(encoding="utf-8")
            chunks.extend(chunk_markdown_document(path.name, content))

        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.fit_encode(texts)
        dim = int(embeddings.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index = index
        self.chunks = chunks

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(
                {
                    "backend_name": self.embedder.backend_name,
                    "dimension": dim,
                    "chunk_count": len(chunks),
                    "chunks": chunks,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return {
            "documents": len(files),
            "chunks": len(chunks),
            "dimension": dim,
            "backend": self.embedder.backend_name,
        }

    def load_index(self, auto_build: bool = True) -> None:
        """Load persisted FAISS index and metadata, rebuilding automatically if missing."""
        if self.index_path.exists() and self.metadata_path.exists():
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.chunks = list(meta.get("chunks", []))
            self.embedder.backend_name = str(meta.get("backend_name", "uninitialized"))
            self.index = faiss.read_index(str(self.index_path))
            return

        if auto_build:
            self.build_index()
        else:
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve top-k semantically relevant policy/FAQ chunks from FAISS."""
        if not self.is_ready:
            self.load_index(auto_build=True)
        assert self.index is not None

        k = min(top_k or settings.RAG_TOP_K, len(self.chunks))
        q_vec = self.embedder.encode([query])

        # Safety check: rebuild if index dimension disagrees with encoder dimension
        if q_vec.shape[1] != self.index.d:
            self.build_index()
            assert self.index is not None
            q_vec = self.embedder.encode([query])

        scores, indices = self.index.search(q_vec, k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source": chunk["source"],
                    "title": chunk["title"],
                    "score": round(float(score), 4),
                    "snippet": chunk["text"],
                }
            )
        return results

    def build_grounded_prompt(
        self,
        query: str,
        retrieved_docs: list[dict[str, Any]],
        tool_context: str | None = None,
    ) -> str:
        """Construct a structured RAG prompt enforcing grounded, cited responses."""
        context_blocks = [
            f"[{i + 1}] Source: {doc['source']} | Section: {doc['title']} (score={doc['score']})\n{doc['snippet']}"
            for i, doc in enumerate(retrieved_docs)
        ]
        context_text = "\n\n".join(context_blocks) if context_blocks else "No relevant policy snippets retrieved."
        tool_section = f"\nTool Results:\n{tool_context}\n" if tool_context else ""

        return (
            "You are a concise, accurate AI Customer Support Specialist.\n"
            "Rules:\n"
            "1. Answer strictly using the verified Policy Context and Tool Results below.\n"
            "2. Do not invent order details, timelines, or policies not supported by the context.\n"
            "3. Cite policy sources inline (e.g., `[refund_policy.md]`).\n"
            "4. If the context does not answer the question, state that clearly and offer human escalation.\n\n"
            f"Policy Context:\n{context_text}\n"
            f"{tool_section}\n"
            f"Customer Question: {query}\n"
            "Grounded Answer:"
        )

    def query(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        """Run end-to-end FAISS retrieval, prompt construction, and grounded answer generation."""
        docs = self.retrieve(query, top_k=top_k)
        prompt = self.build_grounded_prompt(query, docs)
        answer = generate_llm_or_fallback(query=query, prompt=prompt, retrieved_docs=docs, tool_results={})
        return {
            "query": query,
            "answer": answer,
            "sources": docs,
            "embedding_backend": self.embedding_backend,
            "grounded_prompt": prompt,
        }


def generate_llm_or_fallback(
    query: str,
    prompt: str,
    retrieved_docs: list[dict[str, Any]],
    tool_results: dict[str, Any],
) -> str:
    """Generate a grounded reply via OpenAI if OPENAI_API_KEY is configured, else deterministic fallback."""
    if settings.OPENAI_API_KEY:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]

            client = OpenAI(api_key=settings.OPENAI_API_KEY, timeout=settings.OPENAI_TIMEOUT_SECONDS)
            completion = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": "Answer accurately and concisely using only the provided context."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = completion.choices[0].message.content
            if content and content.strip():
                return content.strip()
        except Exception:
            pass

    return _deterministic_grounded_response(query, retrieved_docs, tool_results)


def _deterministic_grounded_response(
    query: str,
    retrieved_docs: list[dict[str, Any]],
    tool_results: dict[str, Any],
) -> str:
    """Synthesize a crisp, fully grounded reply directly from tool results and retrieved docs."""
    parts: list[str] = []

    if "lookup_order" in tool_results:
        order = tool_results["lookup_order"]
        if order.get("found"):
            trk = f", Tracking: {order['tracking_number']}" if order.get("tracking_number") else ""
            delivered = f", Delivered: {order['delivery_date']}" if order.get("delivery_date") else ""
            parts.append(
                f"Order `{order['order_id']}` ({order['item_name']}, ${order['amount']:.2f}) is currently "
                f"**{order['status']}**{delivered}{trk}."
            )
        else:
            parts.append(order.get("message", "I could not locate that order ID in our records."))

    if "check_refund_eligibility" in tool_results:
        ref = tool_results["check_refund_eligibility"]
        if ref.get("checked"):
            parts.append(f"Refund eligibility: {ref['reason']}")

    if "escalate_to_human" in tool_results:
        esc = tool_results["escalate_to_human"]
        parts.append(
            f"I have escalated this request and created priority ticket **`{esc['ticket_id']}`** "
            f"(Queue: `{esc['route_queue']}`, Priority: `{esc['priority']}`). "
            "A specialist will review and follow up shortly."
        )

    if retrieved_docs:
        top_doc = retrieved_docs[0]
        # Extract concise relevant sentences from the top policy chunk
        snippet = re.sub(r"\s+", " ", top_doc["snippet"]).strip()
        if len(snippet) > 360:
            snippet = snippet[:357].rsplit(" ", 1)[0] + "..."
        if parts:
            parts.append(f"Relevant policy guidance (`{top_doc['source']}`): {snippet}")
        else:
            parts.append(f"Based on our **{top_doc['title']}** (`{top_doc['source']}`): {snippet}")
            if len(retrieved_docs) > 1 and retrieved_docs[1]["source"] != top_doc["source"]:
                second = retrieved_docs[1]
                sec_snip = re.sub(r"\s+", " ", second["snippet"]).strip()
                if len(sec_snip) > 200:
                    sec_snip = sec_snip[:197].rsplit(" ", 1)[0] + "..."
                parts.append(f"Additional detail (`{second['source']}`): {sec_snip}")

    if not parts:
        return (
            f"I couldn't find exact policy documentation for \"{query}\". "
            "Please share an Order ID (e.g., `ORD-1001`) or let me know if you'd like me to escalate this to a human agent."
        )

    return "\n\n".join(parts)


rag_engine = RAGEngine()
