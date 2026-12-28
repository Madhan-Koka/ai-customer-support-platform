"""One-command setup script: initialize DB, seed data, train intent router, build FAISS index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable when invoked as `python scripts/seed_and_train.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.database import seed_database
from app.intent_router import intent_router
from app.rag_engine import rag_engine


def main() -> None:
    print(f"=== Bootstrapping {settings.APP_NAME} ===")

    print("\n[1/3] Initializing database and seeding mock data...")
    db_stats = seed_database()
    print(json.dumps(db_stats, indent=2))

    print("\n[2/3] Training Scikit-learn intent classification pipeline...")
    intent_metrics = intent_router.train(settings.INTENT_TRAINING_CSV, save=True)
    print(f"Saved model artifact -> {settings.INTENT_MODEL_PATH}")
    print(json.dumps(intent_metrics, indent=2))

    print("\n[3/3] Chunking knowledge base and building FAISS vector index...")
    rag_stats = rag_engine.build_index(settings.KNOWLEDGE_BASE_DIR)
    print(f"Saved FAISS index -> {settings.FAISS_INDEX_PATH}")
    print(json.dumps(rag_stats, indent=2))

    print("\nSetup complete! Start the API server with:")
    print("  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
