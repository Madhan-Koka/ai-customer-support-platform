"""Supervised intent classification and queue routing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.config import INTENT_TO_QUEUE, settings


class IntentRouter:
    """TF-IDF + Scikit-learn intent classifier with calibrated probabilities and queue routing."""

    def __init__(
        self,
        model_path: Path | None = None,
        confidence_threshold: float | None = None,
        algorithm: Literal["logreg", "linear_svc"] = "logreg",
    ) -> None:
        self.model_path = model_path or settings.INTENT_MODEL_PATH
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.INTENT_CONFIDENCE_THRESHOLD
        )
        self.algorithm = algorithm
        self.pipeline: Pipeline | None = None
        self.classes_: list[str] = []
        self.training_metrics: dict[str, float] = {}

    def _build_pipeline(self) -> Pipeline:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=5000,
        )
        if self.algorithm == "linear_svc":
            classifier: Any = CalibratedClassifierCV(LinearSVC(C=1.5, class_weight="balanced"), cv=3)
        else:
            classifier = LogisticRegression(
                max_iter=1000,
                C=4.0,
                class_weight="balanced",
                random_state=42,
            )
        return Pipeline([("tfidf", vectorizer), ("clf", classifier)])

    def train(self, csv_path: Path | None = None, save: bool = True) -> dict[str, float]:
        """Train on labeled CSV data, record validation metrics, and persist artifact."""
        dataset_path = csv_path or settings.INTENT_TRAINING_CSV
        if not dataset_path.exists():
            raise FileNotFoundError(f"Intent training CSV not found: {dataset_path}")

        df = pd.read_csv(dataset_path).dropna(subset=["text", "intent"])
        texts = df["text"].astype(str).tolist()
        labels = df["intent"].astype(str).tolist()

        # Holdout validation split for realistic training sanity metrics
        metrics: dict[str, float] = {"samples": float(len(texts))}
        if len(set(labels)) > 1 and len(texts) >= 24:
            x_train, x_val, y_train, y_val = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
            eval_pipe = self._build_pipeline()
            eval_pipe.fit(x_train, y_train)
            y_pred = eval_pipe.predict(x_val)
            metrics["val_accuracy"] = round(float(accuracy_score(y_val, y_pred)), 4)
            metrics["val_f1_macro"] = round(float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 4)

        # Fit final model on full dataset
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(texts, labels)
        self.classes_ = [str(c) for c in self.pipeline.classes_]
        self.training_metrics = metrics

        if save:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "pipeline": self.pipeline,
                    "classes": self.classes_,
                    "algorithm": self.algorithm,
                    "metrics": self.training_metrics,
                },
                self.model_path,
            )
        return self.training_metrics

    def load(self, auto_train: bool = True) -> None:
        """Load trained classifier artifact from disk, optionally training if absent."""
        if self.model_path.exists():
            artifact = joblib.load(self.model_path)
            self.pipeline = artifact["pipeline"]
            self.classes_ = list(artifact.get("classes", self.pipeline.classes_))
            self.algorithm = artifact.get("algorithm", self.algorithm)
            self.training_metrics = dict(artifact.get("metrics", {}))
            return

        if auto_train:
            self.train()
        else:
            raise FileNotFoundError(f"Intent model artifact not found: {self.model_path}")

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        """Predict intent, confidence score, and queue route for an input utterance."""
        if self.pipeline is None:
            self.load(auto_train=True)
        assert self.pipeline is not None

        cleaned = text.strip()
        if not cleaned:
            return {
                "text": text,
                "intent": "general_inquiry",
                "confidence": 0.0,
                "route_queue": "human_escalation",
                "low_confidence_fallback": True,
                "top_predictions": [],
            }

        probs = self.pipeline.predict_proba([cleaned])[0]
        ranked_idx = np.argsort(probs)[::-1]
        best_idx = int(ranked_idx[0])
        predicted_intent = str(self.classes_[best_idx])
        confidence = float(probs[best_idx])

        low_confidence = confidence < self.confidence_threshold
        route_queue = (
            "human_escalation"
            if low_confidence
            else INTENT_TO_QUEUE.get(predicted_intent, "general")
        )

        top_predictions = [
            {"intent": str(self.classes_[int(i)]), "confidence": round(float(probs[int(i)]), 4)}
            for i in ranked_idx[:top_k]
        ]

        return {
            "text": cleaned,
            "intent": predicted_intent,
            "confidence": round(confidence, 4),
            "route_queue": route_queue,
            "low_confidence_fallback": low_confidence,
            "top_predictions": top_predictions,
        }


class OptionalHuggingFaceClassifier:
    """Optional zero-shot Hugging Face Transformers interface (not loaded by default)."""

    def __init__(self, model_name: str = "facebook/bart-large-mnli") -> None:
        self.model_name = model_name
        self._pipe: Any = None

    def _ensure_loaded(self) -> None:
        if self._pipe is None:
            from transformers import pipeline  # type: ignore[import-untyped]

            self._pipe = pipeline("zero-shot-classification", model=self.model_name)

    def predict(self, text: str, candidate_labels: list[str] | None = None) -> dict[str, Any]:
        """Classify text using a Hugging Face zero-shot model."""
        self._ensure_loaded()
        labels = candidate_labels or list(INTENT_TO_QUEUE.keys())
        result = self._pipe(text, candidate_labels=labels)
        top_intent = str(result["labels"][0])
        confidence = float(result["scores"][0])
        return {
            "text": text,
            "intent": top_intent,
            "confidence": round(confidence, 4),
            "route_queue": INTENT_TO_QUEUE.get(top_intent, "general"),
            "low_confidence_fallback": confidence < settings.INTENT_CONFIDENCE_THRESHOLD,
            "top_predictions": [
                {"intent": str(lbl), "confidence": round(float(sc), 4)}
                for lbl, sc in list(zip(result["labels"], result["scores"]))[:3]
            ],
        }


intent_router = IntentRouter()
