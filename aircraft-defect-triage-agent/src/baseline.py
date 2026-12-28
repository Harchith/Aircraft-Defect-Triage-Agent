"""Simple TF-IDF + Logistic Regression baseline for ATA system-code classification."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ata_codes import strip_ata_leakage


class ATABaselineClassifier:
    """Fast lexical baseline to benchmark the AI agent and dense retriever against."""

    def __init__(self) -> None:
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)),
            ]
        )

    def fit(self, df: pd.DataFrame) -> "ATABaselineClassifier":
        texts = df["clean_description"].fillna("").astype(str).apply(strip_ata_leakage)
        labels = df["ata_chapter"].astype(str).str.zfill(2)
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        sanitized = [strip_ata_leakage(t) for t in texts]
        return list(self.pipeline.predict(sanitized))

    def predict_one(self, text: str) -> tuple[str, float]:
        sanitized = [strip_ata_leakage(text)]
        probs = self.pipeline.predict_proba(sanitized)[0]
        best_idx = int(probs.argmax())
        label = str(self.pipeline.classes_[best_idx])
        return label, round(float(probs[best_idx]), 4)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)

    @classmethod
    def load(cls, path: Path) -> "ATABaselineClassifier":
        obj = cls()
        with open(path, "rb") as f:
            obj.pipeline = pickle.load(f)
        return obj
