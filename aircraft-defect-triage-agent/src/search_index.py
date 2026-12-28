"""Semantic search index built on Sentence-Transformers and FAISS (cosine similarity)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.ata_codes import strip_ata_leakage
from src.schemas import SimilarCase

logger = logging.getLogger(__name__)


class SDRSearchIndex:
    """Dense vector search over historical FAA SDR records using FAISS IndexFlatIP."""

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
    ):
        self.embedding_model_name = embedding_model_name
        self.index_path = Path(index_path) if index_path else None
        self.meta_path = Path(meta_path) if meta_path else None
        self._model = None
        self._index = None
        self._metadata: Optional[pd.DataFrame] = None

    def _load_encoder(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.embedding_model_name)
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        encoder = self._load_encoder()
        embeddings = encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype="float32")

    def build(self, df: pd.DataFrame, save: bool = True) -> int:
        """Embed cleaned leakage-free SDR texts and build FAISS inner-product index."""
        import faiss

        if df.empty:
            raise ValueError("Cannot build FAISS index from an empty DataFrame.")

        texts = df["search_text"].astype(str).tolist()
        vectors = self.encode(texts)
        dim = vectors.shape[1]

        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self._index = index
        self._metadata = df.reset_index(drop=True).copy()

        if save and self.index_path and self.meta_path:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            self.meta_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.index_path))
            self._metadata.to_parquet(self.meta_path, index=False)
            logger.info("Saved FAISS index (%d vectors) to %s", index.ntotal, self.index_path)

        return int(index.ntotal)

    def load(self) -> None:
        """Load persisted FAISS index and parquet metadata from disk."""
        import faiss

        if not self.index_path or not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}. Run scripts/bootstrap.py first.")
        if not self.meta_path or not self.meta_path.exists():
            raise FileNotFoundError(f"Metadata parquet not found at {self.meta_path}. Run scripts/bootstrap.py first.")

        self._index = faiss.read_index(str(self.index_path))
        self._metadata = pd.read_parquet(self.meta_path)

    def search(self, query: str, top_k: int = 5, ata_filter: Optional[str] = None) -> list[SimilarCase]:
        """Retrieve top-k semantically similar historical SDR cases."""
        if self._index is None or self._metadata is None:
            self.load()

        clean_query = strip_ata_leakage(query)
        q_vec = self.encode([clean_query])

        fetch_k = min(len(self._metadata), max(top_k * 4, 20)) if ata_filter else min(len(self._metadata), top_k)
        scores, indices = self._index.search(q_vec, fetch_k)

        results: list[SimilarCase] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self._metadata.iloc[int(idx)]
            if ata_filter and str(row["ata_chapter"]).zfill(2) != str(ata_filter).zfill(2):
                continue
            results.append(
                SimilarCase(
                    control_number=str(row["control_number"]),
                    difficulty_date=str(row["difficulty_date"]),
                    year=int(row["year"]),
                    ata_chapter=str(row["ata_chapter"]).zfill(2),
                    ata_name=str(row["ata_name"]),
                    jasc_code=str(row["jasc_code"]),
                    aircraft_model=str(row["aircraft_model"]),
                    part_name=str(row["part_name"]),
                    part_condition=str(row["part_condition"]),
                    description=str(row["clean_description"]),
                    similarity_score=round(float(score), 4),
                )
            )
            if len(results) >= top_k:
                break

        return results

    def predict_ata_knn(self, query: str, top_k: int = 5) -> tuple[str, float]:
        """Weighted k-NN ATA chapter prediction using dense embeddings (useful for evaluation benchmark)."""
        cases = self.search(query, top_k=top_k)
        if not cases:
            return "00", 0.0
        votes: dict[str, float] = {}
        total_w = 0.0
        for case in cases:
            w = max(case.similarity_score, 0.01)
            votes[case.ata_chapter] = votes.get(case.ata_chapter, 0.0) + w
            total_w += w
        best_ata = max(votes, key=votes.get)
        confidence = round(votes[best_ata] / total_w, 4) if total_w > 0 else 0.0
        return best_ata, confidence
