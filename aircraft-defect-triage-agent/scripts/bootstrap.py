"""One-command local setup: clean/generate FAA SDR data, load DuckDB, build FAISS index, and train baseline."""

from __future__ import annotations

import logging
from src.analytics import SDRAnalyticsStore
from src.baseline import ATABaselineClassifier
from src.config import get_settings
from src.data_pipeline import load_or_generate_sdr_data
from src.search_index import SDRSearchIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    logger.info("Step 1/4: Loading or generating FAA SDR dataset...")
    df = load_or_generate_sdr_data(settings.raw_data_dir, settings.processed_data_dir)

    logger.info("Step 2/4: Loading %d records into DuckDB (%s)...", len(df), settings.duckdb_path)
    analytics = SDRAnalyticsStore(settings.duckdb_path)
    analytics.load_dataframe(df)

    logger.info("Step 3/4: Building FAISS semantic index (%s)...", settings.embedding_model)
    search_index = SDRSearchIndex(
        embedding_model_name=settings.embedding_model,
        index_path=settings.faiss_index_path,
        meta_path=settings.faiss_meta_path,
    )
    search_index.build(df, save=True)

    logger.info("Step 4/4: Training TF-IDF + LogisticRegression baseline (%s)...", settings.baseline_model_path)
    baseline = ATABaselineClassifier().fit(df)
    baseline.save(settings.baseline_model_path)

    logger.info("Bootstrap complete! Summary: %s", analytics.get_summary_stats())


if __name__ == "__main__":
    main()
