"""Strict temporal evaluation suite for the Aircraft Defect Triage Agent.

Methodology:
1. Chronological Split: Train baseline & index FAISS ONLY on older years (year <= split_year).
   Evaluate ONLY on newer held-out years (year > split_year).
2. Leakage Prevention: Strip all explicit ATA/JASC code tokens from test queries before inference.
3. Metrics Reported:
   - ATA System-Code Accuracy & Macro-F1: TF-IDF+LR Baseline vs. Embedding k-NN vs. Agent Identifier
   - Retrieval Recall@5: % of held-out defects where >= 1 of top-5 retrieved cases shares the true ATA chapter
   - End-to-End Time per Report (Mean, P50, P95 latency in seconds)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.agent.graph import build_triage_graph
from src.agent.tools import AgentToolbox
from src.analytics import SDRAnalyticsStore
from src.ata_codes import strip_ata_leakage
from src.baseline import ATABaselineClassifier
from src.config import get_settings
from src.data_pipeline import load_or_generate_sdr_data
from src.search_index import SDRSearchIndex


def run_evaluation(split_year: int = 2022, max_agent_samples: int = 20, skip_embeddings: bool = False) -> dict:
    settings = get_settings()
    df = load_or_generate_sdr_data(settings.raw_data_dir, settings.processed_data_dir)

    train_df = df[df["year"] <= split_year].reset_index(drop=True)
    test_df = df[df["year"] > split_year].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(f"Temporal split at year <= {split_year} produced empty train or test set.")

    # Leakage-free test inputs (hide ATA & JASC codes)
    test_queries = [
        strip_ata_leakage(f"{row.part_name}: {row.clean_description}")
        for row in test_df.itertuples(index=False)
    ]
    y_true = test_df["ata_chapter"].astype(str).str.zfill(2).tolist()

    # 1. Baseline TF-IDF + LogisticRegression
    t0 = time.perf_counter()
    baseline = ATABaselineClassifier().fit(train_df)
    baseline_preds = baseline.predict(test_queries)
    baseline_latency_ms = ((time.perf_counter() - t0) / len(test_queries)) * 1000.0

    baseline_acc = float(accuracy_score(y_true, baseline_preds))
    baseline_f1 = float(f1_score(y_true, baseline_preds, average="macro", zero_division=0))

    results: dict = {
        "temporal_split": {
            "train_years": f"<= {split_year}",
            "test_years": f"> {split_year}",
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        "baseline_tfidf_lr": {
            "ata_accuracy": round(baseline_acc, 4),
            "ata_macro_f1": round(baseline_f1, 4),
            "avg_inference_ms": round(baseline_latency_ms, 3),
        },
    }

    if not skip_embeddings:
        # 2. Dense Retrieval (Sentence-Transformers + FAISS trained strictly on <= split_year)
        search_index = SDRSearchIndex(embedding_model_name=settings.embedding_model)
        search_index.build(train_df, save=False)

        knn_preds: list[str] = []
        recall_at_5_hits = 0
        part_match_hits = 0

        for query, true_ata, true_part in zip(test_queries, y_true, test_df["part_name"].tolist()):
            top5 = search_index.search(query, top_k=5)
            pred_ata, _ = search_index.predict_ata_knn(query, top_k=5)
            knn_preds.append(pred_ata)

            if any(c.ata_chapter == true_ata for c in top5):
                recall_at_5_hits += 1
            if any(c.ata_chapter == true_ata and c.part_name.lower() == str(true_part).lower() for c in top5):
                part_match_hits += 1

        results["dense_faiss_retriever"] = {
            "ata_knn_accuracy": round(float(accuracy_score(y_true, knn_preds)), 4),
            "ata_knn_macro_f1": round(float(f1_score(y_true, knn_preds, average="macro", zero_division=0)), 4),
            "recall_at_5_ata": round(recall_at_5_hits / len(test_queries), 4),
            "recall_at_5_exact_part": round(part_match_hits / len(test_queries), 4),
        }

        # 3. End-to-End Agent Timing & ATA Accuracy on sample of held-out defects
        temp_db = Path("eval/results/eval_temp.duckdb")
        analytics = SDRAnalyticsStore(temp_db)
        analytics.load_dataframe(train_df)
        toolbox = AgentToolbox(search_index=search_index, analytics=analytics)
        graph = build_triage_graph(settings=settings, toolbox=toolbox)

        sample_n = min(max_agent_samples, len(test_queries))
        agent_latencies: list[float] = []
        agent_preds: list[str] = []

        for idx in range(sample_n):
            q = test_queries[idx]
            cfg = {"configurable": {"thread_id": f"eval-{idx}"}}
            t_start = time.perf_counter()
            graph.invoke(
                {
                    "thread_id": f"eval-{idx}",
                    "defect_description": q,
                    "clarifications": [],
                    "similar_cases": [],
                    "max_similarity": 0.0,
                    "search_executed": False,
                    "trend_executed": False,
                    "clarification_count": 0,
                    "step_count": 0,
                    "decision_trace": [],
                },
                config=cfg,
            )
            agent_latencies.append(time.perf_counter() - t_start)
            snap = graph.get_state(cfg)
            ident = (snap.values or {}).get("identification") or {}
            agent_preds.append(str(ident.get("suspected_ata_chapter", "00")).zfill(2))

        if temp_db.exists():
            temp_db.unlink()

        results["end_to_end_agent"] = {
            "samples_evaluated": sample_n,
            "llm_provider": settings.llm_provider,
            "ata_accuracy": round(float(accuracy_score(y_true[:sample_n], agent_preds)), 4),
            "mean_seconds_per_report": round(float(statistics.mean(agent_latencies)), 3),
            "p50_seconds_per_report": round(float(np.percentile(agent_latencies, 50)), 3),
            "p95_seconds_per_report": round(float(np.percentile(agent_latencies, 95)), 3),
        }

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "latest_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run temporal evaluation for Aircraft Defect Triage Agent.")
    parser.add_argument("--split-year", type=int, default=2022, help="Train/index on <= split_year, test on > split_year")
    parser.add_argument("--max-agent-samples", type=int, default=15, help="Held-out samples to run through full LangGraph agent")
    parser.add_argument("--skip-embeddings", action="store_true", help="Only run fast TF-IDF baseline benchmark")
    args = parser.parse_args()
    run_evaluation(
        split_year=args.split_year,
        max_agent_samples=args.max_agent_samples,
        skip_embeddings=args.skip_embeddings,
    )
