"""FastAPI service exposing the LangGraph Aircraft Defect Triage Agent and DuckDB Analytics."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command

from src.agent.graph import build_triage_graph
from src.agent.tools import AgentToolbox
from src.analytics import SDRAnalyticsStore
from src.config import Settings, get_settings
from src.data_pipeline import load_or_generate_sdr_data
from src.schemas import ResumeTriageRequest, StartTriageRequest, TriageResponse
from src.search_index import SDRSearchIndex

logger = logging.getLogger(__name__)


class AppContainer:
    settings: Settings
    analytics: SDRAnalyticsStore
    search_index: SDRSearchIndex
    graph: Any


container = AppContainer()


def initialize_runtime(settings: Optional[Settings] = None) -> AppContainer:
    """Load or bootstrap data, DuckDB, FAISS index, and compiled LangGraph workflow."""
    cfg = settings or get_settings()
    analytics = SDRAnalyticsStore(cfg.duckdb_path)
    search_index = SDRSearchIndex(
        embedding_model_name=cfg.embedding_model,
        index_path=cfg.faiss_index_path,
        meta_path=cfg.faiss_meta_path,
    )

    # Auto-bootstrap on first startup if artifacts do not yet exist
    if not cfg.faiss_index_path.exists() or not cfg.faiss_meta_path.exists():
        logger.info("Artifacts missing; bootstrapping dataset, DuckDB, and FAISS index...")
        df = load_or_generate_sdr_data(cfg.raw_data_dir, cfg.processed_data_dir)
        analytics.load_dataframe(df)
        search_index.build(df, save=True)
    else:
        search_index.load()
        summary = analytics.get_summary_stats()
        if summary.get("total_records", 0) == 0:
            import pandas as pd

            df = pd.read_parquet(cfg.faiss_meta_path)
            analytics.load_dataframe(df)

    toolbox = AgentToolbox(search_index=search_index, analytics=analytics)
    graph = build_triage_graph(settings=cfg, toolbox=toolbox)

    container.settings = cfg
    container.analytics = analytics
    container.search_index = search_index
    container.graph = graph
    return container


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_runtime()
    yield


app = FastAPI(
    title="Aircraft Defect Triage Agent API",
    version="0.1.0",
    description=(
        "Agentic AI triage service powered by LangGraph, Sentence-Transformers + FAISS, "
        "and DuckDB over FAA Service Difficulty Reports (demo prototype only)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_graph_response(thread_id: str, elapsed: float) -> TriageResponse:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = container.graph.get_state(config)
    values = snapshot.values or {}

    interrupt_payload = None
    status = "completed"

    if snapshot.tasks:
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                interrupt_payload = task.interrupts[0].value
                itype = interrupt_payload.get("type") if isinstance(interrupt_payload, dict) else None
                status = "awaiting_clarification" if itype == "clarification" else "awaiting_approval"
                break

    return TriageResponse(
        thread_id=thread_id,
        status=status,
        interrupt_payload=interrupt_payload,
        identification=values.get("identification"),
        similar_cases=values.get("similar_cases", []),
        trend_analysis=values.get("trend_analysis"),
        draft_report=values.get("draft_report"),
        decision_trace=values.get("decision_trace", []),
        approval_status=values.get("approval_status"),
        elapsed_seconds=round(elapsed, 3),
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    stats = container.analytics.get_summary_stats()
    return {
        "status": "ok",
        "llm_provider": container.settings.llm_provider,
        "llm_model": container.settings.llm_model,
        "indexed_records": stats.get("total_records", 0),
    }


@app.get("/analytics/summary")
def analytics_summary() -> dict[str, Any]:
    return container.analytics.get_summary_stats()


@app.get("/analytics/trends/{ata_chapter}")
def analytics_trends(
    ata_chapter: str,
    part_keyword: Optional[str] = None,
    condition_keyword: Optional[str] = None,
) -> dict[str, Any]:
    trend = container.analytics.analyze_recurrence(
        ata_chapter=ata_chapter,
        part_keyword=part_keyword,
        condition_keyword=condition_keyword,
    )
    return trend.model_dump()


@app.post("/triage/start", response_model=TriageResponse)
def start_triage(payload: StartTriageRequest) -> TriageResponse:
    t0 = time.perf_counter()
    thread_id = payload.thread_id or f"triage-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "thread_id": thread_id,
        "defect_description": payload.defect_description.strip(),
        "aircraft_model": payload.aircraft_model,
        "clarifications": [],
        "similar_cases": [],
        "max_similarity": 0.0,
        "search_executed": False,
        "trend_executed": False,
        "clarification_count": 0,
        "step_count": 0,
        "decision_trace": [],
    }
    container.graph.invoke(initial_state, config=config)
    return _format_graph_response(thread_id, time.perf_counter() - t0)


@app.post("/triage/{thread_id}/resume", response_model=TriageResponse)
def resume_triage(thread_id: str, payload: ResumeTriageRequest) -> TriageResponse:
    t0 = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = container.graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Triage thread '{thread_id}' not found.")

    if payload.action_type == "clarification":
        if not payload.clarification_response:
            raise HTTPException(status_code=400, detail="clarification_response is required.")
        resume_data = {"clarification_response": payload.clarification_response}
    else:
        if payload.decision not in ("approve", "reject"):
            raise HTTPException(status_code=400, detail="decision must be 'approve' or 'reject'.")
        resume_data = {
            "decision": payload.decision,
            "engineer_feedback": payload.engineer_feedback,
            "engineer_name": payload.engineer_name,
        }

    container.graph.invoke(Command(resume=resume_data), config=config)
    return _format_graph_response(thread_id, time.perf_counter() - t0)


@app.get("/triage/{thread_id}/state", response_model=TriageResponse)
def get_triage_state(thread_id: str) -> TriageResponse:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = container.graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Triage thread '{thread_id}' not found.")
    return _format_graph_response(thread_id, elapsed=0.0)
