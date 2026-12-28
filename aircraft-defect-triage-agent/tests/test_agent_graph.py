"""Integration tests for the LangGraph triage workflow (conditional routing + HITL interrupts)."""

from pathlib import Path
from langgraph.types import Command

from src.agent.graph import build_triage_graph
from src.agent.tools import AgentToolbox
from src.analytics import SDRAnalyticsStore
from src.config import Settings
from src.data_pipeline import generate_synthetic_sdr_dataset
from src.schemas import SimilarCase


class StubSearchIndex:
    """Fast deterministic in-memory retriever so CI tests run without downloading HuggingFace weights."""

    def __init__(self, low_similarity: bool = False):
        self.low_similarity = low_similarity

    def search(self, query: str, top_k: int = 5, ata_filter=None) -> list[SimilarCase]:
        score = 0.25 if self.low_similarity else 0.84
        return [
            SimilarCase(
                control_number=f"SDR-2023-0000{i}",
                difficulty_date="2023-06-15",
                year=2023,
                ata_chapter="57",
                ata_name="Wings",
                jasc_code="5720",
                aircraft_model="A320-232",
                part_name="WING RIB",
                part_condition="CORRODED",
                description="Wing rib corrosion near fuel tank boundary under degraded sealant.",
                similarity_score=score,
            )
            for i in range(1, 4)
        ]


def test_full_agent_trend_reject_and_approve_loop(tmp_path: Path):
    settings = Settings(llm_provider="mock", duckdb_path=tmp_path / "sdr.duckdb")
    analytics = SDRAnalyticsStore(settings.duckdb_path)
    analytics.load_dataframe(generate_synthetic_sdr_dataset(num_records=250, seed=42))

    toolbox = AgentToolbox(search_index=StubSearchIndex(low_similarity=False), analytics=analytics)
    graph = build_triage_graph(settings=settings, toolbox=toolbox)
    cfg = {"configurable": {"thread_id": "test-approve-loop"}}

    # 1. Start triage -> should run search, run DuckDB trend analysis, draft 5-Why, and pause at human_approval
    graph.invoke(
        {
            "thread_id": "test-approve-loop",
            "defect_description": "Corrosion found on wing rib near fuel tank",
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
    snap = graph.get_state(cfg)
    assert snap.values["trend_executed"] is True
    assert snap.values["draft_report"] is not None
    assert snap.tasks[0].interrupts[0].value["type"] == "approval"

    # 2. Engineer rejects with feedback -> agent revises draft and pauses at approval again
    graph.invoke(
        Command(resume={"decision": "reject", "engineer_feedback": "Check sealant batch number."}),
        config=cfg,
    )
    snap2 = graph.get_state(cfg)
    assert "sealant batch number" in snap2.values["draft_report"]["root_cause_summary"].lower()
    assert snap2.tasks[0].interrupts[0].value["type"] == "approval"

    # 3. Engineer approves -> graph finalizes & logs into DuckDB
    graph.invoke(
        Command(resume={"decision": "approve", "engineer_name": "Lead ME"}),
        config=cfg,
    )
    snap3 = graph.get_state(cfg)
    assert snap3.values["approval_status"] == "approved"
    assert not snap3.tasks
    assert analytics.get_summary_stats()["approved_reports_count"] == 1


def test_agent_requests_clarification_on_low_similarity(tmp_path: Path):
    settings = Settings(llm_provider="mock", duckdb_path=tmp_path / "sdr.duckdb")
    analytics = SDRAnalyticsStore(settings.duckdb_path)
    analytics.load_dataframe(generate_synthetic_sdr_dataset(num_records=150, seed=42))

    toolbox = AgentToolbox(search_index=StubSearchIndex(low_similarity=True), analytics=analytics)
    graph = build_triage_graph(settings=settings, toolbox=toolbox)
    cfg = {"configurable": {"thread_id": "test-clarify"}}

    graph.invoke(
        {
            "thread_id": "test-clarify",
            "defect_description": "Strange rattle near aft area",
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
    snap = graph.get_state(cfg)
    assert snap.tasks[0].interrupts[0].value["type"] == "clarification"

    # Supply clarification -> agent continues and drafts report
    graph.invoke(
        Command(resume={"clarification_response": "A320-232, corrosion on wing rib near fuel tank"}),
        config=cfg,
    )
    snap2 = graph.get_state(cfg)
    assert snap2.tasks[0].interrupts[0].value["type"] == "approval"
