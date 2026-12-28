"""Truly agentic LangGraph workflow for Aircraft Defect Triage with Human-in-the-Loop approval.

Graph Architecture:
    [START]
       │
       ▼
    identify_defect  ──► Extracts part, defect mode, aircraft model, and ATA chapter
       │
       ▼
    planner_agent    ──► LLM dynamically decides next step based on evidence:
       │                   • search_similar         (retrieve FAISS historical SDR cases)
       │                   • request_clarification  (HITL interrupt if matches are weak/missing)
       │                   • run_trend_analysis     (DuckDB SQL trend analysis if defect recurs)
       │                   • draft_report           (synthesize 5-Why report citing SDR cases)
       ├──► execute_search ─────────┐
       ├──► ask_clarification ──────┤  (loops back to planner_agent with new evidence)
       ├──► execute_trend_analysis ─┘
       └──► draft_five_why
               │
               ▼
          human_approval  ──► LangGraph interrupt(): waits for Engineer Approve / Reject
               │
               ├── (Reject + feedback) ──► draft_five_why (revises report with engineer feedback)
               └── (Approve)           ──► finalize_report (logs audit record to DuckDB) ──► [END]
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agent.tools import AgentToolbox, heuristic_five_why_report, heuristic_identify_defect
from src.ata_codes import format_ata_catalog_for_prompt, get_ata_name
from src.config import Settings
from src.llm_client import build_chat_model, safe_structured_invoke
from src.schemas import (
    DefectIdentification,
    FiveWhyReport,
    PlannerDecision,
    SimilarCase,
    TrendAnalysisResult,
)

logger = logging.getLogger(__name__)


class TriageAgentState(TypedDict, total=False):
    thread_id: str
    defect_description: str
    aircraft_model: Optional[str]
    clarifications: list[str]

    identification: Optional[dict[str, Any]]
    similar_cases: list[dict[str, Any]]
    max_similarity: float
    trend_analysis: Optional[dict[str, Any]]

    search_executed: bool
    trend_executed: bool
    clarification_count: int
    step_count: int

    next_action: str
    pending_question: Optional[str]
    search_query_override: Optional[str]

    draft_report: Optional[dict[str, Any]]
    engineer_feedback: Optional[str]
    approval_status: str  # "pending" | "approved" | "rejected"
    approved_by: Optional[str]

    decision_trace: list[dict[str, Any]]


def build_triage_graph(settings: Settings, toolbox: AgentToolbox, checkpointer=None):
    """Compile and return the LangGraph triage state machine."""
    llm = build_chat_model(settings)
    ata_catalog = format_ata_catalog_for_prompt()

    def _append_trace(state: TriageAgentState, node: str, action: str, detail: str) -> list[dict[str, Any]]:
        trace = list(state.get("decision_trace", []))
        trace.append({"node": node, "action": action, "detail": detail})
        return trace

    def _enriched_description(state: TriageAgentState) -> str:
        base = state["defect_description"]
        extras = state.get("clarifications", [])
        if extras:
            return base + " | Additional engineer details: " + " ; ".join(extras)
        return base

    # ------------------------------------------------------------------
    # Node 1: Identify part & ATA chapter
    # ------------------------------------------------------------------
    def identify_defect(state: TriageAgentState) -> dict[str, Any]:
        full_text = _enriched_description(state)
        aircraft_model = state.get("aircraft_model")

        messages = [
            SystemMessage(
                content=(
                    "You are a senior Aircraft Manufacturing & Reliability Engineer. "
                    "Given a defect report, identify the primary aircraft part, failure/defect mode, "
                    "aircraft model (if present), and the most accurate 2-digit ATA chapter from the catalog below.\n\n"
                    f"{ata_catalog}"
                )
            ),
            HumanMessage(
                content=f"Defect Report: {full_text}\nAircraft Model Context: {aircraft_model or 'Not specified'}"
            ),
        ]

        ident: DefectIdentification = safe_structured_invoke(
            llm=llm,
            schema_cls=DefectIdentification,
            messages=messages,
            fallback_fn=lambda: heuristic_identify_defect(full_text, aircraft_model),
        )
        # Ensure canonical chapter name & 2-digit zero-padding
        ident.suspected_ata_chapter = str(ident.suspected_ata_chapter).strip().zfill(2)[:2]
        ident.suspected_ata_name = get_ata_name(ident.suspected_ata_chapter)

        trace = _append_trace(
            state,
            "identify_defect",
            f"ATA {ident.suspected_ata_chapter} ({ident.suspected_ata_name})",
            f"Part={ident.part_name}, Mode={ident.defect_mode}, Confidence={ident.confidence:.2f}",
        )
        return {
            "identification": ident.model_dump(),
            "decision_trace": trace,
            "step_count": state.get("step_count", 0) + 1,
        }

    # ------------------------------------------------------------------
    # Node 2: Agentic Planner (LLM chooses next step dynamically)
    # ------------------------------------------------------------------
    def planner_agent(state: TriageAgentState) -> dict[str, Any]:
        step_count = state.get("step_count", 0)
        search_executed = state.get("search_executed", False)
        trend_executed = state.get("trend_executed", False)
        clarification_count = state.get("clarification_count", 0)
        similar_cases = state.get("similar_cases", [])
        max_sim = float(state.get("max_similarity", 0.0))
        ident = state.get("identification", {})

        # Safety valve to guarantee termination
        if step_count >= settings.max_agent_steps:
            decision = PlannerDecision(
                next_action="draft_report",
                reasoning="Reached maximum investigation step budget; proceeding to synthesize 5-Why report.",
            )
        else:
            def _deterministic_policy() -> PlannerDecision:
                if not search_executed:
                    return PlannerDecision(
                        next_action="search_similar",
                        reasoning="No historical SDR similarity search has been run yet.",
                    )
                if (len(similar_cases) == 0 or max_sim < settings.similarity_threshold) and clarification_count < 1:
                    return PlannerDecision(
                        next_action="request_clarification",
                        reasoning=(
                            f"Top semantic similarity ({max_sim:.2f}) is below threshold ({settings.similarity_threshold:.2f}); "
                            "asking the engineer for more detail before drafting."
                        ),
                        clarification_question=(
                            "No strong historical FAA SDR matches were found for this description. "
                            "Could you specify the exact aircraft model, structural zone/station, and how the defect was detected?"
                        ),
                    )
                if not trend_executed and len(similar_cases) >= settings.recurrence_min_matches:
                    return PlannerDecision(
                        next_action="run_trend_analysis",
                        reasoning=(
                            f"Found {len(similar_cases)} similar historical SDR cases (max similarity {max_sim:.2f}); "
                            "running DuckDB trend analysis to check whether the issue is recurring or spiking."
                        ),
                    )
                return PlannerDecision(
                    next_action="draft_report",
                    reasoning="Sufficient historical cases and recurrence evidence collected; ready to draft 5-Why report.",
                )

            messages = [
                SystemMessage(
                    content=(
                        "You are an autonomous Aircraft Defect Triage Agent orchestrator. "
                        "Inspect the current investigation state and choose the single best next_action:\n"
                        "- 'search_similar': if we have not yet searched historical FAA SDRs (or need a refined search after clarification).\n"
                        "- 'request_clarification': ONLY if search already ran, matches are weak/missing "
                        f"(max_similarity < {settings.similarity_threshold}), AND clarification_count == 0.\n"
                        "- 'run_trend_analysis': if search found >= 2 matching cases and trend_executed is False.\n"
                        "- 'draft_report': once we have searched (and checked trends if recurring) and are ready to write the 5-Why report.\n"
                        "Avoid repeating actions that already ran."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "defect_description": _enriched_description(state),
                            "identification": ident,
                            "search_executed": search_executed,
                            "num_similar_cases": len(similar_cases),
                            "max_similarity": max_sim,
                            "trend_executed": trend_executed,
                            "clarification_count": clarification_count,
                        },
                        indent=2,
                    )
                ),
            ]

            decision: PlannerDecision = safe_structured_invoke(
                llm=llm,
                schema_cls=PlannerDecision,
                messages=messages,
                fallback_fn=_deterministic_policy,
            )

            # Guardrails against redundant LLM loops
            if decision.next_action == "request_clarification" and clarification_count >= 1:
                decision = _deterministic_policy()
            elif decision.next_action == "run_trend_analysis" and trend_executed:
                decision = PlannerDecision(next_action="draft_report", reasoning="Trend analysis already completed.")
            elif decision.next_action == "search_similar" and search_executed:
                decision = _deterministic_policy()

        trace = _append_trace(state, "planner_agent", decision.next_action, decision.reasoning)
        return {
            "next_action": decision.next_action,
            "pending_question": decision.clarification_question,
            "search_query_override": decision.search_query_override,
            "decision_trace": trace,
            "step_count": step_count + 1,
        }

    def route_from_planner(state: TriageAgentState) -> str:
        return state.get("next_action", "draft_report")

    # ------------------------------------------------------------------
    # Node 3A: Execute FAISS Semantic Search
    # ------------------------------------------------------------------
    def execute_search(state: TriageAgentState) -> dict[str, Any]:
        query = state.get("search_query_override") or _enriched_description(state)
        cases = toolbox.search_similar(query=query, top_k=settings.top_k_results)
        max_sim = max((c.similarity_score for c in cases), default=0.0)

        trace = _append_trace(
            state,
            "execute_search",
            f"Retrieved {len(cases)} SDR cases",
            f"Top similarity={max_sim:.3f}; top IDs={[c.control_number for c in cases[:3]]}",
        )
        return {
            "similar_cases": [c.model_dump() for c in cases],
            "max_similarity": max_sim,
            "search_executed": True,
            "search_query_override": None,
            "decision_trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 3B: Ask Engineer for Clarification (HITL Interrupt #1)
    # ------------------------------------------------------------------
    def ask_clarification(state: TriageAgentState) -> dict[str, Any]:
        question = state.get("pending_question") or (
            "Please provide additional details (aircraft model, exact component location, and inspection method) "
            "so I can retrieve more relevant historical SDR cases."
        )
        # Pause execution and return payload to FastAPI / Streamlit
        engineer_reply = interrupt(
            {
                "type": "clarification",
                "question": question,
                "max_similarity_so_far": state.get("max_similarity", 0.0),
            }
        )
        reply_text = (
            engineer_reply.get("clarification_response", str(engineer_reply))
            if isinstance(engineer_reply, dict)
            else str(engineer_reply)
        )
        clarifications = list(state.get("clarifications", []))
        clarifications.append(reply_text)

        trace = _append_trace(
            state,
            "ask_clarification",
            "Received engineer detail",
            reply_text[:140],
        )
        # Reset search_executed so planner re-runs search with enriched context
        return {
            "clarifications": clarifications,
            "clarification_count": state.get("clarification_count", 0) + 1,
            "search_executed": False,
            "decision_trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 3C: Execute DuckDB Trend & Recurrence Analysis
    # ------------------------------------------------------------------
    def execute_trend_analysis(state: TriageAgentState) -> dict[str, Any]:
        ident = state.get("identification") or {}
        ata_chapter = ident.get("suspected_ata_chapter", "57")
        part_name = ident.get("part_name")
        defect_mode = ident.get("defect_mode")

        trend = toolbox.run_trend_analysis(
            ata_chapter=ata_chapter,
            part_name=part_name,
            defect_mode=defect_mode,
        )
        trace = _append_trace(
            state,
            "execute_trend_analysis",
            f"Recurring={trend.is_recurring}, Spiking={trend.is_spiking}",
            trend.summary,
        )
        return {
            "trend_analysis": trend.model_dump(),
            "trend_executed": True,
            "decision_trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 4: Draft Structured 5-Why Root Cause Report
    # ------------------------------------------------------------------
    def draft_five_why(state: TriageAgentState) -> dict[str, Any]:
        ident = DefectIdentification(**state["identification"])
        similar_cases = [SimilarCase(**c) for c in state.get("similar_cases", [])]
        trend = TrendAnalysisResult(**state["trend_analysis"]) if state.get("trend_analysis") else None
        feedback = state.get("engineer_feedback")

        cases_context = [
            {
                "control_number": c.control_number,
                "date": c.difficulty_date,
                "aircraft": c.aircraft_model,
                "part": c.part_name,
                "condition": c.part_condition,
                "similarity": c.similarity_score,
                "description": c.description,
            }
            for c in similar_cases
        ]

        messages = [
            SystemMessage(
                content=(
                    "You are an Airbus/FAA-literate Manufacturing Reliability Engineer drafting a structured 5-Why Root Cause Analysis. "
                    "STRICT GROUNDING RULES:\n"
                    "1. Cite ONLY Control Numbers actually present in the provided historical SDR cases (never invent SDR IDs).\n"
                    "2. Incorporate the DuckDB recurrence trend findings into the severity and root cause summary.\n"
                    "3. Provide exactly 5 progressive Why levels (level 1 through 5).\n"
                    "4. If engineer rejection feedback is provided, directly address every point raised.\n"
                    "5. Keep the report concise, actionable, and clearly marked as a demo prototype."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "defect_description": _enriched_description(state),
                        "identification": ident.model_dump(),
                        "similar_sdr_cases": cases_context,
                        "recurrence_trend": trend.model_dump() if trend else None,
                        "engineer_revision_feedback": feedback,
                    },
                    indent=2,
                )
            ),
        ]

        report: FiveWhyReport = safe_structured_invoke(
            llm=llm,
            schema_cls=FiveWhyReport,
            messages=messages,
            fallback_fn=lambda: heuristic_five_why_report(
                defect_description=_enriched_description(state),
                identification=ident,
                similar_cases=similar_cases,
                trend=trend,
                engineer_feedback=feedback,
            ),
        )

        # Enforce strict citation grounding: strip any hallucinated SDR IDs
        valid_ids = {c.control_number for c in similar_cases}
        report.cited_sdr_cases = [cid for cid in report.cited_sdr_cases if cid in valid_ids] or list(valid_ids)
        for step in report.five_whys:
            step.supporting_sdr_ids = [cid for cid in step.supporting_sdr_ids if cid in valid_ids]

        trace = _append_trace(
            state,
            "draft_five_why",
            "Drafted 5-Why report",
            f"Cited {len(report.cited_sdr_cases)} SDR case(s); severity={report.severity_assessment}",
        )
        return {
            "draft_report": report.model_dump(),
            "approval_status": "pending",
            "decision_trace": trace,
        }

    # ------------------------------------------------------------------
    # Node 5: Human-in-the-Loop Engineer Approval (HITL Interrupt #2)
    # ------------------------------------------------------------------
    def human_approval(state: TriageAgentState) -> dict[str, Any]:
        review = interrupt(
            {
                "type": "approval",
                "message": "Review the drafted 5-Why report and choose Approve or Reject (with optional revision feedback).",
                "draft_report": state.get("draft_report"),
            }
        )
        decision = "approve"
        feedback = None
        engineer_name = "Manufacturing Engineer"

        if isinstance(review, dict):
            decision = str(review.get("decision", "approve")).lower()
            feedback = review.get("engineer_feedback")
            engineer_name = review.get("engineer_name") or engineer_name
        elif isinstance(review, str):
            decision = review.lower()

        approved = decision == "approve"
        status = "approved" if approved else "rejected"
        trace = _append_trace(
            state,
            "human_approval",
            f"Engineer {status}",
            feedback or f"Reviewed by {engineer_name}",
        )
        return {
            "approval_status": status,
            "engineer_feedback": feedback,
            "approved_by": engineer_name,
            "decision_trace": trace,
        }

    def route_after_approval(state: TriageAgentState) -> str:
        if state.get("approval_status") == "approved":
            return "finalize_report"
        return "draft_five_why"

    # ------------------------------------------------------------------
    # Node 6: Persist Approved Report to DuckDB Audit Log
    # ------------------------------------------------------------------
    def finalize_report(state: TriageAgentState) -> dict[str, Any]:
        ident = state.get("identification") or {}
        report = state.get("draft_report") or {}
        report_id = f"TRIAGE-{uuid.uuid4().hex[:8].upper()}"

        toolbox.analytics.save_approved_report(
            report_id=report_id,
            thread_id=state.get("thread_id", "unknown"),
            engineer_name=state.get("approved_by") or "Manufacturing Engineer",
            ata_chapter=str(ident.get("suspected_ata_chapter", "00")),
            part_name=str(ident.get("part_name", "Unknown")),
            defect_description=_enriched_description(state),
            report_json=json.dumps(report),
        )
        trace = _append_trace(
            state,
            "finalize_report",
            f"Saved {report_id}",
            "Approved 5-Why report archived in DuckDB audit table.",
        )
        return {"decision_trace": trace}

    # ------------------------------------------------------------------
    # Assemble Graph
    # ------------------------------------------------------------------
    builder = StateGraph(TriageAgentState)
    builder.add_node("identify_defect", identify_defect)
    builder.add_node("planner_agent", planner_agent)
    builder.add_node("execute_search", execute_search)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("execute_trend_analysis", execute_trend_analysis)
    builder.add_node("draft_five_why", draft_five_why)
    builder.add_node("human_approval", human_approval)
    builder.add_node("finalize_report", finalize_report)

    builder.add_edge(START, "identify_defect")
    builder.add_edge("identify_defect", "planner_agent")

    builder.add_conditional_edges(
        "planner_agent",
        route_from_planner,
        {
            "search_similar": "execute_search",
            "request_clarification": "ask_clarification",
            "run_trend_analysis": "execute_trend_analysis",
            "draft_report": "draft_five_why",
        },
    )

    builder.add_edge("execute_search", "planner_agent")
    builder.add_edge("ask_clarification", "identify_defect")
    builder.add_edge("execute_trend_analysis", "planner_agent")

    builder.add_edge("draft_five_why", "human_approval")
    builder.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "finalize_report": "finalize_report",
            "draft_five_why": "draft_five_why",
        },
    )
    builder.add_edge("finalize_report", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)
