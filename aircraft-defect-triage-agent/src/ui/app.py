"""Streamlit UI for the Aircraft Defect Triage Agent."""

from __future__ import annotations

import os
import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Aircraft Defect Triage Agent",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Aircraft Defect Triage Agent")
st.caption("LangGraph Agent • Sentence-Transformers + FAISS • DuckDB Analytics • FastAPI")

st.warning(
    "**Portfolio Demo Disclaimer:** This prototype uses public FAA Service Difficulty Reports (SDR) "
    "for workflow demonstration only. Do **not** use for airworthiness, maintenance release, or flight safety decisions."
)

# ---------------------------------------------------------------------------
# Sidebar: System Health & Sample Prompts
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System Status")
    try:
        health = httpx.get(f"{API_BASE_URL}/health", timeout=5.0).json()
        st.success("FastAPI Backend Online")
        st.metric("Indexed SDR Records", health.get("indexed_records", 0))
        st.text(f"LLM: {health.get('llm_provider')} / {health.get('llm_model')}")
    except Exception as exc:
        st.error(f"Backend unreachable at {API_BASE_URL}")
        st.caption(str(exc))

    st.divider()
    st.subheader("Quick Sample Defects")
    samples = [
        "Corrosion found on wing rib near fuel tank during C-check inspection",
        "Hydraulic fluid weeping past left main landing gear shock strut dynamic seal",
        "Bleed air loop overheat warning in cruise; bellows expansion joint cracked at weld seam",
        "Unusual squeaking noise somewhere near aft panel",  # Ambiguous -> triggers clarification path
    ]
    for idx, sample in enumerate(samples):
        if st.button(f"Load Sample {idx + 1}", key=f"sample_{idx}", use_container_width=True):
            st.session_state["defect_input"] = sample

# ---------------------------------------------------------------------------
# Main Defect Input Form
# ---------------------------------------------------------------------------
with st.form("triage_form"):
    col1, col2 = st.columns([3, 1])
    with col1:
        defect_text = st.text_area(
            "Enter Defect Observation",
            value=st.session_state.get(
                "defect_input",
                "Corrosion found on wing rib near fuel tank",
            ),
            height=90,
            placeholder="e.g., Corrosion found on wing rib near fuel tank during C-check borescope inspection",
        )
    with col2:
        aircraft_model = st.text_input("Aircraft Model (Optional)", placeholder="e.g., A320-232")
        engineer_name = st.text_input("Engineer Name", value="Manufacturing Engineer")

    submitted = st.form_submit_button("Run Triage Agent", type="primary", use_container_width=True)

if submitted and defect_text.strip():
    with st.spinner("Agent investigating defect (ATA classification → FAISS search → DuckDB trends → 5-Why draft)..."):
        resp = httpx.post(
            f"{API_BASE_URL}/triage/start",
            json={
                "defect_description": defect_text.strip(),
                "aircraft_model": aircraft_model.strip() or None,
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        st.session_state["triage_state"] = resp.json()
        st.session_state["engineer_name"] = engineer_name

# ---------------------------------------------------------------------------
# Render Agent Investigation & HITL Controls
# ---------------------------------------------------------------------------
state = st.session_state.get("triage_state")

if state:
    status = state.get("status")
    thread_id = state.get("thread_id")
    elapsed = state.get("elapsed_seconds")

    # Header KPI row
    ident = state.get("identification") or {}
    trend = state.get("trend_analysis") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ATA Chapter", f"ATA {ident.get('suspected_ata_chapter', '--')}", ident.get("suspected_ata_name", ""))
    c2.metric("Part Identified", ident.get("part_name", "--"), ident.get("defect_mode", ""))
    c3.metric("Similar Cases Found", len(state.get("similar_cases", [])))
    c4.metric(
        "Recurrence Status",
        "SPIKING" if trend.get("is_spiking") else ("Recurring" if trend.get("is_recurring") else "Low / N/A"),
        f"{elapsed}s" if elapsed is not None else "",
    )

    # HITL #1: Agent asks for clarification
    if status == "awaiting_clarification":
        st.info(f"**Agent requests clarification:** {state.get('interrupt_payload', {}).get('question', '')}")
        clarification_text = st.text_input(
            "Provide additional engineering context",
            placeholder="e.g., A320-232, aft fuselage station FR47, corrosion noticed under cargo floor panel",
        )
        if st.button("Submit Clarification & Continue", type="primary"):
            with st.spinner("Re-investigating with your added details..."):
                r = httpx.post(
                    f"{API_BASE_URL}/triage/{thread_id}/resume",
                    json={
                        "action_type": "clarification",
                        "clarification_response": clarification_text,
                    },
                    timeout=90.0,
                )
                r.raise_for_status()
                st.session_state["triage_state"] = r.json()
                st.rerun()

    # Evidence Tabs
    tab_report, tab_cases, tab_trends, tab_trace = st.tabs(
        ["5-Why Draft & Approval", "Similar FAA SDR Cases", "DuckDB Recurrence Trends", "Agent Decision Trace"]
    )

    with tab_report:
        report = state.get("draft_report")
        if report:
            st.subheader(report.get("title", "5-Why Triage Report"))
            st.markdown(f"**Severity Assessment:** `{report.get('severity_assessment')}`")
            st.markdown(f"**Recurrence Summary:** {report.get('recurrence_status')}")
            st.markdown(f"**Problem Statement:** {report.get('problem_statement')}")

            st.markdown("#### 5-Why Analysis")
            for step in report.get("five_whys", []):
                cites = ", ".join(step.get("supporting_sdr_ids", [])) or "Inspection Evidence"
                st.markdown(
                    f"**Why {step['level']}: {step['question']}**  \n"
                    f"{step['answer']}  \n"
                    f"*Cited SDRs:* `{cites}`"
                )

            st.markdown("#### Root Cause Summary")
            st.write(report.get("root_cause_summary"))

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### Containment Actions")
                for item in report.get("recommended_containment_actions", []):
                    st.markdown(f"- {item}")
            with col_b:
                st.markdown("#### Corrective Actions")
                for item in report.get("recommended_corrective_actions", []):
                    st.markdown(f"- {item}")

            st.caption(f"Cited FAA SDR Control Numbers: {', '.join(report.get('cited_sdr_cases', []))}")

            # HITL #2: Engineer Approval Gate
            st.divider()
            if status == "awaiting_approval":
                st.subheader("Engineer Approval Gate")
                feedback = st.text_area(
                    "Revision Feedback (optional if approving, recommended if rejecting)",
                    placeholder="e.g., Emphasize sealant re-application and include A320 fleet check in containment.",
                )
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("✅ Approve & Archive Report", type="primary", use_container_width=True):
                        r = httpx.post(
                            f"{API_BASE_URL}/triage/{thread_id}/resume",
                            json={
                                "action_type": "approval",
                                "decision": "approve",
                                "engineer_feedback": feedback or None,
                                "engineer_name": st.session_state.get("engineer_name", "Manufacturing Engineer"),
                            },
                            timeout=60.0,
                        )
                        r.raise_for_status()
                        st.session_state["triage_state"] = r.json()
                        st.rerun()
                with btn_col2:
                    if st.button("🔄 Reject & Request Revision", use_container_width=True):
                        r = httpx.post(
                            f"{API_BASE_URL}/triage/{thread_id}/resume",
                            json={
                                "action_type": "approval",
                                "decision": "reject",
                                "engineer_feedback": feedback or "Please refine the root cause and cite specific SDR cases more clearly.",
                                "engineer_name": st.session_state.get("engineer_name", "Manufacturing Engineer"),
                            },
                            timeout=90.0,
                        )
                        r.raise_for_status()
                        st.session_state["triage_state"] = r.json()
                        st.rerun()
            elif status == "completed":
                st.success(f"Report approved and archived to DuckDB (Thread: `{thread_id}`).")
        else:
            st.info("Waiting for clarification before drafting the 5-Why report.")

    with tab_cases:
        cases = state.get("similar_cases", [])
        if cases:
            df_cases = pd.DataFrame(cases)[
                ["control_number", "difficulty_date", "ata_chapter", "aircraft_model", "part_name", "part_condition", "similarity_score", "description"]
            ]
            st.dataframe(df_cases, use_container_width=True, hide_index=True)
        else:
            st.write("No similar cases retrieved yet.")

    with tab_trends:
        if trend:
            st.markdown(f"**Summary:** {trend.get('summary')}")
            yearly = trend.get("yearly_counts", {})
            if yearly:
                chart_df = pd.DataFrame(
                    {"Year": list(yearly.keys()), "SDR Count": list(yearly.values())}
                ).set_index("Year")
                st.bar_chart(chart_df)

            m_col, c_col = st.columns(2)
            with m_col:
                st.markdown("**Top Affected Aircraft Models**")
                st.dataframe(pd.DataFrame(trend.get("top_aircraft_models", [])), use_container_width=True, hide_index=True)
            with c_col:
                st.markdown("**Top Reported Conditions**")
                st.dataframe(pd.DataFrame(trend.get("top_conditions", [])), use_container_width=True, hide_index=True)
        else:
            st.info("Trend analysis was not triggered for this case (low recurrence or awaiting clarification).")

    with tab_trace:
        trace = state.get("decision_trace", [])
        if trace:
            st.dataframe(pd.DataFrame(trace), use_container_width=True, hide_index=True)
