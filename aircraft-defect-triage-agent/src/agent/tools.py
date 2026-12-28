"""Domain tools executed by the LangGraph Aircraft Defect Triage Agent."""

from __future__ import annotations

from typing import Optional

from src.analytics import SDRAnalyticsStore
from src.ata_codes import ATA_KEYWORDS, get_ata_name
from src.schemas import DefectIdentification, FiveWhyReport, FiveWhyStep, SimilarCase, TrendAnalysisResult
from src.search_index import SDRSearchIndex


def heuristic_identify_defect(defect_text: str, aircraft_model: Optional[str] = None) -> DefectIdentification:
    """Deterministic fallback identifier used in mock mode or if LLM structured output fails."""
    lower = defect_text.lower()
    best_ata = "57"
    best_hits = 0
    matched_term = "structural component"

    for ata, keywords in ATA_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in lower]
        if len(hits) > best_hits:
            best_hits = len(hits)
            best_ata = ata
            matched_term = hits[0]

    defect_mode = "unspecified anomaly"
    for mode in ("corrosion", "crack", "leak", "chafing", "wear", "seized", "overheat", "vibration", "loose", "delamination"):
        if mode in lower:
            defect_mode = mode
            break

    confidence = 0.85 if best_hits >= 2 else (0.70 if best_hits == 1 else 0.35)
    return DefectIdentification(
        part_name=matched_term.title(),
        aircraft_model=aircraft_model,
        defect_mode=defect_mode,
        suspected_ata_chapter=best_ata,
        suspected_ata_name=get_ata_name(best_ata),
        confidence=confidence,
        rationale=f"Matched component cue '{matched_term}' and defect mode '{defect_mode}' to ATA {best_ata}.",
    )


def heuristic_five_why_report(
    defect_description: str,
    identification: DefectIdentification,
    similar_cases: list[SimilarCase],
    trend: Optional[TrendAnalysisResult],
    engineer_feedback: Optional[str] = None,
) -> FiveWhyReport:
    """Deterministic fallback 5-Why report builder that strictly cites retrieved SDR Control Numbers."""
    cited_ids = [c.control_number for c in similar_cases[:5]]
    top_ref = cited_ids[:2] if cited_ids else []
    recurrence_text = trend.summary if trend else "No historical trend run."

    severity = "Requires Immediate Engineering Review" if (trend and trend.is_spiking) else (
        "High" if (trend and trend.is_recurring) else "Medium"
    )

    feedback_note = f" (Revised per engineer feedback: {engineer_feedback})" if engineer_feedback else ""

    whys = [
        FiveWhyStep(
            level=1,
            question=f"Why was {identification.defect_mode} found on {identification.part_name}?",
            answer=f"Observed condition matches reported defect '{defect_description}' in ATA {identification.suspected_ata_chapter} ({identification.suspected_ata_name}).",
            supporting_sdr_ids=top_ref,
        ),
        FiveWhyStep(
            level=2,
            question=f"Why did {identification.part_name} degrade under operating service?",
            answer=(
                f"Historical SDR evidence ({', '.join(cited_ids[:3]) if cited_ids else 'local inspection'}) "
                f"points to localized environmental/mechanical stress or protective barrier degradation."
            ),
            supporting_sdr_ids=cited_ids[:3],
        ),
        FiveWhyStep(
            level=3,
            question="Why did the protective barrier or component margin fail before scheduled replacement?",
            answer="Sealant/coating breakdown, moisture entrapment, or cyclical load concentration accelerated degradation between inspection intervals.",
            supporting_sdr_ids=cited_ids[:2],
        ),
        FiveWhyStep(
            level=4,
            question="Why was the early degradation not caught during routine line checks?",
            answer="Zonal access limitations and infrequent detailed NDT/borescope checks allow progressive defects to accumulate until heavy checks.",
            supporting_sdr_ids=cited_ids[2:4] if len(cited_ids) > 2 else top_ref,
        ),
        FiveWhyStep(
            level=5,
            question="Why does the maintenance/manufacturing process allow this condition to recur?",
            answer=(
                f"Fleet history shows {recurrence_text} Current preventive sealing/inspection standards "
                f"may require updated process controls or tighter inspection intervals.{feedback_note}"
            ),
            supporting_sdr_ids=cited_ids,
        ),
    ]

    return FiveWhyReport(
        title=f"5-Why Triage Report: ATA {identification.suspected_ata_chapter} — {identification.part_name} ({identification.defect_mode.title()})",
        problem_statement=defect_description,
        ata_chapter=identification.suspected_ata_chapter,
        ata_name=identification.suspected_ata_name,
        part_name=identification.part_name,
        severity_assessment=severity,
        recurrence_status=recurrence_text,
        five_whys=whys,
        root_cause_summary=(
            f"Progressive {identification.defect_mode} on {identification.part_name} (ATA {identification.suspected_ata_chapter}) "
            f"driven by barrier degradation and inspection-interval exposure, corroborated by {len(cited_ids)} historical FAA SDR case(s).{feedback_note}"
        ),
        recommended_containment_actions=[
            f"Perform targeted NDT / visual inspection on affected {identification.part_name} and adjacent structural/system interfaces.",
            "Measure defect dimensions against SRM / AMM allowable damage limits before further dispatch.",
        ],
        recommended_corrective_actions=[
            "Audit surface preparation, sealant application, and drainage/clamping work instructions on affected fleet serials.",
            "Evaluate targeted fleet campaign or shortened zonal inspection interval if recurrence trend persists.",
        ],
        cited_sdr_cases=cited_ids,
    )


class AgentToolbox:
    """Encapsulates FAISS search and DuckDB analytics dependencies for the LangGraph workflow."""

    def __init__(self, search_index: SDRSearchIndex, analytics: SDRAnalyticsStore):
        self.search_index = search_index
        self.analytics = analytics

    def search_similar(self, query: str, top_k: int = 5) -> list[SimilarCase]:
        return self.search_index.search(query=query, top_k=top_k)

    def run_trend_analysis(
        self,
        ata_chapter: str,
        part_name: Optional[str] = None,
        defect_mode: Optional[str] = None,
    ) -> TrendAnalysisResult:
        return self.analytics.analyze_recurrence(
            ata_chapter=ata_chapter,
            part_keyword=part_name,
            condition_keyword=defect_mode,
        )
