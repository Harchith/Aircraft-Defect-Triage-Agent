"""DuckDB analytical store for SDR recurrence detection, trend analysis, and approved report audit logs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

from src.ata_codes import get_ata_name
from src.schemas import TrendAnalysisResult


class SDRAnalyticsStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_audit_table()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _init_audit_table(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS approved_reports (
                    report_id VARCHAR PRIMARY KEY,
                    thread_id VARCHAR,
                    approved_at TIMESTAMP,
                    engineer_name VARCHAR,
                    ata_chapter VARCHAR,
                    part_name VARCHAR,
                    defect_description VARCHAR,
                    report_json VARCHAR
                )
                """
            )

    def load_dataframe(self, df: pd.DataFrame) -> int:
        """Persist cleaned SDR DataFrame into DuckDB table `sdr_reports`."""
        with self._connect() as con:
            con.register("df_view", df)
            con.execute("CREATE OR REPLACE TABLE sdr_reports AS SELECT * FROM df_view")
            count = con.execute("SELECT COUNT(*) FROM sdr_reports").fetchone()[0]
        return int(count)

    def get_summary_stats(self) -> dict[str, Any]:
        """High-level fleet & dataset statistics for dashboard and API."""
        with self._connect() as con:
            tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
            if "sdr_reports" not in tables:
                return {"total_records": 0, "years": [], "top_ata_chapters": []}

            total = con.execute("SELECT COUNT(*) FROM sdr_reports").fetchone()[0]
            years = [
                int(r[0])
                for r in con.execute("SELECT DISTINCT year FROM sdr_reports ORDER BY year").fetchall()
            ]
            top_ata = con.execute(
                """
                SELECT ata_chapter, ata_name, COUNT(*) AS cnt
                FROM sdr_reports
                GROUP BY ata_chapter, ata_name
                ORDER BY cnt DESC
                LIMIT 10
                """
            ).fetchall()
            approved_cnt = con.execute("SELECT COUNT(*) FROM approved_reports").fetchone()[0]

        return {
            "total_records": int(total),
            "years": years,
            "approved_reports_count": int(approved_cnt),
            "top_ata_chapters": [
                {"ata_chapter": r[0], "ata_name": r[1], "count": int(r[2])} for r in top_ata
            ],
        }

    def analyze_recurrence(
        self,
        ata_chapter: str,
        part_keyword: Optional[str] = None,
        condition_keyword: Optional[str] = None,
    ) -> TrendAnalysisResult:
        """Run DuckDB SQL aggregations to detect recurrence and year-over-year spikes."""
        ata_clean = str(ata_chapter).zfill(2)
        ata_name = get_ata_name(ata_clean)

        where_clauses = ["ata_chapter = ?"]
        params: list[Any] = [ata_clean]

        if part_keyword and len(part_keyword.strip()) >= 3:
            # Use primary token for robust partial matching (e.g. "wing rib" -> "%rib%" or "%wing%")
            tokens = [t for t in part_keyword.strip().lower().split() if len(t) >= 3]
            if tokens:
                token_clauses = " OR ".join(["LOWER(part_name) LIKE ? OR LOWER(clean_description) LIKE ?" for _ in tokens[:2]])
                where_clauses.append(f"({token_clauses})")
                for tok in tokens[:2]:
                    like_val = f"%{tok}%"
                    params.extend([like_val, like_val])

        if condition_keyword and len(condition_keyword.strip()) >= 4:
            where_clauses.append("(LOWER(part_condition) LIKE ? OR LOWER(clean_description) LIKE ?)")
            cond_like = f"%{condition_keyword.strip().lower()[:6]}%"
            params.extend([cond_like, cond_like])

        where_sql = " AND ".join(where_clauses)

        with self._connect() as con:
            yearly_rows = con.execute(
                f"""
                SELECT year, COUNT(*) AS cnt
                FROM sdr_reports
                WHERE {where_sql}
                GROUP BY year
                ORDER BY year
                """,
                params,
            ).fetchall()

            # Fallback to chapter-wide trend if overly narrow part+condition query has < 2 hits
            used_fallback = False
            if sum(r[1] for r in yearly_rows) < 2 and len(where_clauses) > 1:
                used_fallback = True
                where_sql = "ata_chapter = ?"
                params = [ata_clean]
                yearly_rows = con.execute(
                    f"""
                    SELECT year, COUNT(*) AS cnt
                    FROM sdr_reports
                    WHERE {where_sql}
                    GROUP BY year
                    ORDER BY year
                    """,
                    params,
                ).fetchall()

            top_models = con.execute(
                f"""
                SELECT aircraft_model, COUNT(*) AS cnt
                FROM sdr_reports
                WHERE {where_sql}
                GROUP BY aircraft_model
                ORDER BY cnt DESC
                LIMIT 5
                """,
                params,
            ).fetchall()

            top_conditions = con.execute(
                f"""
                SELECT part_condition, COUNT(*) AS cnt
                FROM sdr_reports
                WHERE {where_sql}
                GROUP BY part_condition
                ORDER BY cnt DESC
                LIMIT 5
                """,
                params,
            ).fetchall()

        yearly_counts = {str(int(r[0])): int(r[1]) for r in yearly_rows}
        total_matches = sum(yearly_counts.values())
        sorted_years = sorted(yearly_counts.keys())

        yoy_change_pct: Optional[float] = None
        is_spiking = False
        if len(sorted_years) >= 2:
            latest_val = yearly_counts[sorted_years[-1]]
            prev_vals = [yearly_counts[y] for y in sorted_years[:-1]]
            prior_avg = sum(prev_vals) / len(prev_vals) if prev_vals else 0.0
            prev_year_val = yearly_counts[sorted_years[-2]]
            if prev_year_val > 0:
                yoy_change_pct = round(((latest_val - prev_year_val) / prev_year_val) * 100.0, 1)
            # Flag spike if latest year is >= 35% above prior-years average and has at least 4 incidents
            if prior_avg > 0 and latest_val >= max(4, prior_avg * 1.35):
                is_spiking = True

        is_recurring = total_matches >= 3

        scope_note = (
            f"ATA {ata_clean} ({ata_name}) chapter-wide"
            if used_fallback or not part_keyword
            else f"ATA {ata_clean} ({ata_name}) matching '{part_keyword}'"
        )
        spike_note = (
            f"Upward spike detected (latest year YoY: {yoy_change_pct:+.1f}%)."
            if is_spiking and yoy_change_pct is not None
            else ("Recurring pattern across multiple years." if is_recurring else "Isolated or low-frequency occurrence.")
        )
        summary = f"Found {total_matches} historical SDR cases in {scope_note}. {spike_note}"

        return TrendAnalysisResult(
            ata_chapter=ata_clean,
            ata_name=ata_name,
            part_query=part_keyword or "ALL",
            total_matching_records=total_matches,
            yearly_counts=yearly_counts,
            is_recurring=is_recurring,
            is_spiking=is_spiking,
            yoy_change_pct=yoy_change_pct,
            top_aircraft_models=[{"aircraft_model": r[0], "count": int(r[1])} for r in top_models],
            top_conditions=[{"condition": r[0], "count": int(r[1])} for r in top_conditions],
            summary=summary,
        )

    def save_approved_report(
        self,
        report_id: str,
        thread_id: str,
        engineer_name: str,
        ata_chapter: str,
        part_name: str,
        defect_description: str,
        report_json: str,
    ) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO approved_reports
                (report_id, thread_id, approved_at, engineer_name, ata_chapter, part_name, defect_description, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    report_id,
                    thread_id,
                    datetime.now(timezone.utc).isoformat(),
                    engineer_name,
                    ata_chapter,
                    part_name,
                    defect_description,
                    report_json,
                ],
            )
