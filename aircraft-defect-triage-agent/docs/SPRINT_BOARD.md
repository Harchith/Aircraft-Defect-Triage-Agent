# Agile 3-Week Sprint Board (GitHub Projects Template)

Track these issues on a GitHub Project Kanban board (`Backlog` → `In Progress` → `Review` → `Done`) to demonstrate Agile delivery.

## Sprint 1 (Week 1): Data Cleaning, Baseline & Semantic Search
- [ ] **S1-01**: Download yearly FAA Service Difficulty Report (SDR) CSVs into `data/raw/` and run `src/data_pipeline.py` normalization.
- [ ] **S1-02**: Build leakage-free chronological split (`train <= 2022`, `test >= 2023`) and strip ATA/JASC codes from input text.
- [ ] **S1-03**: Implement and benchmark TF-IDF + Logistic Regression ATA classifier baseline (`src/baseline.py`).
- [ ] **S1-04**: Build Sentence-Transformers + FAISS dense index (`src/search_index.py`) and measure Recall@5 on held-out years.
- [ ] **S1-05**: Load cleaned SDR dataset into DuckDB (`src/analytics.py`) and verify yearly recurrence & YoY spike SQL queries.

## Sprint 2 (Week 2): Truly Agentic LangGraph Workflow & HITL Approval
- [ ] **S2-01**: Implement structured ATA/part identification node (`identify_defect`) with Pydantic schema validation.
- [ ] **S2-02**: Build autonomous `planner_agent` node that chooses between `search_similar`, `request_clarification`, `run_trend_analysis`, and `draft_report`.
- [ ] **S2-03**: Wire LangGraph `interrupt()` + `MemorySaver` checkpointer for both clarification loops and Engineer Approve/Reject gates.
- [ ] **S2-04**: Enforce strict SDR Control Number citation grounding in `draft_five_why` and archive approved reports to DuckDB.
- [ ] **S2-05**: Build FastAPI endpoints (`/triage/start`, `/triage/{id}/resume`, `/analytics/*`) and Streamlit UI (`src/ui/app.py`).

## Sprint 3 (Week 3): Cloud Deployment, Evaluation & Documentation
- [ ] **S3-01**: Run `eval/evaluate.py` on real FAA SDR temporal split and record Baseline vs. Agent accuracy, Recall@5, and P50/P95 latency.
- [ ] **S3-02**: Containerize with `Dockerfile` + `docker-compose.yml` and verify cold-start behavior locally.
- [ ] **S3-03**: Set up GitHub Actions CI (`ruff`, `pytest`, Docker build) in `.github/workflows/ci-cd.yml`.
- [ ] **S3-04**: Set a GCP Billing Budget Alert, then deploy to Google Cloud Run via `deploy/deploy_cloud_run.ps1`.
- [ ] **S3-05**: Add screenshots, final benchmark table, and architecture diagram to `README.md`.
