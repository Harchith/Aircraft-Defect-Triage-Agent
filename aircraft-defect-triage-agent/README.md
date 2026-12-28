# Aircraft Defect Triage Agent

An agentic AI engineering prototype that investigates free-text aircraft manufacturing/maintenance defects (e.g., *"corrosion found on wing rib near fuel tank"*), classifies the affected part and ATA system chapter, retrieves similar historical **FAA Service Difficulty Reports (SDR)**, detects recurrence trends in **DuckDB**, drafts a grounded **5-Why Root Cause Report**, and pauses for **Human-in-the-Loop (HITL)** engineer approval.

> **Safety & Scope Disclaimer:** This project is strictly a portfolio demonstration built on public FAA SDR data. It must **never** be used for airworthiness determinations, maintenance release, or real safety-critical decisions.

---

## Architecture

```text
Engineer (Streamlit UI)
        │  REST (FastAPI)
        ▼
LangGraph Triage Agent (MemorySaver Checkpointer + interrupt())
   ├── 1. identify_defect        ──► Part, defect mode, 2-digit ATA chapter (Pydantic)
   ├── 2. planner_agent          ──► Dynamically chooses next step:
   │       ├── search_similar        ──► Sentence-Transformers + FAISS cosine retrieval
   │       ├── request_clarification ──► HITL interrupt() if similarity < threshold
   │       ├── run_trend_analysis    ──► DuckDB SQL recurrence & YoY spike detection
   │       └── draft_report          ──► Grounded 5-Why report citing SDR Control Numbers
   ├── 3. human_approval         ──► HITL interrupt(): Approve or Reject + Revision Feedback
   └── 4. finalize_report        ──► Archives approved report into DuckDB audit log
```

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Agent Orchestration** | LangGraph (`StateGraph`, conditional routing, `interrupt()`, `Command(resume=...)`) |
| **Semantic Search** | `sentence-transformers/all-MiniLM-L6-v2` + `FAISS` (`IndexFlatIP`) |
| **Trend Analytics** | `DuckDB` (yearly counts, YoY spike detection, top affected fleet models, audit table) |
| **Backend & UI** | `FastAPI` + `Streamlit` |
| **LLM Provider** | Free-tier Groq API (`langchain-groq`, default `openai/gpt-oss-20b`), OpenAI-compatible, or `mock` mode |
| **Cloud & CI/CD** | `Docker`, `docker-compose`, `Google Cloud Run`, `GitHub Actions` |

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
Copy-Item .env.example .env
# Edit .env and add your GROQ_API_KEY (or set LLM_PROVIDER=mock for offline demo)

# 4. Build dataset, DuckDB database, FAISS index, and TF-IDF baseline
python -m scripts.bootstrap

# 5. Start FastAPI (Terminal 1)
uvicorn src.api.main:app --reload --port 8000

# 6. Start Streamlit UI (Terminal 2)
streamlit run src/ui/app.py
```

---

## Plugging In Real FAA SDR CSV Data

1. Download yearly Service Difficulty Report CSV files from the FAA SDR portal (`https://av-info.faa.gov/sdrx/`).
2. Drop the `.csv` files into `data/raw/`.
3. Re-run `python -m scripts.bootstrap`.

`src/data_pipeline.py` automatically maps FAA column headers (`Control Number`, `Difficulty Date`, `JASC Code`, `Aircraft Model`, `Part Name`, `Part Condition`, `Discrepancy`), extracts 2-digit ATA chapters, strips embedded ATA/JASC code tokens to prevent data leakage, and rebuilds DuckDB + FAISS.

*(When `data/raw/` has no CSVs, bootstrap generates 750 realistic FAA-style SDR records spanning 2019–2024 so every component works immediately.)*

---

## Temporal Evaluation Benchmark

Run the leakage-free chronological benchmark (train/index on `<= 2022`, test on `>= 2023`, with ATA/JASC codes stripped from inputs):

```powershell
python -m eval.evaluate --split-year 2022 --max-agent-samples 15
```

Metrics exported to `eval/results/latest_metrics.json`:
- **ATA System-Code Accuracy & Macro-F1**: TF-IDF + LogisticRegression baseline vs. Dense FAISS k-NN vs. Agent Identifier
- **Retrieval Recall@5**: Frequency of a matching historical SDR case appearing in the top 5 results
- **Time per Report**: Mean, P50, and P95 latency in seconds

---

## Running Tests & Linting

```powershell
$env:LLM_PROVIDER="mock"
ruff check src eval tests scripts
pytest
```

---

## Deploying to Google Cloud Run

> **Cost Guardrail:** Cloud Run offers a generous free tier, but Google requires a billing card at signup. Create a **$1–$5 Billing Budget Alert** in Google Cloud Console before deploying.

```powershell
.\deploy\deploy_cloud_run.ps1 -ProjectId "your-gcp-project-id" -GroqApiKey "gsk_..."
```

See `docs/SPRINT_BOARD.md` for the 3-week Agile sprint plan.
