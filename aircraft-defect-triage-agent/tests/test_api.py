from pathlib import Path
from fastapi.testclient import TestClient

from src.agent.graph import build_triage_graph
from src.agent.tools import AgentToolbox
from src.analytics import SDRAnalyticsStore
from src.api.main import app, container
from src.config import Settings
from src.data_pipeline import generate_synthetic_sdr_dataset
from tests.test_agent_graph import StubSearchIndex


def test_fastapi_triage_lifecycle(tmp_path: Path):
    settings = Settings(llm_provider="mock", duckdb_path=tmp_path / "api_sdr.duckdb")
    analytics = SDRAnalyticsStore(settings.duckdb_path)
    analytics.load_dataframe(generate_synthetic_sdr_dataset(num_records=150, seed=42))
    stub_index = StubSearchIndex(low_similarity=False)

    container.settings = settings
    container.analytics = analytics
    container.search_index = stub_index
    container.graph = build_triage_graph(settings=settings, toolbox=AgentToolbox(stub_index, analytics))

    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["indexed_records"] == 150

    start = client.post("/triage/start", json={"defect_description": "Corrosion found on wing rib near fuel tank"})
    assert start.status_code == 200
    body = start.json()
    assert body["status"] == "awaiting_approval"
    thread_id = body["thread_id"]

    approve = client.post(
        f"/triage/{thread_id}/resume",
        json={"action_type": "approval", "decision": "approve", "engineer_name": "QA Engineer"},
    )
    assert approve.status_code == 200
    assert approve.json()["status"] == "completed"
    assert approve.json()["approval_status"] == "approved"
