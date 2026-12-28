from pathlib import Path
from src.analytics import SDRAnalyticsStore
from src.data_pipeline import generate_synthetic_sdr_dataset


def test_duckdb_recurrence_and_spike(tmp_path: Path):
    db_path = tmp_path / "test_sdr.duckdb"
    store = SDRAnalyticsStore(db_path)
    df = generate_synthetic_sdr_dataset(num_records=400, seed=42)
    loaded = store.load_dataframe(df)
    assert loaded == len(df)

    trend = store.analyze_recurrence(ata_chapter="57", part_keyword="wing rib", condition_keyword="corrosion")
    assert trend.total_matching_records > 0
    assert trend.is_recurring is True
    assert len(trend.yearly_counts) >= 2
