from src.ata_codes import normalize_jasc_to_ata, strip_ata_leakage
from src.data_pipeline import generate_synthetic_sdr_dataset


def test_jasc_normalization():
    assert normalize_jasc_to_ata("5720") == "57"
    assert normalize_jasc_to_ata(2810) == "28"
    assert normalize_jasc_to_ata("510") == "05"
    assert normalize_jasc_to_ata("") == "00"


def test_strip_ata_leakage():
    raw = "Corrosion on wing rib per ATA 57 and JASC 5720 inspection."
    cleaned = strip_ata_leakage(raw)
    assert "57" not in cleaned
    assert "5720" not in cleaned


def test_synthetic_dataset_schema_and_years():
    df = generate_synthetic_sdr_dataset(num_records=120, seed=7)
    assert len(df) == 120
    assert {"control_number", "difficulty_date", "year", "ata_chapter", "part_name", "clean_description", "search_text"}.issubset(df.columns)
    assert df["year"].min() >= 2019
    assert df["year"].max() <= 2024
