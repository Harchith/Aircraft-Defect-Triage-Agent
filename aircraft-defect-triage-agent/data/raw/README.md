# Raw FAA Service Difficulty Reports (SDR) Data

Place yearly FAA SDR CSV exports in this folder (`data/raw/*.csv`).

## How to Download Real FAA SDR Data
1. Open the official FAA Service Difficulty Reporting portal: `https://av-info.faa.gov/sdrx/`
2. Query by date range (e.g., yearly exports for 2019–2024) and export as CSV.
3. Save the CSV files into `data/raw/` (for example: `sdr_2021.csv`, `sdr_2022.csv`, `sdr_2023.csv`, `sdr_2024.csv`).
4. Run:
   ```powershell
   python -m scripts.bootstrap
   ```

`src/data_pipeline.py` automatically normalizes FAA SDR headers, extracts 2-digit ATA chapters from JASC codes, strips ATA/JASC code leakage from defect narratives, loads DuckDB, and builds the FAISS index.

> Note: Raw `.csv` files are git-ignored by `.gitignore` so large datasets are not committed to GitHub. When `data/raw/` has no CSV files, `scripts/bootstrap.py` automatically generates a 750-row synthetic FAA-style dataset (2019–2024) so the app and tests work out of the box.
