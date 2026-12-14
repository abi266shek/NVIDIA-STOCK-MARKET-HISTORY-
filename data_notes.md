# Data notes

- Downloaded data is written to `data/raw/nvda_history.csv` and is not committed (see `.gitignore`).
- Yahoo Finance column layouts and adjusted-price behaviour can change between `yfinance` versions; `src/data.py` flattens multi-level columns.
- Check the data provider's terms before redistributing downloaded data.
- `data/processed/` is reserved for derived datasets if you extend the project.
- `scripts/summarize_data.py` writes a short text summary of the raw CSV to `outputs/data_summary.txt`.
