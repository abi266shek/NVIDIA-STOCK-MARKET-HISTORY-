"""Summarise the downloaded NVDA CSV (row count, date range, yearly return).

Run `python -m src.main` first so data/raw/nvda_history.csv exists.
Usage (from the repository root):  python scripts/summarize_data.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings  # noqa: E402


def summarize(df: pd.DataFrame) -> str:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    close = df["Close"]
    yearly = close.groupby(df["Date"].dt.year).agg(["first", "last"])
    yearly["return_pct"] = (yearly["last"] / yearly["first"] - 1) * 100
    lines = [
        f"Rows: {len(df)}",
        f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}",
        f"Close min / max: {close.min():.2f} / {close.max():.2f}",
        "",
        "Within-year change in close (first to last trading day in the data):",
    ]
    lines += [f"  {year}: {row.return_pct:+.1f}%" for year, row in yearly.iterrows()]
    return "\n".join(lines)


if __name__ == "__main__":
    if not settings.RAW_CSV.exists():
        sys.exit(f"{settings.RAW_CSV} not found. Run `python -m src.main` first.")
    text = summarize(pd.read_csv(settings.RAW_CSV))
    settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.OUTPUTS_DIR / "data_summary.txt").write_text(text, encoding="utf-8")
    print(text)
