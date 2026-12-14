from pathlib import Path
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]

def download_history(start="2010-01-01"):
    data = yf.download("NVDA", start=start, auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError("No data returned. Check your internet connection or data provider.")
    # yfinance may return MultiIndex columns depending on version.
    if getattr(data.columns, "nlevels", 1) > 1:
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    out = ROOT / "data" / "raw" / "nvda_history.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False)
    return data
