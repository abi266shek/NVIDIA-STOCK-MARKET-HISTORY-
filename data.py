import yfinance as yf

from config import settings


def download_history(start=settings.START_DATE, ticker=settings.TICKER):
    data = yf.download(ticker, start=start, auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError("No data returned. Check your internet connection or data provider.")
    # yfinance may return MultiIndex columns depending on version.
    if getattr(data.columns, "nlevels", 1) > 1:
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    out = settings.RAW_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False)
    return data
