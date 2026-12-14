import pandas as pd

from config import settings

def build_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    if "Date" in df.columns:
        df = df.set_index("Date")
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    close_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
    if close_col not in df:
        raise ValueError(f"Expected Close or Adj Close column; got {list(df.columns)}")
    close = pd.to_numeric(df[close_col], errors="coerce")
    volume = pd.to_numeric(df["Volume"], errors="coerce") if "Volume" in df else None
    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["return_1d"] = close.pct_change()
    for lag in settings.LAGS:
        out[f"close_lag_{lag}"] = close.shift(lag)
    for window in settings.ROLLING_WINDOWS:
        out[f"rolling_mean_{window}"] = close.rolling(window).mean()
        out[f"rolling_volatility_{window}"] = out["return_1d"].rolling(window).std()
    if volume is not None:
        out["volume"] = volume
    out["target_next_close"] = close.shift(-1)
    return out.replace([float("inf"), float("-inf")], pd.NA).dropna()
