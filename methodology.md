# Methodology

- **Data** – daily NVDA prices (Open, High, Low, Close, Adj Close, Volume) from Yahoo Finance via `yfinance`, starting 2010-01-01.
- **Features** – 1-day return, lagged prices (1, 2, 3, 5, 10 days), rolling means and rolling volatility (5, 10, 20 days), and volume. Adjusted close is used when available.
- **Target** – next trading day's close.
- **Model** – `RandomForestRegressor` inside a pipeline with a median imputer.
- **Evaluation** – chronological split: the first 80% of rows train the model, the last 20% test it. Metrics: MAE, RMSE, R².

Everything adjustable (ticker, start date, lags, windows, split, model size) is in `config/settings.py`.

## Limitations
Stock prices are very hard to predict. Because tomorrow's price is close to today's, even a weak model can look accurate on price error alone. This is an educational baseline and not investment advice.
