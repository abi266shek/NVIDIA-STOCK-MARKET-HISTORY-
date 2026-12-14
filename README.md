# NVIDIA Stock Market History

A reconstructed Python project based on the supplied project presentation. It explores NVIDIA (NVDA) historical prices, derives technical features, trains a baseline machine-learning model, and visualizes historical trends and model outputs.

## Project scope from the presentation
- Historical daily NVDA data from January 2010 onward
- Open, High, Low, Close, Adjusted Close, and Volume
- Data collection, feature engineering, and model training
- Python, Pandas, NumPy, scikit-learn, Matplotlib/Seaborn

## Important
This repository is a new implementation reconstructed from the presentation, not recovered original source code. The model is an educational baseline, not a reliable investment forecast. Stock prices are uncertain; do not use its output as financial advice.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
Download historical data and create a baseline model:
```bash
python -m src.main
```
The script retrieves daily data using `yfinance`, saves it under `data/raw/`, creates lag/rolling features, evaluates a time-ordered test split, and saves charts and predictions under `outputs/`.

## Repository structure
```text
nvidia-stock-market-history/
├── data/                 # Downloaded data (not committed)
├── outputs/              # Generated charts and predictions
├── src/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Data source
The code requests public historical price data for ticker `NVDA` through Yahoo Finance via `yfinance`. Data availability and adjusted-price behavior may change over time. Check the provider's terms before redistributing downloaded data.

## Method
The baseline predicts the next trading day's closing price using lagged prices, returns, rolling means, and volume. A chronological split is used to reduce look-ahead leakage. This is a learning demonstration, not a production forecasting system.
