"""Central settings for the NVIDIA stock-history project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
RAW_CSV = RAW_DIR / "nvda_history.csv"

TICKER = "NVDA"
START_DATE = "2010-01-01"

# Feature engineering
LAGS = (1, 2, 3, 5, 10)
ROLLING_WINDOWS = (5, 10, 20)

# Model
TEST_FRACTION = 0.2            # last 20% of rows (chronological) held out
N_ESTIMATORS = 250
MIN_SAMPLES_LEAF = 2
SEED = 42
