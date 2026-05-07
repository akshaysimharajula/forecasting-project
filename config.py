import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

DATA_FILE = DATA_DIR / "sales_data.xlsx"

FORECAST_HORIZON = 8          # weeks
FREQ = "W"                    # weekly frequency (after resampling)
TARGET_COL = "sales"
DATE_COL = "date"

# Train/val split — last 12 weeks as validation
VAL_WEEKS = 12

# LSTM settings
LSTM_LOOKBACK = 12
LSTM_EPOCHS = 50
LSTM_BATCH = 16

# XGBoost lag/rolling config
LAG_PERIODS = [1, 7, 30]      # in days (mapped to available weekly lags)
ROLLING_WINDOWS = [4, 8]      # weeks

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
