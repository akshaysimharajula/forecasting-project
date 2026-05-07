import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MODELS_DIR, DATA_FILE, FORECAST_HORIZON, VAL_WEEKS
from utils.preprocessing import load_data, prepare_state_series
from models.arima_model import ARIMAForecaster
from models.prophet_model import ProphetForecaster
from models.xgboost_model import XGBoostForecaster
from models.lstm_model import LSTMForecaster


MODEL_MAP = {
    "arima": ARIMAForecaster,
    "prophet": ProphetForecaster,
    "xgboost": XGBoostForecaster,
    "lstm": LSTMForecaster,
}


def _load_series(state: str) -> pd.Series:
    df = load_data(str(DATA_FILE))
    return prepare_state_series(df, state)


def _get_meta(state: str) -> dict:
    meta_path = MODELS_DIR / state.replace(" ", "_") / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No trained model found for '{state}'. Run train.py first.")
    with open(meta_path) as f:
        return json.load(f)


def forecast_state(state: str, horizon: int = FORECAST_HORIZON) -> dict:
    meta = _get_meta(state)
    best_name = meta["best_model"]
    model_key = best_name.lower()
    state_dir = MODELS_DIR / state.replace(" ", "_")

    model_cls = MODEL_MAP[model_key]
    model = model_cls()
    model_path = str(state_dir / model_key)
    model.load(model_path)

    # Rebuild last_known / sequence for xgboost + lstm by re-fitting on full data
    # (models are loaded; for XGBoost we need last_known for recursive forecast)
    if model_key in ("xgboost",):
        series = _load_series(state)
        model.last_known = series

    series = _load_series(state)
    last_date = series.index[-1]
    preds = model.predict(steps=horizon)
    preds = np.clip(preds, 0, None)

    forecast_dates = [last_date + pd.Timedelta(weeks=i + 1) for i in range(horizon)]

    return {
        "state": state,
        "best_model": best_name,
        "metrics": meta["metrics"].get(best_name, {}),
        "forecast": [
            {"week": i + 1, "date": str(d.date()), "predicted_sales": round(float(v), 2)}
            for i, (d, v) in enumerate(zip(forecast_dates, preds))
        ],
    }
