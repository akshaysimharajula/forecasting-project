import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from config import DATA_FILE, MODELS_DIR, OUTPUTS_DIR, FORECAST_HORIZON, VAL_WEEKS
from utils.preprocessing import load_data, prepare_state_series, train_val_split
from utils.metrics import evaluate
from models.arima_model import ARIMAForecaster
from models.prophet_model import ProphetForecaster
from models.xgboost_model import XGBoostForecaster
from models.lstm_model import LSTMForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def train_state(state: str, series: pd.Series) -> dict:
    train = series.iloc[:-VAL_WEEKS]
    val = series.iloc[-VAL_WEEKS:]

    results = {}
    forecasters = {
        "ARIMA": ARIMAForecaster(),
        "Prophet": ProphetForecaster(),
        "XGBoost": XGBoostForecaster(),
        "LSTM": LSTMForecaster(),
    }

    for name, model in forecasters.items():
        try:
            logger.info(f"  [{state}] Training {name}...")
            preds = model.validate(train, val)
            preds = np.clip(preds, 0, None)
            metrics = evaluate(val.values, preds)
            results[name] = {"metrics": metrics, "model": model, "val_preds": preds}
            logger.info(f"  [{state}] {name} → MAE={metrics['MAE']:.2f} RMSE={metrics['RMSE']:.2f} MAPE={metrics['MAPE']:.2f}%")
        except Exception as e:
            logger.warning(f"  [{state}] {name} failed: {e}")

    return results


def pick_best(results: dict) -> str:
    return min(results, key=lambda m: results[m]["metrics"]["RMSE"])


def save_state_models(state: str, results: dict, best_name: str):
    state_dir = MODELS_DIR / state.replace(" ", "_")
    state_dir.mkdir(exist_ok=True)

    for name, res in results.items():
        model_path = str(state_dir / name.lower())
        try:
            res["model"].save(model_path)
        except Exception as e:
            logger.warning(f"  Could not save {name} for {state}: {e}")

    # Save best model marker
    meta = {
        "best_model": best_name,
        "metrics": {n: r["metrics"] for n, r in results.items()},
    }
    with open(state_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def plot_state(state: str, series: pd.Series, results: dict, val: pd.Series):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series.index, series.values, label="Actual", color="black", linewidth=1.5)
    colors = {"ARIMA": "blue", "Prophet": "green", "XGBoost": "orange", "LSTM": "red"}
    for name, res in results.items():
        preds = res["val_preds"]
        ax.plot(val.index, preds, label=name, linestyle="--", color=colors.get(name, "gray"))
    ax.set_title(f"{state} — Validation Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = OUTPUTS_DIR / f"{state.replace(' ', '_')}_validation.png"
    plt.savefig(fname, dpi=100)
    plt.close()


def main():
    logger.info("Loading data...")
    df = load_data(str(DATA_FILE))
    states = sorted(df["state"].unique())

    all_metrics = {}

    for state in states:
        logger.info(f"\n=== {state} ===")
        series = prepare_state_series(df, state)

        if len(series) < VAL_WEEKS + 20:
            logger.warning(f"  Skipping {state}: not enough data")
            continue

        val = series.iloc[-VAL_WEEKS:]
        results = train_state(state, series)

        if not results:
            continue

        best_name = pick_best(results)
        logger.info(f"  Best model for {state}: {best_name}")

        save_state_models(state, results, best_name)
        plot_state(state, series, results, val)

        all_metrics[state] = {
            "best_model": best_name,
            "metrics": {n: r["metrics"] for n, r in results.items()},
        }

    # Save global summary
    with open(OUTPUTS_DIR / "all_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    logger.info("\nTraining complete. Results saved to outputs/")


if __name__ == "__main__":
    main()
