import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import MODELS_DIR, OUTPUTS_DIR, FORECAST_HORIZON
from api.forecaster import forecast_state

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sales Forecasting API",
    description="8-week sales forecasting for US states — Beverages category",
    version="1.0.0",
)


# ---------- request / response schemas ----------

class ForecastRequest(BaseModel):
    state: str
    horizon: Optional[int] = FORECAST_HORIZON


# ---------- helpers ----------

def get_trained_states():
    if not MODELS_DIR.exists():
        return []
    return [
        p.name.replace("_", " ")
        for p in MODELS_DIR.iterdir()
        if p.is_dir() and (p / "meta.json").exists()
    ]


# ---------- endpoints ----------

@app.get("/health")
def health():
    trained = get_trained_states()
    return {
        "status": "ok",
        "trained_states": len(trained),
        "forecast_horizon_weeks": FORECAST_HORIZON,
    }


@app.get("/states")
def list_states():
    states = get_trained_states()
    if not states:
        raise HTTPException(status_code=503, detail="No trained models found. Run train.py first.")
    return {"states": sorted(states)}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    try:
        result = forecast_state(req.state, req.horizon)
        return JSONResponse(content=result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(req: ForecastRequest):
    """Alias for /forecast."""
    return forecast(req)


@app.get("/metrics/{state}")
def metrics(state: str):
    meta_path = MODELS_DIR / state.replace(" ", "_") / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"No metrics found for '{state}'.")
    with open(meta_path) as f:
        data = json.load(f)
    return data


@app.get("/metrics")
def all_metrics():
    summary_path = OUTPUTS_DIR / "all_metrics.json"
    if not summary_path.exists():
        raise HTTPException(status_code=503, detail="Run train.py to generate metrics.")
    with open(summary_path) as f:
        return json.load(f)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
