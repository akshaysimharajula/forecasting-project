import numpy as np
import pandas as pd
from prophet import Prophet
import joblib
import logging

logger = logging.getLogger(__name__)


class ProphetForecaster:
    def __init__(self):
        self.model = None

    def _to_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        return series.reset_index().rename(columns={"date": "ds", "sales": "y"})

    def fit(self, train: pd.Series):
        df = self._to_prophet_df(train)
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            interval_width=0.95,
        )
        self.model.fit(df)
        return self

    def predict(self, steps: int, last_date: pd.Timestamp = None) -> np.ndarray:
        future = self.model.make_future_dataframe(periods=steps, freq="W")
        fc = self.model.predict(future)
        return fc["yhat"].values[-steps:]

    def validate(self, train: pd.Series, val: pd.Series) -> np.ndarray:
        self.fit(train)
        return self.predict(len(val))

    def save(self, path: str):
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)
        return self
