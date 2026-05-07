import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import joblib
import logging

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class ARIMAForecaster:
    def __init__(self):
        self.model = None
        self.fitted = None
        self.order = (1, 1, 1)
        self.seasonal_order = (1, 0, 1, 52)

    def fit(self, train: pd.Series):
        try:
            mod = SARIMAX(
                train,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.fitted = mod.fit(disp=False)
        except Exception:
            # Fall back to simple ARIMA if SARIMA fails
            mod = SARIMAX(train, order=(1, 1, 1), enforce_stationarity=False)
            self.fitted = mod.fit(disp=False)
        return self

    def predict(self, steps: int) -> np.ndarray:
        fc = self.fitted.get_forecast(steps=steps)
        return fc.predicted_mean.values

    def validate(self, train: pd.Series, val: pd.Series) -> np.ndarray:
        self.fit(train)
        return self.predict(len(val))

    def save(self, path: str):
        joblib.dump(self.fitted, path)

    def load(self, path: str):
        self.fitted = joblib.load(path)
        return self
