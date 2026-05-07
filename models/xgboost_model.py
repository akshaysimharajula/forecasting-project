import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import logging
from utils.preprocessing import engineer_features

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "lag_1", "lag_4", "lag_13",
    "roll_mean_4", "roll_std_4",
    "roll_mean_8", "roll_std_8",
    "dayofweek", "month", "week", "quarter", "is_holiday_week",
]


class XGBoostForecaster:
    def __init__(self):
        self.model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        self.last_known = None

    def fit(self, train: pd.Series):
        df = engineer_features(train)
        X, y = df[FEATURE_COLS], df["sales"]
        self.model.fit(X, y)
        self.last_known = train.copy()
        return self

    def predict(self, steps: int) -> np.ndarray:
        """Recursive multi-step forecast."""
        series = self.last_known.copy()
        preds = []

        for _ in range(steps):
            full_feat = engineer_features(series)
            if len(full_feat) == 0:
                preds.append(series.iloc[-1])
                continue
            row = full_feat.iloc[[-1]][FEATURE_COLS]
            # Update date to next week
            next_date = series.index[-1] + pd.Timedelta(weeks=1)
            row.index = [next_date]
            row["dayofweek"] = next_date.dayofweek
            row["month"] = next_date.month
            row["week"] = next_date.isocalendar()[1]
            row["quarter"] = next_date.quarter
            pred = float(self.model.predict(row)[0])
            preds.append(pred)
            series.loc[next_date] = pred

        return np.array(preds)

    def validate(self, train: pd.Series, val: pd.Series) -> np.ndarray:
        self.fit(train)
        return self.predict(len(val))

    def save(self, path: str):
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)
        return self
