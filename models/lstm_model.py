import numpy as np
import pandas as pd
import joblib
import logging
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logger = logging.getLogger(__name__)

LOOKBACK = 12


def _build_sequences(data: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i])
    return np.array(X), np.array(y)


class LSTMForecaster:
    def __init__(self, lookback: int = LOOKBACK, epochs: int = 50, batch: int = 16):
        self.lookback = lookback
        self.epochs = epochs
        self.batch = batch
        self.model = None
        self.scaler = None
        self.last_sequence = None

    def _build_model(self):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        m = Sequential([
            LSTM(64, input_shape=(self.lookback, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse")
        return m

    def fit(self, train: pd.Series):
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()
        scaled = self.scaler.fit_transform(train.values.reshape(-1, 1)).flatten()
        X, y = _build_sequences(scaled, self.lookback)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        self.model = self._build_model()
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch, verbose=0)
        self.last_sequence = scaled[-self.lookback:]
        return self

    def predict(self, steps: int) -> np.ndarray:
        seq = self.last_sequence.copy().tolist()
        preds_scaled = []
        for _ in range(steps):
            x = np.array(seq[-self.lookback:]).reshape(1, self.lookback, 1)
            p = float(self.model.predict(x, verbose=0)[0][0])
            preds_scaled.append(p)
            seq.append(p)
        preds = self.scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
        return preds

    def validate(self, train: pd.Series, val: pd.Series) -> np.ndarray:
        self.fit(train)
        return self.predict(len(val))

    def save(self, path: str):
        self.model.save(path + "_keras.keras")
        joblib.dump({"scaler": self.scaler, "last_seq": self.last_sequence}, path + "_meta.pkl")

    def load(self, path: str):
        from tensorflow.keras.models import load_model
        self.model = load_model(path + "_keras.keras")
        meta = joblib.load(path + "_meta.pkl")
        self.scaler = meta["scaler"]
        self.last_sequence = meta["last_seq"]
        return self
