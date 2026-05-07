import pandas as pd
import numpy as np
import holidays
import logging

logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Total": "sales", "Date": "date", "State": "state", "Category": "category"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date", "sales"])
    logger.info(f"Loaded {len(df)} rows | States: {df['state'].nunique()} | Date range: {df['date'].min()} – {df['date'].max()}")
    return df


def prepare_state_series(df: pd.DataFrame, state: str) -> pd.Series:
    """Return weekly-resampled sales series for a single state."""
    sdf = df[df["state"] == state][["date", "sales"]].copy()
    sdf = sdf.set_index("date").sort_index()
    sdf = sdf.resample("W").sum()
    # Fill any gaps created by resampling
    sdf["sales"] = sdf["sales"].replace(0, np.nan).interpolate(method="time")
    sdf["sales"] = sdf["sales"].ffill().bfill()
    return sdf["sales"]


def engineer_features(series: pd.Series) -> pd.DataFrame:
    """Build lag, rolling, and calendar features for tree-based models."""
    df = series.to_frame(name="sales")
    df["lag_1"] = df["sales"].shift(1)
    df["lag_4"] = df["sales"].shift(4)   # ~1 month
    df["lag_13"] = df["sales"].shift(13) # ~quarter

    for w in [4, 8]:
        df[f"roll_mean_{w}"] = df["sales"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df["sales"].shift(1).rolling(w).std()

    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["week"] = df.index.isocalendar().week.astype(int)
    df["quarter"] = df.index.quarter

    us_holidays = holidays.US()
    df["is_holiday_week"] = df.index.to_series().apply(
        lambda d: int(any((d - pd.Timedelta(days=i)).date() in us_holidays for i in range(7)))
    )

    df = df.dropna()
    return df


def train_val_split(df: pd.DataFrame, val_weeks: int = 12):
    split_idx = len(df) - val_weeks
    return df.iloc[:split_idx], df.iloc[split_idx:]
