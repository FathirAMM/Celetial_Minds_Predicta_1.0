"""Shared data preparation for both challenges."""
from datetime import datetime

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 7, 14, 30)


def time_to_seconds(text):
    """'06:30 AM' -> 23400 seconds after midnight. Returns NaN for blanks or odd values."""
    if not isinstance(text, str) or not text.strip():
        return np.nan
    try:
        t = datetime.strptime(text.strip(), "%I:%M %p").time()
    except ValueError:
        return np.nan
    return t.hour * 3600 + t.minute * 60 + t.second


def add_daylight(df):
    """Turn sunrise/sunset text into seconds and add daylight_duration."""
    df = df.copy()
    df["sunrise"] = df["sunrise"].map(time_to_seconds)
    df["sunset"] = df["sunset"].map(time_to_seconds)
    df["daylight_duration"] = df["sunset"] - df["sunrise"]
    return df


def fill_gaps_per_city(df, value_cols=None):
    """Fill missing readings by straight-line interpolation, inside each city only.

    The original notebook interpolated the whole table at once, so a gap at the
    start of one city could be filled from the previous city's last day.
    """
    df = df.sort_values(["city_id", "date"]).copy()
    if value_cols is None:
        value_cols = [c for c in df.select_dtypes("number").columns if c != "city_id"]
    df[value_cols] = (df.groupby("city_id")[value_cols]
                        .transform(lambda s: s.interpolate(method="linear", limit_direction="both")))
    return df


def add_time_features(df, target="avg_temp_c"):
    """Season (sine/cosine of month and day), 7/30-day rolling means and lag features, per city."""
    df = df.sort_values(["city_id", "date"]).copy()
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["year"] = df["date"].dt.year
    df["month_sin"] = np.sin(df["month"] * 2 * np.pi / 12)
    df["month_cos"] = np.cos(df["month"] * 2 * np.pi / 12)
    df["day_sin"] = np.sin(df["day_of_year"] * 2 * np.pi / 365.25)
    df["day_cos"] = np.cos(df["day_of_year"] * 2 * np.pi / 365.25)
    grouped = df.groupby("city_id")[target]
    df["temp_rolling_mean_7"] = grouped.transform(lambda s: s.rolling(7).mean())
    df["temp_rolling_mean_30"] = grouped.transform(lambda s: s.rolling(30).mean())
    for lag in LAGS:
        df[f"temp_lag_{lag}"] = grouped.shift(lag)
    return df
