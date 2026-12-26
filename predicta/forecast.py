"""Challenge 1: forecast daily average temperature per city.

Three models per city (SARIMA, random forest, XGBoost) and their average,
as in the original notebook, with the random forest and XGBoost code shared.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from .features import LAGS, add_time_features

FEATURES = ["month_sin", "month_cos", "day_sin", "day_cos",
            "temp_lag_1", "temp_lag_2", "temp_lag_3", "temp_lag_7",
            "temp_rolling_mean_7", "temp_rolling_mean_30"]


def forecast_sarima(city_data, forecast_dates, seasonal_period=7):
    """SARIMA forecast for one city. The notebook used a 12-day season on daily data;
    7 (a weekly cycle) is the default here and can be changed."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = city_data.set_index("date")["avg_temp_c"].asfreq("D").interpolate(limit_direction="both")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(series, order=(1, 1, 1),
                      seasonal_order=(1, 1, 1, seasonal_period)).fit(disp=False)
        steps = (pd.Timestamp(max(forecast_dates)) - series.index.max()).days
        pred = fit.forecast(steps=max(steps, 1))
    return pd.DataFrame({"date": pd.to_datetime(list(forecast_dates)),
                         "sarima_pred": pred.reindex(pd.to_datetime(list(forecast_dates))).to_numpy()})


def forecast_recursive(city_data, forecast_dates, model, name):
    """Train a tabular model on lag features, then predict one day at a time,
    feeding each prediction back in as the newest lag."""
    X = city_data[FEATURES]
    imputer = SimpleImputer(strategy="mean")
    model.fit(imputer.fit_transform(X), city_data["avg_temp_c"])

    future = add_time_features(pd.DataFrame({
        "date": pd.to_datetime(list(forecast_dates)),
        "city_id": city_data["city_id"].iloc[0],
        "avg_temp_c": np.nan,
    }))
    history = city_data.sort_values("date")["avg_temp_c"].tail(30).tolist()
    preds = []
    for _, row in future.iterrows():
        feats = row.to_dict()
        for lag in LAGS:
            feats[f"temp_lag_{lag}"] = history[-lag]
        feats["temp_rolling_mean_7"] = float(np.mean(history[-7:]))
        feats["temp_rolling_mean_30"] = float(np.mean(history[-30:]))
        x = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)  # keeps names, no sklearn warning
        value = float(model.predict(imputer.transform(x))[0])
        preds.append(value)
        history.append(value)
    return pd.DataFrame({"date": future["date"].to_numpy(), name: preds})


def default_models():
    models = {"rf_pred": lambda: RandomForestRegressor(n_estimators=100, random_state=42)}
    try:
        import xgboost as xgb
        models["xgb_pred"] = lambda: xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    except ImportError:
        warnings.warn("xgboost is not installed, so the ensemble uses SARIMA and random forest only")
    return models


def forecast_city(city_data, forecast_dates, use_sarima=True, models=None):
    """Average of all model forecasts for one city."""
    models = models or default_models()
    parts = [forecast_recursive(city_data, forecast_dates, make(), name) for name, make in models.items()]
    if use_sarima:
        parts.append(forecast_sarima(city_data, forecast_dates))
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on="date")
    pred_cols = [c for c in out.columns if c.endswith("_pred")]
    out["predicted_avg_temp_c"] = out[pred_cols].mean(axis=1)
    return out
