import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from predicta.classify import fill_missing_conditions, split_known_unknown  # noqa: E402
from predicta.features import add_daylight, add_time_features, fill_gaps_per_city, time_to_seconds  # noqa: E402
from predicta.forecast import forecast_city, forecast_recursive, forecast_sarima  # noqa: E402


def weather_history(days=200, cities=(1, 2)):
    """Two cities with a yearly temperature wave; city 2 is 10 degrees warmer."""
    rows = []
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    for city in cities:
        base = 10 if city == 1 else 20
        for i, d in enumerate(dates):
            rows.append({"city_id": city, "date": d,
                         "avg_temp_c": base + 8 * math.sin(2 * math.pi * i / 365)})
    return pd.DataFrame(rows)


def daily_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(0, 35, n)
    rain = rng.uniform(0, 20, n)
    cond = np.where(rain > 12, "Rain", np.where(temp > 22, "Sunny", "Cloudy")).astype(object)
    cond[rng.choice(n, 30, replace=False)] = None  # missing labels to predict
    sunrise = [f"0{5 + i % 2}:{10 + i % 40:02d} AM" for i in range(n)]
    sunset = [f"0{6 + i % 2}:{5 + i % 50:02d} PM" for i in range(n)]
    return pd.DataFrame({"day_id": range(n), "city_id": 1, "temperature_celsius": temp,
                         "precip_mm": rain, "sunrise": sunrise, "sunset": sunset, "condition_text": cond})


class FeatureTests(unittest.TestCase):
    def test_time_to_seconds(self):
        self.assertEqual(time_to_seconds("06:30 AM"), 23400)
        self.assertEqual(time_to_seconds("12:00 PM"), 43200)
        self.assertTrue(math.isnan(time_to_seconds("No sunrise")))
        self.assertTrue(math.isnan(time_to_seconds(None)))

    def test_daylight(self):
        df = add_daylight(pd.DataFrame({"sunrise": ["06:00 AM"], "sunset": ["06:00 PM"]}))
        self.assertEqual(df["daylight_duration"].iloc[0], 12 * 3600)

    def test_gaps_are_filled_inside_each_city(self):
        df = pd.DataFrame({"city_id": [1, 1, 2, 2], "date": pd.to_datetime(["2020-01-01", "2020-01-02"] * 2),
                           "avg_temp_c": [10.0, 10.0, np.nan, 30.0]})
        filled = fill_gaps_per_city(df)
        # the old whole-table interpolation would have given 20.0 (half way from city 1's 10 to 30)
        self.assertEqual(filled.loc[(filled.city_id == 2), "avg_temp_c"].tolist(), [30.0, 30.0])

    def test_lags_do_not_cross_cities(self):
        df = add_time_features(weather_history(days=40))
        first_city2 = df[df.city_id == 2].iloc[0]
        self.assertTrue(math.isnan(first_city2["temp_lag_1"]))
        self.assertAlmostEqual(df[df.city_id == 1].iloc[5]["temp_lag_1"],
                               df[df.city_id == 1].iloc[4]["avg_temp_c"])


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.hist = add_time_features(weather_history())
        self.city = self.hist[self.hist.city_id == 2]
        self.dates = pd.date_range("2020-07-19", periods=7, freq="D")

    def test_recursive_forecast_is_close(self):
        out = forecast_recursive(self.city, self.dates, RandomForestRegressor(n_estimators=30, random_state=0), "rf_pred")
        self.assertEqual(len(out), 7)
        self.assertTrue(((out["rf_pred"] > 15) & (out["rf_pred"] < 30)).all())

    def test_sarima_forecast(self):
        out = forecast_sarima(self.city, self.dates)
        self.assertEqual(out["sarima_pred"].notna().sum(), 7)

    def test_ensemble_averages_models(self):
        models = {"rf_pred": lambda: RandomForestRegressor(n_estimators=20, random_state=0)}
        out = forecast_city(self.city, self.dates, use_sarima=True, models=models)
        expected = out[["rf_pred", "sarima_pred"]].mean(axis=1)
        self.assertTrue(np.allclose(out["predicted_avg_temp_c"], expected))


class ClassifyTests(unittest.TestCase):
    def test_split_finds_missing_rows(self):
        known, unknown, cols = split_known_unknown(daily_data())
        self.assertEqual(len(unknown), 30)
        self.assertIn("daylight_duration", cols)
        self.assertNotIn("day_id", cols)

    def test_fill_missing_conditions(self):
        submission, holdout = fill_missing_conditions(daily_data(), n_iter=3, cv=2)
        self.assertEqual(submission["condition_text"].isna().sum(), 0)
        self.assertGreater(holdout, 0.8)


class ScriptTests(unittest.TestCase):
    def test_both_scripts_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            weather_history(days=120).to_csv(tmp / "historical_weather.csv", index=False)
            dates = pd.date_range("2020-04-30", periods=3, freq="D")
            key = pd.DataFrame([(c, d) for c in (1, 2) for d in dates], columns=["city_id", "date"])
            key.insert(0, "submission_ID", range(1, len(key) + 1))
            key.to_csv(tmp / "submission_key.csv", index=False)
            daily_data().to_csv(tmp / "daily_data.csv", index=False)

            r1 = subprocess.run([sys.executable, str(ROOT / "run_challenge1.py"), "--data-dir", str(tmp),
                                 "--out", str(tmp / "s1.csv"), "--fast"], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(len(pd.read_csv(tmp / "s1.csv")), 6)

            r2 = subprocess.run([sys.executable, str(ROOT / "run_challenge2.py"), "--data-dir", str(tmp),
                                 "--out", str(tmp / "s2.csv"), "--n-iter", "2"], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("Hold-out accuracy", r2.stdout)


if __name__ == "__main__":
    unittest.main()
