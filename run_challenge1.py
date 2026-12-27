"""Challenge 1: forecast avg_temp_c for every row of submission_key.csv.

    python run_challenge1.py --data-dir path/to/data            # SARIMA + RF + XGBoost
    python run_challenge1.py --data-dir path/to/data --fast     # skip SARIMA
"""
import argparse
from pathlib import Path

import pandas as pd
try:
    from tqdm import tqdm  # progress bar, optional
except ImportError:
    def tqdm(items):
        return items

from predicta.features import add_time_features, fill_gaps_per_city
from predicta.forecast import forecast_city


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="folder with historical_weather.csv and submission_key.csv")
    parser.add_argument("--out", default="submission_challenge1.csv")
    parser.add_argument("--fast", action="store_true", help="skip SARIMA (much quicker)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    history = pd.read_csv(data_dir / "historical_weather.csv", parse_dates=["date"])
    key = pd.read_csv(data_dir / "submission_key.csv", parse_dates=["date"])
    history = add_time_features(fill_gaps_per_city(history))

    forecasts = []
    for city in tqdm(key["city_id"].unique()):
        dates = key.loc[key["city_id"] == city, "date"]
        city_fc = forecast_city(history[history["city_id"] == city], dates, use_sarima=not args.fast)
        city_fc["city_id"] = city
        forecasts.append(city_fc)

    result = key.merge(pd.concat(forecasts)[["city_id", "date", "predicted_avg_temp_c"]], on=["city_id", "date"])
    result = result[["submission_ID", "predicted_avg_temp_c"]].rename(columns={"predicted_avg_temp_c": "avg_temp_c"})
    result.to_csv(args.out, index=False)
    print(f"Saved {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
