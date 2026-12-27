# Celestial Minds: Predicta 1.0

Our team's solutions for the two **Predicta 1.0** data science challenges, on daily weather data for 100 cities.

| Challenge | Goal | Approach |
| --- | --- | --- |
| 1. Weather forecasting | Predict the daily average temperature (`avg_temp_c`) for future dates in each city | Average of three models per city: SARIMA, random forest and XGBoost, using season and lag features |
| 2. Weather classification | Fill in the missing weather condition (`condition_text`) for each day | Gradient boosting classifier with tuned settings, using the day's weather readings and daylight length |

## What's here

| Path | What it is |
| --- | --- |
| `Copy_of_Challange_1_Weather_forecasting_.ipynb` | The original Challenge 1 notebook (Google Colab) |
| `Challange_2_Weather_Classification.ipynb` | The original Challenge 2 notebook (Google Colab) |
| `predicta/` | The same methods as reusable, tested Python code |
| `run_challenge1.py`, `run_challenge2.py` | Make each submission file from the command line |
| `tests/` | 10 tests on made-up weather data, so they run without the competition files |

## Run it

The competition data isn't in this repo. Put `historical_weather.csv` and `submission_key.csv` (Challenge 1) and `daily_data.csv` (Challenge 2) in one folder, then:

```bash
pip install -r requirements.txt
python run_challenge1.py --data-dir data/            # add --fast to skip SARIMA
python run_challenge2.py --data-dir data/            # prints hold-out accuracy
python -m unittest discover -s tests
```

## Fixes compared with the notebooks

- **Challenge 2 on new pandas:** `data['condition_text'].fillna('Unknown', inplace=True)` no longer changes the table on pandas 2.2 and later. The 'Unknown' rows were never created, so the notebook would fail. The new code finds missing labels directly.
- **Challenge 2 accuracy:** the new code keeps 20% of the labelled days aside and reports accuracy on them. The notebook didn't measure accuracy.
- **Challenge 1 gaps:** missing readings are now interpolated inside each city. The notebook interpolated the whole table at once, so one city's gap could be filled from another city's numbers.
- **Challenge 1 lags and rolling means:** these are worked out per city with `groupby(...).transform`, so they always line up with the right rows.
- **Challenge 1 duplicated code:** the random forest and XGBoost forecasts were copies of each other. They now share one function, so any model can be plugged in.
- **SARIMA season:** the notebook used a 12-day season on daily data. The default is now 7 (weekly), and you can change it.
- `sunrise`/`sunset` values that can't be read (such as "No sunrise") become blank instead of stopping the run.
