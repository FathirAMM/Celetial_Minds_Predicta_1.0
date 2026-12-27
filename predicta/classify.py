"""Challenge 2: fill in the missing weather condition for each day."""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from .features import add_daylight

DROP = ["day_id", "city_id", "condition_text"]
PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.1, 0.2],
    "max_depth": [3, 4, 5],
    "subsample": [0.8, 0.9, 1.0],
}


def split_known_unknown(data):
    """Rows with a condition are for training; rows without one are what we predict.

    The notebook filled blanks with `data['condition_text'].fillna(..., inplace=True)`.
    On pandas 2.2+ that no longer changes `data`, so the 'Unknown' rows were never created.
    """
    data = add_daylight(data)
    missing = data["condition_text"].isna() | (data["condition_text"].astype(str).str.strip() == "")
    feature_cols = [c for c in data.columns if c not in DROP and pd.api.types.is_numeric_dtype(data[c])]
    return data[~missing], data[missing], feature_cols


def train(known, feature_cols, n_iter=50, cv=3, seed=42):
    """Tune a gradient boosting model, and report accuracy on a 20% hold-out set."""
    X, y = known[feature_cols], known["condition_text"]
    stratify = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify)
    search = RandomizedSearchCV(GradientBoostingClassifier(random_state=seed), PARAM_GRID,
                                n_iter=n_iter, scoring="accuracy", cv=cv, random_state=seed, n_jobs=-1)
    search.fit(X_tr, y_tr)
    holdout = float((search.best_estimator_.predict(X_te) == y_te).mean())
    final = search.best_estimator_.fit(X, y)  # refit on all known rows
    return final, holdout


def fill_missing_conditions(data, n_iter=50, cv=3):
    """Return (submission with day_id and condition_text for every day, hold-out accuracy)."""
    known, unknown, feature_cols = split_known_unknown(data)
    model, holdout = train(known, feature_cols, n_iter=n_iter, cv=cv)
    filled = data[["day_id", "condition_text"]].copy()
    if len(unknown):
        filled.loc[unknown.index, "condition_text"] = model.predict(unknown[feature_cols])
    return filled, holdout
