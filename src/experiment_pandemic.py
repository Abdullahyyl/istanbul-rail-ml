"""Experiment: does removing the pandemic period from the training data help?

Same Random Forest and same test set as train.py; only the training rows change.

Usage:
    python -m src.experiment_pandemic             # run and save to the database
    python -m src.experiment_pandemic --no-save
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.db import get_engine
from src.features import add_features, feature_columns, load_raw, split_train_test
from src.train import MAPE_MIN_ACTUAL, RF_PARAMS, compute_metrics, save_run

# Approximate pandemic period in Turkey: first case -> full normalisation.
PANDEMIC_START = pd.Timestamp("2020-03-11")
PANDEMIC_END = pd.Timestamp("2021-06-30")


def main():
    save = "--no-save" not in sys.argv
    engine = get_engine()

    data = add_features(load_raw(engine))
    train, test = split_train_test(data)
    cols = feature_columns(data)

    in_pandemic = train["ride_date"].between(PANDEMIC_START, PANDEMIC_END)
    train_clean = train[~in_pandemic]
    print(f"Train rows: {len(train)} -> {len(train_clean)} "
          f"(removed {int(in_pandemic.sum())} pandemic rows)")

    t0 = time.time()
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(train_clean[cols], train_clean["passages"])
    seconds = time.time() - t0
    pred = np.clip(model.predict(test[cols]), 0, None)
    metrics = compute_metrics(test["passages"].to_numpy(dtype=float), pred)

    print(f"\nRandom forest without pandemic: MAE {metrics['mae']:.1f} | "
          f"RMSE {metrics['rmse']:.1f} | MAPE {metrics['mape']:.2f}% | {seconds:.0f}s")

    if save:
        params = {**RF_PARAMS, "mape_min_actual": MAPE_MIN_ACTUAL,
                  "excluded_from": str(PANDEMIC_START.date()),
                  "excluded_to": str(PANDEMIC_END.date())}
        run_id = save_run(engine, "random_forest_no_pandemic", params, train_clean,
                          test, metrics, seconds, pred)
        print(f"Saved to database: model_runs {run_id}")


if __name__ == "__main__":
    main()
