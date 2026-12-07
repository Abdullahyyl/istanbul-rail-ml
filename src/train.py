"""Train the baseline and the Random Forest, measure them, write results to PostgreSQL.

Usage:
    python -m src.train             # train, test and save to the database
    python -m src.train --no-save   # same, but do not write to the database
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sqlalchemy import text

from src.db import get_engine
from src.features import (TEST_START, add_features, feature_columns,
                          load_raw, split_train_test)

# MAPE divides by the actual value, so hours with almost no passengers
# (night) would explode it. We only use hours with at least this many passages.
MAPE_MIN_ACTUAL = 100

RF_PARAMS = {"n_estimators": 100, "min_samples_leaf": 2, "n_jobs": -1, "random_state": 42}


def compute_metrics(actual, predicted):
    """MAE, RMSE and MAPE between actual and predicted passages."""
    err = actual - predicted
    mask = actual >= MAPE_MIN_ACTUAL
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err[mask] / actual[mask])) * 100),
    }


def save_run(engine, name, params, train, test, metrics, seconds, predicted):
    """Write one row to model_runs and all test predictions to predictions."""
    with engine.begin() as conn:
        run_id = conn.execute(
            text("""INSERT INTO model_runs
                    (model_name, params, train_start, train_end, test_start, test_end,
                     mae, rmse, mape, train_seconds)
                    VALUES (:name, CAST(:params AS JSONB), :ts, :te, :vs, :ve,
                            :mae, :rmse, :mape, :sec)
                    RETURNING run_id"""),
            {"name": name, "params": json.dumps(params),
             "ts": train["ride_date"].min().date(), "te": train["ride_date"].max().date(),
             "vs": test["ride_date"].min().date(), "ve": test["ride_date"].max().date(),
             "mae": metrics["mae"], "rmse": metrics["rmse"], "mape": metrics["mape"],
             "sec": seconds},
        ).scalar()

        out = pd.DataFrame({
            "run_id": run_id,
            "line_id": test["line_id"].to_numpy(),
            "ride_date": test["ride_date"].dt.date.to_numpy(),
            "ride_hour": test["ride_hour"].to_numpy(),
            "predicted": predicted,
            "actual": test["passages"].to_numpy(),
            "residual": test["passages"].to_numpy() - predicted,
        })
        out.to_sql("predictions", conn, if_exists="append", index=False,
                   method="multi", chunksize=5000)
    return run_id


def main():
    save = "--no-save" not in sys.argv
    engine = get_engine()

    # 1. Data: pulled from PostgreSQL with SQL, then features
    data = add_features(load_raw(engine))
    train, test = split_train_test(data)
    cols = feature_columns(data)
    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Features: {len(cols)}")
    y_test = test["passages"].to_numpy(dtype=float)

    # 2. Baseline: same day and hour last week
    t0 = time.time()
    base_pred = test["lag_168h"].to_numpy(dtype=float)
    base_sec = time.time() - t0
    base_metrics = compute_metrics(y_test, base_pred)

    # 3. Random Forest
    t0 = time.time()
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(train[cols], train["passages"])
    rf_sec = time.time() - t0
    rf_pred = np.clip(model.predict(test[cols]), 0, None)  # passages cannot be negative
    rf_metrics = compute_metrics(y_test, rf_pred)

    # 4. Results
    print(f"\n{'model':<22}{'MAE':>10}{'RMSE':>10}{'MAPE %':>10}{'train s':>10}")
    print(f"{'baseline (lag 7d)':<22}{base_metrics['mae']:>10.1f}{base_metrics['rmse']:>10.1f}"
          f"{base_metrics['mape']:>10.2f}{base_sec:>10.2f}")
    print(f"{'random forest':<22}{rf_metrics['mae']:>10.1f}{rf_metrics['rmse']:>10.1f}"
          f"{rf_metrics['mape']:>10.2f}{rf_sec:>10.2f}")

    importance = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    print("\nTop features:")
    print(importance.head(8).round(4).to_string())

    # 5. Write back to the database
    if save:
        extra = {"mape_min_actual": MAPE_MIN_ACTUAL, "test_start": TEST_START}
        id_base = save_run(engine, "baseline_lag_168h", extra, train, test,
                           base_metrics, base_sec, base_pred)
        id_rf = save_run(engine, "random_forest", {**RF_PARAMS, **extra}, train, test,
                         rf_metrics, rf_sec, rf_pred)
        print(f"\nSaved to database: model_runs {id_base} (baseline), {id_rf} (random forest)")


if __name__ == "__main__":
    main()
