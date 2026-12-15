"""Detect anomalies: hours where actual ridership is far from what the model expects.

Step 1: leave-one-year-out predictions. Each year is predicted by a Random Forest
        that was trained on the OTHER years, so the model has never seen that year
        (otherwise it would simply memorise the pandemic days).
Step 2: residual = actual - predicted, scored per line and hour of day:
        z = (residual - mean) / std, using the residuals of that line and hour.
Step 3: |z| > Z_LIMIT and |residual| >= MIN_ABS_RESIDUAL  ->  anomaly.

Usage:
    python -m src.detect_anomalies             # full run, saves to the database
    python -m src.detect_anomalies --quick     # 10 trees, no saving (logic check)
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sqlalchemy import text

from src.db import get_engine
from src.features import add_features, feature_columns, load_raw
from src.train import MAPE_MIN_ACTUAL, RF_PARAMS, compute_metrics, save_run

MODEL_NAME = "random_forest_leave_one_year_out"
Z_LIMIT = 3.0
MIN_ABS_RESIDUAL = 100          # ignore tiny deviations (e.g. at night)
PANDEMIC_START = pd.Timestamp("2020-03-11")
PANDEMIC_END = pd.Timestamp("2021-06-30")


def out_of_fold_predictions(data, cols, params):
    """Predict every year with a model trained on the other years."""
    pred = np.zeros(len(data))
    years = data["ride_date"].dt.year.to_numpy()
    for year in sorted(set(years)):
        test_mask = years == year
        model = RandomForestRegressor(**params)
        model.fit(data.loc[~test_mask, cols], data.loc[~test_mask, "passages"])
        pred[test_mask] = model.predict(data.loc[test_mask, cols])
        print(f"  year {year}: predicted {int(test_mask.sum())} rows", flush=True)
    return np.clip(pred, 0, None)


def find_anomalies(df, holiday_names):
    """Score residuals per (line, hour) and keep the large ones."""
    df = df.copy()
    df["residual"] = df["passages"] - df["predicted"]
    group = df.groupby(["line_id", "ride_hour"])["residual"]
    # Standard z-score: (value - mean) / standard deviation, per line and hour of day
    df["score"] = (df["residual"] - group.transform("mean")) / group.transform("std")

    flagged = df[(df["score"].abs() > Z_LIMIT) & (df["residual"].abs() >= MIN_ABS_RESIDUAL)].copy()

    flagged["severity"] = pd.cut(flagged["score"].abs(), [Z_LIMIT, 4, 6, np.inf],
                                 labels=["low", "medium", "high"]).astype(str)

    def make_note(row):
        direction = "Beklenenden düşük" if row["residual"] < 0 else "Beklenenden yüksek"
        if PANDEMIC_START <= row["ride_date"] <= PANDEMIC_END:
            return f"{direction}; pandemi dönemi"
        holiday = holiday_names.get(row["ride_date"].date())
        return f"{direction}; {holiday}" if holiday else direction

    flagged["note"] = flagged.apply(make_note, axis=1)
    return flagged


def main():
    quick = "--quick" in sys.argv
    engine = get_engine()
    params = {**RF_PARAMS, "n_estimators": 10} if quick else RF_PARAMS

    data = add_features(load_raw(engine))
    cols = feature_columns(data)
    print(f"Rows: {len(data)} | years: {sorted(data['ride_date'].dt.year.unique())}")

    t0 = time.time()
    data["predicted"] = out_of_fold_predictions(data, cols, params)
    seconds = time.time() - t0

    metrics = compute_metrics(data["passages"].to_numpy(dtype=float),
                              data["predicted"].to_numpy())
    print(f"Out-of-fold: MAE {metrics['mae']:.1f} | RMSE {metrics['rmse']:.1f} | "
          f"MAPE {metrics['mape']:.2f}% | {seconds:.0f}s")

    with engine.connect() as conn:
        names = conn.execute(text("SELECT holiday_date, name FROM holidays")).fetchall()
    holiday_names = {d: n for d, n in names}

    anomalies = find_anomalies(data, holiday_names)
    print(f"\nAnomalies: {len(anomalies)} of {len(data)} hours "
          f"({len(anomalies) / len(data) * 100:.2f}%)")
    print(anomalies["severity"].value_counts().to_string())
    print("\nDays with the most anomalous hours (summed over lines):")
    print(anomalies.groupby("ride_date").size().sort_values(ascending=False)
          .head(12).to_string())

    if quick:
        print("\n--quick: nothing saved to the database")
        return

    # Replace the previous run of this model, then write the new one.
    with engine.begin() as conn:
        old = [r[0] for r in conn.execute(
            text("SELECT run_id FROM model_runs WHERE model_name = :n"), {"n": MODEL_NAME})]
        for run_id in old:
            for table in ("anomalies", "predictions", "model_runs"):
                conn.execute(text(f"DELETE FROM {table} WHERE run_id = :r"), {"r": run_id})

    run_id = save_run(engine, MODEL_NAME,
                      {**params, "scheme": "leave-one-year-out", "z_limit": Z_LIMIT,
                       "min_abs_residual": MIN_ABS_RESIDUAL, "mape_min_actual": MAPE_MIN_ACTUAL},
                      data, data, metrics, seconds, data["predicted"].to_numpy())

    out = pd.DataFrame({
        "run_id": run_id,
        "line_id": anomalies["line_id"].to_numpy(),
        "ride_date": anomalies["ride_date"].dt.date.to_numpy(),
        "ride_hour": anomalies["ride_hour"].to_numpy(),
        "actual": anomalies["passages"].to_numpy(),
        "predicted": anomalies["predicted"].to_numpy(),
        "score": anomalies["score"].to_numpy(),
        "severity": anomalies["severity"].to_numpy(),
        "note": anomalies["note"].to_numpy(),
    })
    out.to_sql("anomalies", engine, if_exists="append", index=False,
               method="multi", chunksize=5000)
    print(f"\nSaved to database: model_runs {run_id}, {len(out)} anomalies")


if __name__ == "__main__":
    main()
