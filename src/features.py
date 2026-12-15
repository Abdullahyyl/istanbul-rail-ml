"""Pull ridership data from PostgreSQL with SQL and build model features.

Usage (quick check): python -m src.features
"""
import pandas as pd
from sqlalchemy import text

from src.db import get_engine

# Data after this date is broken at the source (IBB), so it is not used.
DATA_END = "2024-08-01"
# Time-based split (no random shuffling for time series).
TEST_START = "2024-01-01"
# A line needs at least this many passages per active hour to be modelled.
# Both rules below are measured on the TRAINING period only, so the choice of
# lines never looks at the test data (no leakage).
MIN_AVG_PASSAGES = 100
# A line needs this many days of data in the training period to be learned.
MIN_TRAIN_DAYS = 365

SQL = """
WITH model_lines AS (
    -- Keep only lines with enough history and enough volume in the training period
    SELECT line_id
    FROM ridership
    WHERE ride_date < :test_start
    GROUP BY line_id
    HAVING count(DISTINCT ride_date) >= :min_train_days
       AND avg(passages) >= :min_avg
),
line_days AS (
    -- Days on which the line has data (days without any data stay missing)
    SELECT DISTINCT line_id, ride_date
    FROM ridership
    WHERE ride_date < :data_end
      AND line_id IN (SELECT line_id FROM model_lines)
),
grid AS (
    -- Every hour of those days; hours with no row mean 0 passages
    SELECT ld.line_id, ld.ride_date, h.ride_hour
    FROM line_days ld
    CROSS JOIN generate_series(0, 23) AS h(ride_hour)
)
SELECT g.line_id,
       l.line_code,
       g.ride_date,
       g.ride_hour,
       COALESCE(r.passages, 0) AS passages,
       hol.kind                AS holiday_kind
FROM grid g
JOIN lines l ON l.line_id = g.line_id
LEFT JOIN ridership r
       ON r.line_id = g.line_id AND r.ride_date = g.ride_date AND r.ride_hour = g.ride_hour
LEFT JOIN holidays hol ON hol.holiday_date = g.ride_date
ORDER BY g.line_id, g.ride_date, g.ride_hour
"""


def load_raw(engine=None):
    """Step 1: fetch the data with SQL."""
    engine = engine or get_engine()
    params = {
        "data_end": DATA_END, "test_start": TEST_START,
        "min_train_days": MIN_TRAIN_DAYS, "min_avg": MIN_AVG_PASSAGES,
    }
    return pd.read_sql(text(SQL), engine, params=params, parse_dates=["ride_date"])


def add_features(df):
    """Step 2: calendar, holiday and lag features."""
    df = df.copy()
    df["ts"] = df["ride_date"] + pd.to_timedelta(df["ride_hour"], unit="h")

    # Calendar features
    df["day_of_week"] = df["ride_date"].dt.day_of_week     # 0 = Monday
    df["month"] = df["ride_date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Holiday features (holiday_kind is NULL on normal days)
    df["is_holiday"] = (df["holiday_kind"] == "resmi_tatil").astype(int)
    df["is_bayram"] = (df["holiday_kind"] == "dini_bayram").astype(int)
    df["is_arife"] = (df["holiday_kind"] == "arife").astype(int)

    # Lag features: same line, same hour, 1 day and 7 days earlier.
    # Merging on the timestamp (not shifting rows) keeps it correct when a day is missing.
    for name, hours in [("lag_24h", 24), ("lag_168h", 168)]:
        lag = df[["line_id", "ts", "passages"]].copy()
        lag["ts"] = lag["ts"] + pd.Timedelta(hours=hours)
        lag = lag.rename(columns={"passages": name})
        df = df.merge(lag, on=["line_id", "ts"], how="left")

    # The first week of every line has no lag values: drop those rows
    df = df.dropna(subset=["lag_24h", "lag_168h"]).reset_index(drop=True)

    # Line as one-hot columns (a tree model cannot use text directly)
    df = pd.get_dummies(df, columns=["line_code"], prefix="line", dtype=int)
    return df


def split_train_test(df):
    """Step 3: time-based split."""
    train = df[df["ride_date"] < TEST_START]
    test = df[df["ride_date"] >= TEST_START]
    return train, test


def feature_columns(df):
    """Columns the model learns from."""
    base = ["ride_hour", "day_of_week", "month", "is_weekend",
            "is_holiday", "is_bayram", "is_arife", "lag_24h", "lag_168h"]
    return base + [c for c in df.columns if c.startswith("line_")
                   and c not in ("line_id",)]


if __name__ == "__main__":
    raw = load_raw()
    print("Raw rows from SQL:", len(raw), "| lines:", raw["line_id"].nunique())
    data = add_features(raw)
    train, test = split_train_test(data)
    print("After features:", len(data), "rows")
    print("Train:", len(train), train["ride_date"].min().date(), "->", train["ride_date"].max().date())
    print("Test: ", len(test), test["ride_date"].min().date(), "->", test["ride_date"].max().date())
    print("Feature columns:", len(feature_columns(data)))
    print("Missing values:", int(data[feature_columns(data)].isna().sum().sum()))
    print(data.head(3).T)
