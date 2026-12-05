"""Load raw monthly CSV files into PostgreSQL.

For each month: keep only rail rows (transport_type_id = 2), sum passages per
date x hour x line (Normal + Aktarma together) and insert into `ridership`.

Usage:
    python -m src.load                 # every file in data/raw
    python -m src.load 2020-01         # one month only
    python -m src.load --delete-raw    # delete each CSV after it is loaded
"""
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.db import get_engine

RAW_DIR = Path("data/raw")
RAIL = 2
USE_COLS = [
    "transition_date", "transition_hour", "transport_type_id",
    "line", "line_name", "number_of_passage",
]
GROUP_COLS = ["transition_date", "transition_hour", "line", "line_name"]


def aggregate_month(csv_path):
    """Read the CSV in chunks, keep rail rows and sum passages per hour and line."""
    parts = []
    reader = pd.read_csv(
        csv_path, usecols=USE_COLS, chunksize=2_000_000,
        encoding="utf-8", encoding_errors="replace",
        dtype={"transition_date": str, "line": str, "line_name": str},
    )
    for chunk in reader:
        rail = chunk[chunk["transport_type_id"] == RAIL]
        parts.append(rail.groupby(GROUP_COLS)["number_of_passage"].sum())
    # The same group can appear in two chunks, so sum once more.
    return pd.concat(parts).groupby(level=GROUP_COLS).sum().reset_index()


def upsert_lines(conn, df):
    """Insert new lines into `lines` and return {line_name: line_id}."""
    for _, row in df[["line", "line_name"]].drop_duplicates().iterrows():
        conn.execute(
            text("""INSERT INTO lines (line_name, line_code, transport_type)
                    VALUES (:name, :code, :ttype)
                    ON CONFLICT (line_name) DO NOTHING"""),
            {"name": row["line"].strip(), "code": row["line_name"].strip(), "ttype": RAIL},
        )
    rows = conn.execute(text("SELECT line_name, line_id FROM lines")).fetchall()
    return {name: line_id for name, line_id in rows}


def load_month(engine, csv_path):
    df = aggregate_month(csv_path)
    df["line"] = df["line"].str.strip()
    df["ride_date"] = pd.to_datetime(df["transition_date"]).dt.date
    df["ride_hour"] = df["transition_hour"].astype(int)

    with engine.begin() as conn:  # one transaction: all or nothing
        line_ids = upsert_lines(conn, df)
        out = pd.DataFrame({
            "ride_date": df["ride_date"],
            "ride_hour": df["ride_hour"],
            "line_id": df["line"].map(line_ids),
            "passages": df["number_of_passage"],
        })
        # Delete the month first so re-running never creates duplicates.
        conn.execute(
            text("DELETE FROM ridership WHERE ride_date BETWEEN :a AND :b"),
            {"a": out["ride_date"].min(), "b": out["ride_date"].max()},
        )
        out.to_sql("ridership", conn, if_exists="append", index=False,
                   method="multi", chunksize=5000)
    return len(out)


def main():
    args = sys.argv[1:]
    delete_raw = "--delete-raw" in args
    only = next((a for a in args if not a.startswith("--")), None)

    engine = get_engine()
    for csv_path in sorted(RAW_DIR.glob("rail_*.csv")):
        key = csv_path.stem.replace("rail_", "").replace("_", "-")
        if only and key != only:
            continue
        print(f"{key}: loading ...", flush=True)
        n = load_month(engine, csv_path)
        print(f"{key}: {n} rows inserted")
        if delete_raw:
            csv_path.unlink()
            print(f"{key}: raw file deleted")


if __name__ == "__main__":
    main()
