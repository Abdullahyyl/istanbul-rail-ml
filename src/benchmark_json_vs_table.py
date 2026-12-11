"""Compare the same data stored as a relational table and as JSONB documents.

Measures, without and then with the extra indexes of sql/02_indexes.sql:
  - query execution time in the database (EXPLAIN ANALYZE)
  - time to load the model's input data into pandas
  - storage size
It also checks that both structures give identical data (so model accuracy is the same).

Usage: python -m src.benchmark_json_vs_table
Results are printed and saved to docs/report/benchmark_results.md
"""
import statistics
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.db import get_engine

REPEATS = 5
LINE = "KADIKOY-KARTAL"
INDEX_FILE = Path("sql/02_indexes.sql")
OUTPUT = Path("docs/report/benchmark_results.md")
OUR_INDEXES = ("idx_ridership_date, idx_predictions_line_date, idx_anomalies_date, "
               "idx_anomalies_line_date, idx_ridership_json_gin, idx_ridership_json_line_date")

# The same question asked to both structures: (name, table SQL, JSON SQL)
QUERIES = [
    ("Q1: one line, one month",
     f"""SELECT r.ride_date, r.ride_hour, r.passages
         FROM ridership r
         WHERE r.line_id = (SELECT line_id FROM lines WHERE line_name = '{LINE}')
           AND r.ride_date BETWEEN '2023-03-01' AND '2023-03-31'""",
     f"""SELECT doc->>'date', (doc->>'hour')::int, (doc->>'passages')::int
         FROM ridership_json
         WHERE doc->>'line' = '{LINE}'
           AND doc->>'date' BETWEEN '2023-03-01' AND '2023-03-31'"""),
    ("Q2: all lines, one day",
     """SELECT line_id, ride_hour, passages FROM ridership
        WHERE ride_date = '2023-03-15'""",
     """SELECT doc->>'line', (doc->>'hour')::int, (doc->>'passages')::int
        FROM ridership_json
        WHERE doc @> '{"date": "2023-03-15"}'"""),
    ("Q3: monthly totals per line (aggregation)",
     """SELECT line_id, date_trunc('month', ride_date), sum(passages)
        FROM ridership GROUP BY 1, 2""",
     """SELECT doc->>'line', left(doc->>'date', 7), sum((doc->>'passages')::int)
        FROM ridership_json GROUP BY 1, 2"""),
]

# Loading the full data set, as the ML pipeline would do
LOAD_TABLE = """SELECT l.line_name AS line, r.ride_date AS date, r.ride_hour AS hour, r.passages
                FROM ridership r JOIN lines l USING (line_id)"""
LOAD_JSON = """SELECT doc->>'line' AS line, (doc->>'date')::date AS date,
                      (doc->>'hour')::int AS hour, (doc->>'passages')::int AS passages
               FROM ridership_json"""


def fill_json_table(engine):
    """Copy the relational data into the JSONB table."""
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE ridership_json RESTART IDENTITY"))
        conn.execute(text("""
            INSERT INTO ridership_json (doc)
            SELECT jsonb_build_object('date', r.ride_date, 'hour', r.ride_hour,
                                      'line', l.line_name, 'passages', r.passages)
            FROM ridership r JOIN lines l USING (line_id)"""))
        return conn.execute(text("SELECT count(*) FROM ridership_json")).scalar()


def query_ms(conn, sql):
    """Median execution time in milliseconds, measured by PostgreSQL itself."""
    times = []
    for _ in range(REPEATS + 1):
        plan = conn.exec_driver_sql("EXPLAIN (ANALYZE, FORMAT JSON) " + sql).scalar()
        times.append(plan[0]["Execution Time"])
    return statistics.median(times[1:])  # first run only warms the cache


def load_seconds(engine, sql):
    """Median time to bring the whole data set into a pandas DataFrame."""
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        pd.read_sql(text(sql), engine)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def measure(engine):
    results = {}
    with engine.connect() as conn:
        for name, table_sql, json_sql in QUERIES:
            results[name] = (query_ms(conn, table_sql), query_ms(conn, json_sql))
    return results


def analyze(engine):
    """Refresh the planner statistics."""
    with engine.begin() as conn:
        conn.exec_driver_sql("ANALYZE ridership")
        conn.exec_driver_sql("ANALYZE ridership_json")


def sizes(engine):
    sql = text("SELECT pg_size_pretty(pg_relation_size(:t)), "
               "pg_size_pretty(pg_indexes_size(:t)), "
               "pg_size_pretty(pg_total_relation_size(:t))")
    with engine.connect() as conn:
        return {t: conn.execute(sql, {"t": t}).fetchone()
                for t in ("ridership", "ridership_json")}


def main():
    engine = get_engine()
    rows = fill_json_table(engine)
    print(f"ridership_json filled with {rows} documents")

    # Without the extra indexes (primary keys still exist)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP INDEX IF EXISTS {OUR_INDEXES}")
    analyze(engine)
    before = measure(engine)

    # With the extra indexes
    with engine.begin() as conn:
        conn.exec_driver_sql(INDEX_FILE.read_text(encoding="utf-8"))
    analyze(engine)
    after = measure(engine)

    table_load = load_seconds(engine, LOAD_TABLE)
    json_load = load_seconds(engine, LOAD_JSON)

    # Same data from both structures -> a model would get identical input
    keys = ["line", "date", "hour"]
    a = pd.read_sql(text(LOAD_TABLE), engine).sort_values(keys).reset_index(drop=True)
    b = pd.read_sql(text(LOAD_JSON), engine).sort_values(keys).reset_index(drop=True)
    identical = a.astype(str).equals(b.astype(str))
    size = sizes(engine)

    out = [f"# JSON vs relational table ({rows:,} rows, median of {REPEATS} runs)", "",
           "## Query execution time (ms)", "",
           "| Query | Table, no extra index | JSON, no extra index | Table, indexed | JSON, indexed |",
           "|---|---|---|---|---|"]
    for name in before:
        out.append(f"| {name} | {before[name][0]:.1f} | {before[name][1]:.1f} "
                   f"| {after[name][0]:.1f} | {after[name][1]:.1f} |")
    out += ["", "## Loading the full data set into pandas (model input)", "",
            "| Structure | Seconds |", "|---|---|",
            f"| Relational table | {table_load:.2f} |",
            f"| JSON documents | {json_load:.2f} |", "",
            "## Storage", "", "| Table | Data | Indexes | Total |", "|---|---|---|---|"]
    for name, (data, idx, total) in size.items():
        out.append(f"| {name} | {data} | {idx} | {total} |")
    out += ["", f"Both structures return identical data: **{identical}**"]

    report = "\n".join(out)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
