-- Indexes for the Istanbul rail ridership project.
-- Apply AFTER the data is loaded and AFTER the "before" timings are measured
-- with EXPLAIN ANALYZE, so the report can compare query time without / with index.
-- Re-runnable.
--
-- Note: the primary key of ridership (line_id, ride_date, ride_hour) already
-- creates an index. It helps queries that filter by line first. It does NOT help
-- queries that filter only by date (e.g. "all lines on 2020-03-23"), because
-- ride_date is not the first column. That is why idx_ridership_date is added.

-- Queries across all lines for a date range (daily totals, holiday analysis)
CREATE INDEX IF NOT EXISTS idx_ridership_date
    ON ridership (ride_date);

-- Streamlit chart: predictions of one line in a date range
CREATE INDEX IF NOT EXISTS idx_predictions_line_date
    ON predictions (line_id, ride_date);

-- Streamlit anomaly list: by date, and by line + date
CREATE INDEX IF NOT EXISTS idx_anomalies_date
    ON anomalies (ride_date);
CREATE INDEX IF NOT EXISTS idx_anomalies_line_date
    ON anomalies (line_id, ride_date);

-- JSON documents: GIN index speeds up containment queries such as
--   WHERE doc @> '{"line": "KADIKOY-KARTAL"}'
CREATE INDEX IF NOT EXISTS idx_ridership_json_gin
    ON ridership_json USING GIN (doc jsonb_path_ops);

-- GIN cannot help with ">= / <=" conditions, so line + date range queries on the
-- JSON table get a B-tree index on the extracted values.
CREATE INDEX IF NOT EXISTS idx_ridership_json_line_date
    ON ridership_json ((doc->>'line'), (doc->>'date'));

-- To remove them again (for the "before" measurement):
-- DROP INDEX IF EXISTS idx_ridership_date, idx_predictions_line_date,
--     idx_anomalies_date, idx_anomalies_line_date, idx_ridership_json_gin,
--     idx_ridership_json_line_date;
