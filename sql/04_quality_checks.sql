-- Data quality checks on the loaded ridership table.
-- Run: docker exec -i rail_postgres psql -U rail_user -d rail_db < sql/04_quality_checks.sql

\echo '--- 1. Overall summary'
SELECT count(*)                  AS rows,
       min(ride_date)            AS first_day,
       max(ride_date)            AS last_day,
       count(DISTINCT ride_date) AS days,
       count(DISTINCT line_id)   AS lines,
       sum(passages)             AS total_passages
FROM ridership;

\echo '--- 2. Incomplete days per month (a day with fewer than 18 distinct hours of data)'
WITH d AS (
    SELECT ride_date, count(DISTINCT ride_hour) AS hours
    FROM ridership GROUP BY ride_date
)
SELECT to_char(ride_date, 'YYYY-MM')       AS month,
       count(*) FILTER (WHERE hours >= 18) AS complete_days,
       count(*) FILTER (WHERE hours <  18) AS incomplete_days
FROM d
GROUP BY 1
HAVING count(*) FILTER (WHERE hours < 18) > 0
ORDER BY 1;

\echo '--- 3. Per-line coverage in the clean period (before 2024-08-01)'
SELECT l.line_code,
       l.line_name,
       min(r.ride_date)            AS first_day,
       max(r.ride_date)            AS last_day,
       count(DISTINCT r.ride_date) AS days_with_data,
       sum(r.passages)             AS total_passages,
       round(avg(r.passages))      AS avg_passages_per_hour
FROM ridership r
JOIN lines l USING (line_id)
WHERE r.ride_date < DATE '2024-08-01'
GROUP BY l.line_code, l.line_name
ORDER BY total_passages DESC;

\echo '--- 4. Lines usable for the model: data in train (2020-2023) AND test (2024-01..07), enough volume'
SELECT l.line_code,
       l.line_name,
       count(DISTINCT r.ride_date) FILTER (WHERE r.ride_date <  DATE '2024-01-01') AS train_days,
       count(DISTINCT r.ride_date) FILTER (WHERE r.ride_date >= DATE '2024-01-01') AS test_days,
       round(avg(r.passages))                                                      AS avg_passages_per_hour
FROM ridership r
JOIN lines l USING (line_id)
WHERE r.ride_date < DATE '2024-08-01'
GROUP BY l.line_code, l.line_name
HAVING count(DISTINCT r.ride_date) FILTER (WHERE r.ride_date <  DATE '2024-01-01') >= 365
   AND count(DISTINCT r.ride_date) FILTER (WHERE r.ride_date >= DATE '2024-01-01') >= 150
   AND avg(r.passages) >= 50
ORDER BY avg_passages_per_hour DESC;
