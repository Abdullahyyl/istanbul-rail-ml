-- Schema for the Istanbul rail ridership project.
-- Re-runnable: drops existing tables first (development only).

DROP TABLE IF EXISTS anomalies, predictions, model_runs, ridership_json,
                     ridership, holidays, lines CASCADE;

-- Line dictionary: each line name is stored once (normalization).
CREATE TABLE lines (
    line_id        SERIAL PRIMARY KEY,
    line_name      TEXT UNIQUE NOT NULL,      -- route name, e.g. KADIKOY-KARTAL
    line_code      TEXT,                      -- short code, e.g. M4
    transport_type SMALLINT NOT NULL          -- 2 = rail
);

-- Main data: hourly passages per line (Normal + Aktarma summed).
CREATE TABLE ridership (
    ride_date  DATE     NOT NULL,
    ride_hour  SMALLINT NOT NULL CHECK (ride_hour BETWEEN 0 AND 23),
    line_id    INT      NOT NULL REFERENCES lines(line_id),
    passages   INT      NOT NULL,
    PRIMARY KEY (line_id, ride_date, ride_hour)
);

-- Official holidays / special days, used as model features.
CREATE TABLE holidays (
    holiday_date DATE PRIMARY KEY,
    name         TEXT NOT NULL,
    kind         TEXT                         -- resmi_tatil, dini_bayram, arife, ...
);

-- One row per model training run, with its metrics.
CREATE TABLE model_runs (
    run_id        SERIAL PRIMARY KEY,
    model_name    TEXT NOT NULL,
    params        JSONB,
    train_start   DATE, train_end DATE,
    test_start    DATE, test_end  DATE,
    mae           NUMERIC, rmse NUMERIC, mape NUMERIC,
    train_seconds NUMERIC,
    created_at    TIMESTAMPTZ DEFAULT now()
);

-- Model output written back to the database.
CREATE TABLE predictions (
    run_id    INT REFERENCES model_runs(run_id),
    line_id   INT REFERENCES lines(line_id),
    ride_date DATE,
    ride_hour SMALLINT,
    predicted NUMERIC,
    actual    INT,
    residual  NUMERIC,
    PRIMARY KEY (run_id, line_id, ride_date, ride_hour)
);

-- Detected anomalies (large gap between actual and predicted).
CREATE TABLE anomalies (
    anomaly_id SERIAL PRIMARY KEY,
    run_id     INT REFERENCES model_runs(run_id),
    line_id    INT REFERENCES lines(line_id),
    ride_date  DATE,
    ride_hour  SMALLINT,
    actual     INT,
    predicted  NUMERIC,
    score      NUMERIC,
    severity   TEXT,                          -- low / medium / high
    note       TEXT
);

-- Same data as JSON documents, for the JSON vs table benchmark.
CREATE TABLE ridership_json (
    id  BIGSERIAL PRIMARY KEY,
    doc JSONB NOT NULL                        -- {"date": "...", "hour": 8, "line": "...", "passages": 1234}
);
