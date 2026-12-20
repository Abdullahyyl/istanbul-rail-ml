# When Istanbul Stopped: Rail Ridership Forecasting and Anomaly Detection

Database Management course project (Biruni University).

Medium article: [When Istanbul Stopped: Teaching a Database and a Model to Notice the Unusual](https://medium.com/@abdullahyayla268/when-istanbul-stopped-teaching-a-database-and-a-model-to-notice-the-unusual-2b818d76c6ca)

Demo video: [youtu.be/97PCMP4CqpQ](https://youtu.be/97PCMP4CqpQ)

A machine learning model forecasts the hourly ridership of Istanbul rail lines. It reads
its training data **directly from PostgreSQL with SQL** (no CSV handed to the model) and
**writes predictions, metrics and detected anomalies back to the database**. A Streamlit
app shows everything by querying the database.

![Architecture](docs/architecture/architecture.png)

Editable version: [docs/architecture/architecture.svg](docs/architecture/architecture.svg)

## What it does

| Step | File | What happens |
|---|---|---|
| 1. Storage | `sql/01_schema.sql` | 7 tables: `lines`, `ridership`, `holidays`, `model_runs`, `predictions`, `anomalies`, `ridership_json` |
| 2. SQL extraction | `src/features.py` | One SQL query selects the lines, fills missing hours and joins holidays |
| 3. Preprocessing | `src/features.py` | Calendar, holiday and lag features (same hour 1 day and 7 days earlier), one-hot lines |
| 4. Algorithm | `src/train.py` | Random Forest, compared with a baseline ("same hour last week") |
| 5. Training and testing | `src/train.py` | Time-based split: train 2020-2023, test January-July 2024. MAE, RMSE, MAPE |
| 6. Results back in the system | `src/train.py`, `src/detect_anomalies.py`, `app/streamlit_app.py` | Written to `model_runs`, `predictions`, `anomalies`; shown in Streamlit |

Extra: `src/experiment_pandemic.py` (effect of removing the pandemic period from training) and
`src/benchmark_json_vs_table.py` (same data as JSON documents vs relational table).

## Data

IBB Open Data Portal, "Hourly Public Transport Data Set":
https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set

- Only rail (`transport_type_id = 2`) is used. Normal and transfer passages are summed per date, hour and line.
- Raw monthly files are large (1-1.7 GB each, about 65 GB for all months). They are **not stored in Git**.
- IBB published **empty files for November and December 2024**, and the data from **August 2024 is mostly missing** (only 19 of 79 days complete). The analysis therefore stops at **31 July 2024**.

## Results

Test period: 1 January - 31 July 2024, 18 lines, 91,704 line-hours.

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| Baseline (same hour last week) | 863.7 | 2660.9 | 19.36 |
| Random Forest | 578.5 | 1704.8 | 13.48 |
| Random Forest, pandemic removed from training | 567.4 | 1648.9 | 13.39 |

MAPE is computed only on hours with at least 100 actual passages (night hours would divide by almost zero).

Anomaly detection uses a leave-one-year-out Random Forest, so each year is predicted by a model that has not seen it.
An hour is an anomaly when `|z| > 3` (z-score `(residual - mean) / std`, per line and hour of day) and the gap is at least 100 passages.
The modelled lines are chosen from the training period only (2020-2023), so the test data is never used for that choice.
This finds 10,691 anomalous hours (1.7%), mostly holidays and the start of the pandemic (16 March 2020).

JSON vs table benchmark results: [docs/report/benchmark_results.md](docs/report/benchmark_results.md).

## Dashboard

Every number and chart is read from PostgreSQL. Forecast tab, start of the pandemic (the blue line leaves the expected band on 16 March 2020):

![Forecast tab](docs/report/images/dashboard_forecast_pandemic.png)

More screenshots: [anomalies](docs/report/images/dashboard_anomalies.png), [model comparison](docs/report/images/dashboard_models.png), [New Year 2024](docs/report/images/dashboard_forecast_newyear.png).

## Software (versions used)

| Software | Version |
|---|---|
| Docker Desktop (engine) | 29.5.3 |
| PostgreSQL (Docker image `postgres:16`) | 16.15 |
| Python | 3.13.2 |
| pandas / numpy / scikit-learn | 3.1.2 / 2.5.5 / 1.9.1 |
| SQLAlchemy / psycopg2-binary | 2.1.9 / 2.9.13 |
| Streamlit / plotly | 1.68.0 / 7.2.0 |
| Git | 2.47.1 |

## Setup

Commands are for Windows PowerShell. Run them from the project folder.

**1. Get the code and the settings**
```powershell
git clone https://github.com/Abdullahyyl/istanbul-rail-ml.git
cd istanbul-rail-ml
copy .env.example .env      # then open .env and set POSTGRES_PASSWORD
```

**2. Start PostgreSQL (Docker Desktop must be running)**
```powershell
docker compose up -d
```

**3. Python environment**
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

**4. Check the database connection**
```powershell
.venv\Scripts\python -m src.db
```

## Quick start: restore the finished database (about 10 seconds)

Downloading and loading all data takes about 90 minutes (see below). To see the finished system
right away, restore the database backup `rail_db.dump` (22 MB, sent with the project e-mail; it is not in Git).
It contains all tables with the loaded data, predictions and anomalies. Use it on the fresh database from Setup step 2:

```powershell
mkdir backup                      # put rail_db.dump into this folder
docker cp backup\rail_db.dump rail_postgres:/tmp/rail_db.dump
docker exec rail_postgres pg_restore -U rail_user -d rail_db --no-owner /tmp/rail_db.dump
.venv\Scripts\streamlit run app\streamlit_app.py     # opens http://localhost:8501
```

Check: `docker exec rail_postgres psql -U rail_user -d rail_db -c "SELECT count(*) FROM ridership;"` should print 577891.

To create a new backup yourself:
```powershell
docker exec rail_postgres pg_dump -U rail_user -d rail_db -Fc --no-owner -f /tmp/rail_db.dump
docker cp rail_postgres:/tmp/rail_db.dump backup\rail_db.dump
```

## Run the pipeline from scratch

Run in this order (all from the project folder):

```powershell
# Tables and holidays (copy the SQL file into the container, then run it with psql)
# WARNING: 01_schema.sql drops and recreates all tables. Run it only on a fresh database.
docker cp sql\01_schema.sql rail_postgres:/tmp/01_schema.sql
docker exec rail_postgres psql -U rail_user -d rail_db -f /tmp/01_schema.sql
docker cp sql\03_holidays.sql rail_postgres:/tmp/03_holidays.sql
docker exec rail_postgres psql -U rail_user -d rail_db -f /tmp/03_holidays.sql

# Data: download (about 1 hour, about 65 GB) and load into PostgreSQL (about 25 minutes)
.venv\Scripts\python -m src.download
.venv\Scripts\python -m src.load

# Optional: data quality report
docker cp sql\04_quality_checks.sql rail_postgres:/tmp/04_quality_checks.sql
docker exec rail_postgres psql -U rail_user -d rail_db -f /tmp/04_quality_checks.sql

# Model: baseline + Random Forest (about 2 minutes), results go to the database
.venv\Scripts\python -m src.train
.venv\Scripts\python -m src.experiment_pandemic      # optional experiment

# Anomalies: 5 trainings, about 3-10 minutes
.venv\Scripts\python -m src.detect_anomalies

# Optional: JSON vs table benchmark (also creates the indexes of sql\02_indexes.sql)
.venv\Scripts\python -m src.benchmark_json_vs_table

# Web app
.venv\Scripts\streamlit run app\streamlit_app.py     # opens http://localhost:8501
```

Notes:
- Settings (database user, password, port) are read from `.env`. Passwords are never written in code.
- The `docker exec` commands above use the default user `rail_user` and database `rail_db` from `.env.example`. If you change them in `.env`, change them in these commands too.
- `python -m src.download 2020-01` downloads a single month, `python -m src.load 2020-01` loads it. This is a quick way to try the system.
- `python -m src.load --delete-raw` deletes each CSV after loading it, to save disk space.
- Re-running `src.load` is safe: the month is deleted and inserted again.

## Project structure

```
docker-compose.yml        PostgreSQL 16 container
.env.example              example settings (real .env is not in Git)
requirements.txt          pinned Python packages
sql/                      schema, indexes, holidays, data quality checks
src/                      download, load, features, train, anomalies, benchmark
app/streamlit_app.py      web interface
docs/architecture/        architecture diagram (SVG and PNG)
docs/report/              benchmark results
data/                     raw CSV files (not in Git)
```

## Limitations

- IBB data ends effectively in July 2024 (see Data).
- The model can only forecast levels it has seen; ridership grew during 2020-2023, so 2024 is slightly under-predicted (mean residual +54 passages per line-hour).
- The anomaly rule finds sudden shocks (start of the pandemic) but not long-lasting regimes: the lag features adapt to the new level within a week.
- The day exactly one week after a holiday is often flagged as an anomaly by mistake: the 7-day lag feature then points at the (quiet) holiday, so the model expects too few passengers. Example: 8 January 2024 (lag = 1 January) and 8 May 2023 (lag = 1 May). These are model artefacts, not real events.
- Holiday dates were entered by hand for 2020-2024; administrative leave bridges are not included.
