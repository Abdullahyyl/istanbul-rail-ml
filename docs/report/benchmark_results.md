# JSON vs relational table (577,891 rows, median of 5 runs)

## Query execution time (ms)

| Query | Table, no extra index | JSON, no extra index | Table, indexed | JSON, indexed |
|---|---|---|---|---|
| Q1: one line, one month | 0.1 | 58.3 | 0.7 | 0.4 |
| Q2: all lines, one day | 12.2 | 40.8 | 0.1 | 0.2 |
| Q3: monthly totals per line (aggregation) | 136.1 | 308.1 | 130.6 | 313.9 |

## Loading the full data set into pandas (model input)

| Structure | Seconds |
|---|---|
| Relational table | 0.82 |
| JSON documents | 1.09 |

## Storage

| Table | Data | Indexes | Total |
|---|---|---|---|
| ridership | 24 MB | 22 MB | 46 MB |
| ridership_json | 80 MB | 26 MB | 106 MB |

Both structures return identical data: **True**
