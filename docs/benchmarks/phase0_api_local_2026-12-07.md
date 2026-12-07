# Phase 0 API Local SQLite Benchmark - 2026-12-07

Local B1 evidence only. Private-host measurement remains separate (#76).

Run from the repository root with a new temporary database:

```bash
env -u DEBUG backend/venv/bin/python tools/phase0_api_benchmark.py \
  --database "/tmp/phase0-api-benchmark-20261207-$$.sqlite3" \
  --seed-representative --end-date 2026-10-30 --days 30 \
  --themes 4 --stories-per-theme 6 --other-stories 6 \
  --requests 200 --warmup 10
```

- Recorded at 2026-12-07T21:44:12Z using in-process FastAPI TestClient and the
  isolated Phase 0 profile; macOS 26.7.4, Apple arm64, 10 logical CPUs, Python
  3.13.12, SQLite 3.50.4.
- Synthetic SQLite data: 6.55 MiB, 5 tickers, 30 trading days, 4,500 raw
  items, 4,500 stories, 600 themes across 150 theme sets, 20 current
  summaries, and 320 run logs. No live providers were called.
- Seven untimed preflight requests verified the workload. All 30 warmups and
  600 timed responses matched it. Response validation was outside the timer.

| Endpoint | p50 | p95 | Max |
|---|---:|---:|---:|
| `GET /api/v1/tickers` | 28.429 ms | 46.129 ms | 139.757 ms |
| `GET /api/v1/tickers/{ticker}/themes` | 20.114 ms | 24.245 ms | 42.243 ms |
| `GET /api/v1/meta/status` | 2.659 ms | 2.771 ms | 2.994 ms |

All three groups passed the p95 target of less than 300 ms.
