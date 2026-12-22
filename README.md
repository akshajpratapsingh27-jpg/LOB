# Limit Order Book

`limit_order_book` is a Python research simulator for a continuous double auction.

It supports three execution modes:

- Synthetic seeded order flow
- Real Yahoo Finance 1-minute OHLCV bars
- Database-calibrated bootstrap Monte Carlo simulations

Yahoo mode stores market events in SQLite and executes the matching engine
against each ticker in a separate order book.

> This is a research simulator, not a trading system or a source of expected profit.

## Requirements

- Python 3.10 or newer
- NumPy
- pandas
- Matplotlib
- SciPy
- pytest and Hypothesis for tests

Install:

```powershell
python -m pip install -r requirements.txt
```

## Quick Start

### Synthetic simulation

```powershell
python -m limit_order_book.cli --events 500 --seed 42 --output sim_output
```

This creates synthetic events, runs the matching engine, and writes metrics,
trades, events, book state, and plots to `sim_output/`.

### Yahoo Finance simulation

```powershell
python -m limit_order_book.cli --source yahoo --output yahoo_sim --database yahoo_sim/market_events.db
```

This:

1. Downloads 1-minute OHLCV bars from Yahoo Finance.
2. Converts bars to limit-order events.
3. Stores events in SQLite.
4. Runs an independent order book for every ticker.
5. Stores engine fills and execution metadata in SQLite.
6. Writes `yahoo_summary.json` to `yahoo_sim/`.

The default configuration uses 30 tickers, the latest 7-day range, and a
minimum database size of 50,000 events.

### Monte Carlo simulation

Run 100 bootstrap simulations per ticker from the existing Yahoo database:

```powershell
python -m limit_order_book.cli --source monte_carlo --database yahoo_sim/market_events.db --output yahoo_sim --mc-runs 100 --mc-events 2500 --mc-ticker ALL --mc-seed 42
```

This:

1. Loads historical Yahoo-derived events from SQLite.
2. Samples event rows with replacement.
3. Executes each sampled sequence through a fresh matching engine.
4. Stores per-run and aggregate statistics.
5. Writes result CSVs, summary JSON/CSV, and a distribution chart.

`--mc-ticker ALL` runs 100 independent simulations for every ticker. This
keeps each ticker's VWAP and price-scale distribution separate. Use
`--mc-ticker AAPL` to run 100 simulations for only one ticker.

## Yahoo Event Mapping

Each complete Yahoo bar becomes one event:

| Yahoo value | Engine field |
|---|---|
| `close >= open` | Buy limit |
| `close < open` | Sell limit |
| `close * 100` | Integer limit price |
| `volume / 1000` | Quantity, minimum 1 |
| Yahoo timestamp | Event timestamp |

The original OHLCV values are retained in the SQLite database.

## SQLite Database

The default database path is `market_events.db`.

Tables:

- `market_events` — Yahoo OHLCV data and derived order fields
- `execution_runs` — run metadata and event/fill counts
- `engine_fills` — matching-engine fill records

Useful queries:

```powershell
python -c "import sqlite3; c=sqlite3.connect('yahoo_sim/market_events.db'); print(c.execute('select count(*) from market_events').fetchone()); print(c.execute('select count(*) from engine_fills').fetchone()); c.close()"
```

```sql
SELECT ticker, COUNT(*) AS events
FROM market_events
GROUP BY ticker
ORDER BY ticker;
```

```sql
SELECT *
FROM engine_fills
ORDER BY fill_id
LIMIT 20;
```

## CLI Options

| Option | Default | Purpose |
|---|---:|---|
| `--source` | `synthetic` | `synthetic`, `yahoo`, or `monte_carlo` |
| `--events` | `500` | Synthetic event count |
| `--seed` | `42` | Synthetic random seed |
| `--output` | `sim_output` | Output directory |
| `--tickers` | 30 symbols | Comma-separated Yahoo tickers |
| `--range` | `7d` | Yahoo chart range |
| `--interval` | `1m` | Yahoo chart interval |
| `--database` | `market_events.db` | SQLite database path |
| `--min-events` | `50000` | Required Yahoo event count |
| `--mc-runs` | `100` | Monte Carlo run count |
| `--mc-events` | `2500` | Bootstrap events per Monte Carlo run |
| `--mc-ticker` | `ALL` | Monte Carlo ticker (`ALL` or one ticker) |
| `--mc-seed` | `42` | Monte Carlo random seed |
| `--size-dist` | `geometric` | Synthetic size distribution |
| `--offset-dist` | `uniform` | Synthetic limit-offset distribution |
| `--offset-param` | `1` | Synthetic offset parameter |
| `--reference-price` | `None` | Synthetic reference price |
| `--p-buy-limit` | `0.2` | Synthetic buy-limit probability |
| `--p-sell-limit` | `0.2` | Synthetic sell-limit probability |
| `--p-buy-market` | `0.2` | Synthetic buy-market probability |
| `--p-sell-market` | `0.2` | Synthetic sell-market probability |
| `--p-cancel` | `0.2` | Synthetic cancellation probability |

Custom Yahoo tickers:

```powershell
python -m limit_order_book.cli --source yahoo --tickers AAPL,MSFT,NVDA --database custom.db --output custom_yahoo
```

When custom tickers produce fewer than `--min-events`, the command fails
instead of executing an incomplete database.

## Project Structure

```text
limit_order_book/
├── __init__.py
├── engine.py       # Order book and price-time matching
├── order_flow.py   # Synthetic stochastic event generator
├── runner.py       # Synthetic simulation runner
├── yahoo.py        # Yahoo ingestion, SQLite, and engine execution
├── monte_carlo.py  # Database-calibrated bootstrap Monte Carlo
├── report.py       # Console and file report generation
├── metrics.py      # Market metrics
├── plotter.py      # Matplotlib plots
├── cli.py          # Command-line interface
└── tests/
    ├── test_engine.py
    ├── test_property.py
    ├── test_report.py
    ├── test_monte_carlo.py
    └── test_yahoo.py
```

## Matching Engine

The engine uses:

- Price levels stored by ticker-side-price
- Min-heaps for best-price lookup
- Deques for FIFO order priority
- Active-order lookup by order ID

Matching rules:

- Limit buy: match asks at or below the limit price
- Limit sell: match bids at or above the limit price
- Market order: consume the best opposite quote
- Partial fills are supported
- Market remainder is canceled
- Limit remainder rests only when it does not cross

## Synthetic Outputs

`sim_output/` contains:

```text
metrics.csv
trades.csv
events.csv
book_state.json
order_book.csv
top_of_book.csv
trade_tape.csv
order_events.csv
market_metrics.csv
performance.json
midprice.png
spread.png
depth.png
imbalance.png
cumulative_volume.png
market_chart.png
```

The console also prints:

- Bid/ask levels with quantity and order count
- Best bid, best ask, spread, midprice, and microprice
- Recent trade tape
- Order lifecycle statuses
- Volume, VWAP, imbalance, microprice, and slippage
- Orders/sec (Python, engine call only) and latency p50/p99

## Yahoo Outputs

The Yahoo command writes:

```text
yahoo_sim/
├── yahoo_summary.json
├── order_book.csv
├── top_of_book.csv
├── trade_tape.csv
├── order_events.csv
├── market_metrics.csv
├── performance.json
├── price_chart.png
└── depth_chart.png

yahoo_sim/market_events.db
```

`yahoo_summary.json` contains the database path, run ID, ticker count,
event count, fill count, range, and interval.

The database also stores:

- `market_events.status`, `reason`, and `latency_ns`
- `execution_runs.orders_per_second`, `latency_p50_ns`,
  `latency_p99_ns`, and `total_latency_ns`
- `engine_fills.aggressor_side`, `reference_price`, and `slippage`
- `order_book_snapshots`
- `top_of_book`

Monte Carlo tables:

- `monte_carlo_runs` — run configuration and creation metadata
- `monte_carlo_results` — metrics from every Monte Carlo run

The Monte Carlo output folder contains:

```text
yahoo_sim/
├── monte_carlo_results.csv
├── monte_carlo_summary.csv
├── monte_carlo_summary.json
└── monte_carlo_distribution.png
```

Per-run metrics include fill count, volume, VWAP, fill rate, spread,
midprice, microprice, imbalance, average slippage, throughput
(Python, engine call only), and latency
p50/p99.

Aggregate output is grouped by ticker. It includes mean, standard deviation,
minimum, and maximum for each numeric metric. The distribution chart uses
one VWAP histogram per ticker, so different ticker price scales are never
mixed into one histogram.

## Tests

```powershell
python -m pytest -q
```

Tests cover:

- Price-time priority
- Partial fills
- Cancellation
- Book invariants
- Deterministic synthetic runs
- Hypothesis property checks
- Yahoo bar parsing
- SQLite storage
- Yahoo database execution
- Database-calibrated Monte Carlo simulation

## Limitations

- Yahoo data is public historical OHLCV data, not an order book.
- One bar becomes one synthetic limit-order event.
- Monte Carlo bootstraps existing Yahoo-derived events with replacement.
- It is historically calibrated, not a replay of real exchange order flow.
- Yahoo may limit or reject requests; the CLI retries failed ticker requests.
- Yahoo's 1-minute range is limited, so the default 50,000-event threshold
  depends on ticker availability.
- The engine has no latency, fees, hidden orders, iceberg orders, or
  self-trade prevention.
- Results are for research and education only.
