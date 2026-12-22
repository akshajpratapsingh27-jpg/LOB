"""Yahoo Finance ingestion and matching-engine execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from time import perf_counter_ns
import json
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np

from . import engine


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V",
    "JNJ", "WMT", "XOM", "UNH", "PG", "HD", "MA", "BAC", "LLY", "COST",
    "AVGO", "PEP", "KO", "ADBE", "CRM", "ORCL", "CSCO", "NFLX", "AMD",
    "INTC", "PFE",
]


@dataclass(frozen=True)
class YahooBar:
    """One Yahoo Finance OHLCV bar."""

    ticker: str
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: int

    def to_event(self) -> "YahooEvent":
        """Convert a bar to a limit-order event."""
        side = engine.SIDE_BID if self.close >= self.open else engine.SIDE_ASK
        event_type = "buy_limit" if side == engine.SIDE_BID else "sell_limit"
        return YahooEvent(
            ticker=self.ticker,
            timestamp=self.timestamp,
            event_type=event_type,
            side=side,
            order_type="limit",
            quantity=max(1, int(self.volume / 1000)),
            limit_price=max(1, int(round(self.close * 100))),
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
        )


@dataclass(frozen=True)
class YahooEvent:
    """Database-ready market event."""

    ticker: str
    timestamp: int
    event_type: str
    side: str
    order_type: str
    quantity: int
    limit_price: int
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class YahooRunSummary:
    """Result of ingestion and matching-engine execution."""

    database_path: str
    run_id: int
    ticker_count: int
    event_count: int
    fill_count: int
    tickers: List[str]
    range: str
    interval: str
    orders_per_second: float
    latency_p50_ns: float
    latency_p99_ns: float


def fetch_yahoo_chart(
    ticker: str,
    range_: str = "7d",
    interval: str = "1m",
    timeout: int = 20,
    retries: int = 3,
) -> List[YahooBar]:
    """Fetch one ticker's chart data from Yahoo Finance."""
    query = urllib.parse.urlencode(
        {
            "range": range_,
            "interval": interval,
            "includePrePost": "false",
            "events": "history",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?{query}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (limit-order-book market-data client)"},
    )

    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _parse_yahoo_chart(ticker, payload)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))

    raise RuntimeError(
        f"Could not fetch Yahoo Finance data for {ticker}: {last_error}"
    ) from last_error


def _parse_yahoo_chart(ticker: str, payload: dict) -> List[YahooBar]:
    """Parse Yahoo chart JSON into OHLCV bars."""
    try:
        result = payload["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Invalid Yahoo chart response for {ticker}") from error

    bars: List[YahooBar] = []
    fields = ("open", "high", "low", "close", "volume")
    for index, timestamp in enumerate(timestamps):
        values = []
        for field in fields:
            values.append(quote.get(field, [None])[index])
        if any(value is None for value in values):
            continue
        open_, high, low, close, volume = values
        bars.append(
            YahooBar(
                ticker=ticker,
                timestamp=int(timestamp),
                open=float(open_),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=int(volume),
            )
        )
    if not bars:
        raise ValueError(f"Yahoo returned no complete bars for {ticker}")
    return bars


def fetch_yahoo_events(
    tickers: List[str],
    range_: str = "7d",
    interval: str = "1m",
    timeout: int = 20,
) -> List[YahooEvent]:
    """Fetch and convert Yahoo bars for multiple tickers."""
    events: List[YahooEvent] = []
    for ticker in tickers:
        bars = fetch_yahoo_chart(ticker, range_, interval, timeout)
        events.extend(bar.to_event() for bar in bars)
        time.sleep(0.1)
    return events


def create_database(database_path: str) -> sqlite3.Connection:
    """Create the SQLite schema and return a connection."""
    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS market_events (
            event_id INTEGER PRIMARY KEY,
            ticker TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            side TEXT NOT NULL,
            order_type TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            limit_price INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'yahoo',
            order_id INTEGER,
            filled INTEGER,
            rest INTEGER,
            status TEXT,
            reason TEXT,
            latency_ns INTEGER,
            UNIQUE(ticker, timestamp)
        );
        CREATE TABLE IF NOT EXISTS execution_runs (
            run_id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            tickers TEXT NOT NULL,
            "range" TEXT NOT NULL,
            interval TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            fill_count INTEGER NOT NULL,
            ticker_count INTEGER NOT NULL,
            min_events INTEGER NOT NULL,
            status TEXT NOT NULL
            ,orders_per_second REAL
            ,latency_p50_ns REAL
            ,latency_p99_ns REAL
            ,total_latency_ns INTEGER
        );
        CREATE TABLE IF NOT EXISTS engine_fills (
            fill_id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            event_id INTEGER NOT NULL,
            aggressor_order_id INTEGER NOT NULL,
            resting_order_id INTEGER NOT NULL,
            price INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            time_index INTEGER NOT NULL,
            aggressor_side TEXT,
            reference_price REAL,
            slippage REAL,
            FOREIGN KEY(run_id) REFERENCES execution_runs(run_id),
            FOREIGN KEY(event_id) REFERENCES market_events(event_id)
        );
        CREATE INDEX IF NOT EXISTS idx_market_events_ticker_time
            ON market_events(ticker, timestamp);
        CREATE INDEX IF NOT EXISTS idx_engine_fills_run
            ON engine_fills(run_id);
        CREATE TABLE IF NOT EXISTS order_book_snapshots (
            run_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL,
            price INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            order_count INTEGER NOT NULL,
            PRIMARY KEY(run_id, ticker, side, price),
            FOREIGN KEY(run_id) REFERENCES execution_runs(run_id)
        );
        CREATE TABLE IF NOT EXISTS top_of_book (
            run_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            best_bid INTEGER,
            best_ask INTEGER,
            bid_quantity INTEGER NOT NULL,
            ask_quantity INTEGER NOT NULL,
            spread INTEGER,
            midprice REAL,
            microprice REAL,
            PRIMARY KEY(run_id, ticker),
            FOREIGN KEY(run_id) REFERENCES execution_runs(run_id)
        );
        CREATE TABLE IF NOT EXISTS monte_carlo_runs (
            run_id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            seed INTEGER NOT NULL,
            runs INTEGER NOT NULL,
            events_per_run INTEGER NOT NULL,
            ticker_mode TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS monte_carlo_results (
            result_id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            iteration INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            fill_count INTEGER NOT NULL,
            volume INTEGER NOT NULL,
            vwap REAL,
            fill_rate REAL NOT NULL,
            final_bid INTEGER,
            final_ask INTEGER,
            spread INTEGER,
            midprice REAL,
            microprice REAL,
            imbalance REAL,
            avg_slippage REAL,
            orders_per_second REAL NOT NULL,
            latency_p50_ns REAL NOT NULL,
            latency_p99_ns REAL NOT NULL,
            accepted_count INTEGER NOT NULL,
            partially_filled_count INTEGER NOT NULL,
            filled_count INTEGER NOT NULL,
            rejected_count INTEGER NOT NULL,
            FOREIGN KEY(run_id) REFERENCES monte_carlo_runs(run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_monte_carlo_results_run
            ON monte_carlo_results(run_id);
            """
        )
        _ensure_columns(
            connection,
            "market_events",
            {
                "status": "TEXT",
                "reason": "TEXT",
                "latency_ns": "INTEGER",
            },
        )
        _ensure_columns(
            connection,
            "execution_runs",
            {
                "orders_per_second": "REAL",
                "latency_p50_ns": "REAL",
                "latency_p99_ns": "REAL",
                "total_latency_ns": "INTEGER",
            },
        )
        _ensure_columns(
            connection,
            "engine_fills",
            {
                "aggressor_side": "TEXT",
                "reference_price": "REAL",
                "slippage": "REAL",
            },
        )
        connection.commit()
        return connection
    except Exception:
        connection.close()
        raise


def _ensure_columns(
    connection: sqlite3.Connection,
    table: str,
    columns: dict[str, str],
) -> None:
    """Add missing columns to an existing SQLite table."""
    existing = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({table})")
    }
    for name, column_type in columns.items():
        if name not in existing:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {name} {column_type}"
            )


def store_events(
    database_path: str,
    events: List[YahooEvent],
    range_: str,
    interval: str,
    min_events: int,
) -> int:
    """Replace the database event table and enforce the minimum event count."""
    _ = range_, interval
    connection = create_database(database_path)
    try:
        with connection:
            connection.execute("DELETE FROM monte_carlo_results")
            connection.execute("DELETE FROM monte_carlo_runs")
            connection.execute("DELETE FROM top_of_book")
            connection.execute("DELETE FROM order_book_snapshots")
            connection.execute("DELETE FROM engine_fills")
            connection.execute("DELETE FROM execution_runs")
            connection.execute("DELETE FROM market_events")
            connection.executemany(
                """
                INSERT INTO market_events (
                    ticker, timestamp, event_type, side, order_type,
                    quantity, limit_price, open, high, low, close, volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        event.ticker,
                        event.timestamp,
                        event.event_type,
                        event.side,
                        event.order_type,
                        event.quantity,
                        event.limit_price,
                        event.open,
                        event.high,
                        event.low,
                        event.close,
                        event.volume,
                    )
                    for event in events
                ],
            )
        event_count = connection.execute(
            "SELECT COUNT(*) FROM market_events"
        ).fetchone()[0]
    finally:
        connection.close()

    if event_count < min_events:
        raise RuntimeError(
            f"Yahoo data contains {event_count} events; "
            f"at least {min_events} are required"
        )
    return event_count


def execute_database(
    database_path: str,
    range_: str,
    interval: str,
    min_events: int,
) -> YahooRunSummary:
    """Execute matching engines over stored Yahoo events."""
    connection = create_database(database_path)
    try:
        event_count = connection.execute(
            "SELECT COUNT(*) FROM market_events"
        ).fetchone()[0]
        ticker_count = connection.execute(
            "SELECT COUNT(DISTINCT ticker) FROM market_events"
        ).fetchone()[0]
        tickers = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT ticker FROM market_events ORDER BY ticker"
            )
        ]
        if event_count < min_events:
            raise RuntimeError(
                f"Database contains {event_count} events; "
                f"at least {min_events} are required"
            )

        cursor = connection.execute(
            """
            SELECT event_id, ticker, timestamp, side, order_type,
                   quantity, limit_price
            FROM market_events
            ORDER BY timestamp, ticker, event_id
            """
        )
        books: dict[str, engine.OrderBook] = {}
        fill_rows = []
        event_updates = []
        latencies = []
        run_started = perf_counter_ns()
        for row in cursor:
            event_id, ticker, timestamp, side, order_type, quantity, limit_price = row
            book = books.setdefault(ticker, engine.OrderBook())
            order = engine.Order(
                order_id=0,
                seq=timestamp,
                side=side,
                order_type=order_type,
                quantity=quantity,
                limit_price=limit_price,
            )
            started = perf_counter_ns()
            fills = book.insert_order(order)
            latency_ns = perf_counter_ns() - started
            latencies.append(latency_ns)
            event_updates.append(
                (
                    order.order_id,
                    order.filled,
                    int(order.rest),
                    order.status,
                    order.rejection_reason,
                    latency_ns,
                    event_id,
                )
            )
            fill_rows.extend(
                (
                    ticker,
                    event_id,
                    fill.aggressor_order_id,
                    fill.resting_order_id,
                    fill.price,
                    fill.quantity,
                    fill.time_index,
                    fill.aggressor_side,
                    fill.reference_price,
                    fill.slippage,
                )
                for fill in fills
            )

        total_latency_ns = perf_counter_ns() - run_started
        orders_per_second = (
            event_count / (total_latency_ns / 1_000_000_000)
            if total_latency_ns > 0
            else 0.0
        )
        latency_p50_ns = float(np.percentile(latencies, 50)) if latencies else 0.0
        latency_p99_ns = float(np.percentile(latencies, 99)) if latencies else 0.0

        created_at = datetime.now(timezone.utc).isoformat()
        with connection:
            connection.executemany(
                """
                UPDATE market_events
                SET order_id = ?, filled = ?, rest = ?, status = ?,
                    reason = ?, latency_ns = ?
                WHERE event_id = ?
                """,
                event_updates,
            )
            cursor = connection.execute(
                """
                INSERT INTO execution_runs (
                    created_at, tickers, "range", interval, event_count,
                    fill_count, ticker_count, min_events, status,
                    orders_per_second, latency_p50_ns, latency_p99_ns,
                    total_latency_ns
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?
                )
                """,
                (
                    created_at,
                    ",".join(tickers),
                    range_,
                    interval,
                    event_count,
                    len(fill_rows),
                    ticker_count,
                    min_events,
                    orders_per_second,
                    latency_p50_ns,
                    latency_p99_ns,
                    total_latency_ns,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Could not create execution run")
            run_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO engine_fills (
                    run_id, ticker, event_id, aggressor_order_id,
                    resting_order_id, price, quantity, time_index,
                    aggressor_side, reference_price, slippage
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (run_id, *fill_row)
                    for fill_row in fill_rows
                ],
            )
            book_rows = []
            top_rows = []
            for ticker, book in books.items():
                order_book = book.order_book(levels=10)
                for side, levels in (
                    ("bid", order_book["bids"]),
                    ("ask", order_book["asks"]),
                ):
                    book_rows.extend(
                        (
                            run_id,
                            ticker,
                            side,
                            level["price"],
                            level["quantity"],
                            level["order_count"],
                        )
                        for level in levels
                    )
                top = book.top_of_book()
                top_rows.append(
                    (
                        run_id,
                        ticker,
                        top["best_bid"],
                        top["best_ask"],
                        top["bid_quantity"],
                        top["ask_quantity"],
                        top["spread"],
                        top["midprice"],
                        top["microprice"],
                    )
                )
            connection.executemany(
                """
                INSERT INTO order_book_snapshots (
                    run_id, ticker, side, price, quantity, order_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                book_rows,
            )
            connection.executemany(
                """
                INSERT INTO top_of_book (
                    run_id, ticker, best_bid, best_ask, bid_quantity,
                    ask_quantity, spread, midprice, microprice
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                top_rows,
            )
    finally:
        connection.close()

    return YahooRunSummary(
        database_path=database_path,
        run_id=run_id,
        ticker_count=ticker_count,
        event_count=event_count,
        fill_count=len(fill_rows),
        tickers=tickers,
        range=range_,
        interval=interval,
        orders_per_second=orders_per_second,
        latency_p50_ns=latency_p50_ns,
        latency_p99_ns=latency_p99_ns,
    )


def run_yahoo_database(
    database_path: str,
    tickers: List[str],
    range_: str = "7d",
    interval: str = "1m",
    min_events: int = 50000,
    timeout: int = 20,
) -> YahooRunSummary:
    """Fetch Yahoo data, store it, and execute matching engines."""
    normalized = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
    if not normalized:
        raise ValueError("At least one ticker is required")
    events = fetch_yahoo_events(normalized, range_, interval, timeout)
    store_events(database_path, events, range_, interval, min_events)
    return execute_database(database_path, range_, interval, min_events)
