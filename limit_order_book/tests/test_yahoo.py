"""Tests for Yahoo Finance ingestion and database execution."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from limit_order_book import report, yahoo


def test_yahoo_bar_converts_to_limit_event():
    bar = yahoo.YahooBar(
        ticker="AAPL",
        timestamp=1,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.50,
        volume=2500,
    )

    event = bar.to_event()

    assert event.event_type == "buy_limit"
    assert event.side == yahoo.engine.SIDE_BID
    assert event.quantity == 2
    assert event.limit_price == 10050


def test_parse_yahoo_chart_skips_incomplete_bars():
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1, 2],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, None],
                                "high": [101.0, 102.0],
                                "low": [99.0, 98.0],
                                "close": [100.5, 101.0],
                                "volume": [2500, 3000],
                            }
                        ]
                    },
                }
            ]
        }
    }

    bars = yahoo._parse_yahoo_chart("AAPL", payload)

    assert len(bars) == 1
    assert bars[0].timestamp == 1


def test_store_and_execute_database():
    events = [
        yahoo.YahooEvent(
            ticker="AAPL",
            timestamp=1,
            event_type="buy_limit",
            side=yahoo.engine.SIDE_BID,
            order_type="limit",
            quantity=10,
            limit_price=10000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=10000,
        ),
        yahoo.YahooEvent(
            ticker="AAPL",
            timestamp=2,
            event_type="sell_limit",
            side=yahoo.engine.SIDE_ASK,
            order_type="limit",
            quantity=5,
            limit_price=10000,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=5000,
        ),
    ]

    with tempfile.TemporaryDirectory() as directory:
        database_path = str(Path(directory) / "market.db")
        count = yahoo.store_events(
            database_path,
            events,
            range_="7d",
            interval="1m",
            min_events=2,
        )
        summary = yahoo.execute_database(
            database_path,
            range_="7d",
            interval="1m",
            min_events=2,
        )

        assert count == 2
        assert summary.event_count == 2
        assert summary.fill_count == 1

        connection = sqlite3.connect(database_path)
        try:
            stored = connection.execute(
                """
                SELECT order_id, filled, rest, status, reason, latency_ns
                FROM market_events
                ORDER BY timestamp
                """
            ).fetchall()
            assert stored[0][0:3] == (1, 0, 1)
            assert stored[0][3] == "accepted"
            assert stored[1][0:3] == (2, 5, 0)
            assert stored[1][3] == "filled"
            assert all(row[5] >= 0 for row in stored)
        finally:
            connection.close()

        with tempfile.TemporaryDirectory() as output_directory:
            report.write_yahoo_outputs(
                summary,
                Path(output_directory),
            )
            output_dir = Path(output_directory)
            assert (output_dir / "order_book.csv").exists()
            assert (output_dir / "top_of_book.csv").exists()
            assert (output_dir / "trade_tape.csv").exists()
            assert (output_dir / "order_events.csv").exists()
            assert (output_dir / "market_metrics.csv").exists()
            assert (output_dir / "performance.json").exists()
