"""Tests for database-calibrated Monte Carlo simulation."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from limit_order_book import monte_carlo, yahoo


def test_monte_carlo_runs_from_database():
    events = [
        yahoo.YahooEvent(
            ticker="AAPL",
            timestamp=index,
            event_type="buy_limit" if index % 2 == 0 else "sell_limit",
            side=yahoo.engine.SIDE_BID
            if index % 2 == 0
            else yahoo.engine.SIDE_ASK,
            order_type="limit",
            quantity=10,
            limit_price=10000 + (index % 3),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=10000,
        )
        for index in range(1, 21)
    ]

    with tempfile.TemporaryDirectory() as directory:
        database_path = str(Path(directory) / "market.db")
        yahoo.store_events(
            database_path,
            events,
            range_="7d",
            interval="1m",
            min_events=20,
        )
        summary = monte_carlo.run_monte_carlo_database(
            database_path,
            runs=3,
            events_per_run=10,
            seed=42,
            ticker="AAPL",
        )

        assert summary.runs == 3
        assert len(summary.results) == 3
        assert all(result.ticker == "AAPL" for result in summary.results)
        assert all(result.event_count == 10 for result in summary.results)
        assert summary.aggregate()["fill_count"]["mean"] >= 0

        with tempfile.TemporaryDirectory() as output_directory:
            monte_carlo.write_monte_carlo_outputs(
                summary,
                Path(output_directory),
            )
            output_dir = Path(output_directory)
            assert (output_dir / "monte_carlo_results.csv").exists()
            assert (output_dir / "monte_carlo_summary.csv").exists()
            assert (output_dir / "monte_carlo_summary.json").exists()
            assert (output_dir / "monte_carlo_distribution.png").exists()

        connection = sqlite3.connect(database_path)
        try:
            assert connection.execute(
                "SELECT COUNT(*) FROM monte_carlo_runs"
            ).fetchone()[0] == 1
            assert connection.execute(
                "SELECT COUNT(*) FROM monte_carlo_results"
            ).fetchone()[0] == 3
        finally:
            connection.close()


def test_all_mode_runs_each_ticker_independently():
    events = []
    for ticker in ("AAPL", "MSFT"):
        events.extend(
            yahoo.YahooEvent(
                ticker=ticker,
                timestamp=index,
                event_type="buy_limit" if index % 2 == 0 else "sell_limit",
                side=yahoo.engine.SIDE_BID
                if index % 2 == 0
                else yahoo.engine.SIDE_ASK,
                order_type="limit",
                quantity=10,
                limit_price=10000 + (index % 3),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=10000,
            )
            for index in range(1, 11)
        )

    with tempfile.TemporaryDirectory() as directory:
        database_path = str(Path(directory) / "market.db")
        yahoo.store_events(
            database_path,
            events,
            range_="7d",
            interval="1m",
            min_events=20,
        )
        summary = monte_carlo.run_monte_carlo_database(
            database_path,
            runs=3,
            events_per_run=5,
            seed=42,
            ticker="ALL",
        )

        assert len(summary.results) == 6
        assert {
            result.ticker
            for result in summary.results
        } == {"AAPL", "MSFT"}
        assert all(
            sum(result.ticker == ticker for result in summary.results) == 3
            for ticker in ("AAPL", "MSFT")
        )
        assert set(summary.aggregate_by_ticker()) == {"AAPL", "MSFT"}
