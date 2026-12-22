"""Tests for requested console and file report surfaces."""

from __future__ import annotations

import tempfile
from pathlib import Path

from limit_order_book import report, runner


def test_synthetic_report_files_are_written():
    config = runner.SimulationConfig(n_events=25, seed=42)
    result = runner.SimulationRunner(config).run()

    with tempfile.TemporaryDirectory() as directory:
        output_dir = Path(directory)
        report.write_synthetic_outputs(result, output_dir)

        assert (output_dir / "order_book.csv").exists()
        assert (output_dir / "top_of_book.csv").exists()
        assert (output_dir / "trade_tape.csv").exists()
        assert (output_dir / "order_events.csv").exists()
        assert (output_dir / "market_metrics.csv").exists()
        assert (output_dir / "performance.json").exists()


def test_engine_snapshot_contains_requested_book_fields():
    config = runner.SimulationConfig(n_events=25, seed=42)
    result = runner.SimulationRunner(config).run()
    state = result.final_book_state or {}

    assert "order_book" in state
    assert "top_of_book" in state
    assert set(state["top_of_book"]) >= {
        "best_bid",
        "best_ask",
        "bid_quantity",
        "ask_quantity",
        "spread",
        "midprice",
        "microprice",
    }
