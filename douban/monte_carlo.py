"""Database-calibrated bootstrap Monte Carlo simulation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import engine, yahoo


@dataclass(frozen=True)
class MonteCarloRunResult:
    """Metrics from one Monte Carlo run."""

    iteration: int
    ticker: str
    event_count: int
    fill_count: int
    volume: int
    vwap: Optional[float]
    fill_rate: float
    final_bid: Optional[int]
    final_ask: Optional[int]
    spread: Optional[int]
    midprice: Optional[float]
    microprice: Optional[float]
    imbalance: Optional[float]
    avg_slippage: Optional[float]
    orders_per_second: float
    latency_p50_ns: float
    latency_p99_ns: float
    accepted_count: int
    partially_filled_count: int
    filled_count: int
    rejected_count: int


@dataclass(frozen=True)
class MonteCarloSummary:
    """Summary of a Monte Carlo run set."""

    database_path: str
    run_id: int
    seed: int
    runs: int
    events_per_run: int
    ticker_mode: str
    results: List[MonteCarloRunResult]

    def aggregate(self) -> Dict[str, Dict[str, float]]:
        """Aggregate each numeric metric across Monte Carlo runs."""
        metric_names = [
            "fill_count",
            "volume",
            "vwap",
            "fill_rate",
            "spread",
            "midprice",
            "microprice",
            "imbalance",
            "avg_slippage",
            "orders_per_second",
            "latency_p50_ns",
            "latency_p99_ns",
        ]
        aggregate: Dict[str, Dict[str, float]] = {}
        for metric_name in metric_names:
            values = [
                float(getattr(result, metric_name))
                for result in self.results
                if getattr(result, metric_name) is not None
            ]
            if not values:
                continue
            array = np.asarray(values, dtype=float)
            aggregate[metric_name] = {
                "mean": float(np.mean(array)),
                "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
                "min": float(np.min(array)),
                "max": float(np.max(array)),
            }
        return aggregate

    def aggregate_by_ticker(
        self,
    ) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Aggregate metrics independently for each ticker."""
        grouped: Dict[str, Dict[str, Dict[str, float]]] = {}
        ticker_names = sorted({result.ticker for result in self.results})
        for ticker_name in ticker_names:
            ticker_results = [
                result
                for result in self.results
                if result.ticker == ticker_name
            ]
            ticker_summary = MonteCarloSummary(
                database_path=self.database_path,
                run_id=self.run_id,
                seed=self.seed,
                runs=len(ticker_results),
                events_per_run=self.events_per_run,
                ticker_mode=ticker_name,
                results=ticker_results,
            )
            grouped[ticker_name] = ticker_summary.aggregate()
        return grouped


def load_empirical_events(
    database_path: str,
    ticker: str = "ALL",
) -> Dict[str, List[tuple]]:
    """Load database events grouped by ticker."""
    connection = yahoo.create_database(database_path)
    try:
        query = """
            SELECT event_id, ticker, timestamp, side, order_type,
                   quantity, limit_price
            FROM market_events
        """
        params: tuple = ()
        if ticker != "ALL":
            query += " WHERE ticker = ?"
            params = (ticker.upper(),)
        query += " ORDER BY ticker, timestamp, event_id"
        rows = connection.execute(query, params).fetchall()
    finally:
        connection.close()

    if not rows:
        raise RuntimeError(
            f"No market events found for ticker {ticker!r} in {database_path}"
        )

    grouped: Dict[str, List[tuple]] = {}
    for row in rows:
        grouped.setdefault(row[1], []).append(row)
    return grouped


def _execute_sampled_events(
    event_rows: List[tuple],
    event_count: int,
    rng: np.random.Generator,
) -> tuple[MonteCarloRunResult, List[dict]]:
    """Execute one bootstrap sample through a fresh order book."""
    book = engine.OrderBook()
    ticker = event_rows[0][1]
    fills: List[dict] = []
    statuses = {
        "accepted": 0,
        "partially_filled": 0,
        "filled": 0,
        "rejected": 0,
    }
    latencies = []
    total_quantity = 0
    run_started = perf_counter_ns()

    sampled_indices = rng.integers(0, len(event_rows), size=event_count)
    for index in sampled_indices:
        row = event_rows[int(index)]
        _, ticker, timestamp, side, order_type, quantity, limit_price = row
        total_quantity += int(quantity)
        order = engine.Order(
            order_id=0,
            seq=int(timestamp),
            side=side,
            order_type=order_type,
            quantity=int(quantity),
            limit_price=int(limit_price),
        )
        started = perf_counter_ns()
        order_fills = book.insert_order(order)
        latencies.append(perf_counter_ns() - started)
        statuses[order.status] = statuses.get(order.status, 0) + 1
        fills.extend(
            {
                "aggressor_order_id": fill.aggressor_order_id,
                "resting_order_id": fill.resting_order_id,
                "aggressor_side": fill.aggressor_side,
                "price": fill.price,
                "quantity": fill.quantity,
                "time_index": fill.time_index,
                "reference_price": fill.reference_price,
                "slippage": fill.slippage,
            }
            for fill in order_fills
        )

    elapsed_ns = perf_counter_ns() - run_started
    top = book.top_of_book()
    volume = sum(fill["quantity"] for fill in fills)
    vwap = (
        sum(fill["price"] * fill["quantity"] for fill in fills) / volume
        if volume > 0
        else None
    )
    fill_rate = volume / total_quantity if total_quantity > 0 else 0.0
    slippage_values = [
        float(fill["slippage"])
        for fill in fills
        if fill["slippage"] is not None
    ]
    bid_value = top["bid_quantity"]
    ask_value = top["ask_quantity"]
    bid_quantity = int(bid_value) if bid_value is not None else 0
    ask_quantity = int(ask_value) if ask_value is not None else 0
    total_depth = bid_quantity + ask_quantity
    imbalance = (
        (bid_quantity - ask_quantity) / total_depth
        if total_depth > 0
        else None
    )
    result = MonteCarloRunResult(
        iteration=0,
        ticker=ticker,
        event_count=event_count,
        fill_count=len(fills),
        volume=volume,
        vwap=vwap,
        fill_rate=fill_rate,
        final_bid=(
            int(top["best_bid"]) if top["best_bid"] is not None else None
        ),
        final_ask=(
            int(top["best_ask"]) if top["best_ask"] is not None else None
        ),
        spread=int(top["spread"]) if top["spread"] is not None else None,
        midprice=top["midprice"],
        microprice=top["microprice"],
        imbalance=imbalance,
        avg_slippage=(
            float(np.mean(slippage_values)) if slippage_values else None
        ),
        orders_per_second=(
            event_count / (elapsed_ns / 1_000_000_000)
            if elapsed_ns > 0
            else 0.0
        ),
        latency_p50_ns=float(np.percentile(latencies, 50)) if latencies else 0.0,
        latency_p99_ns=float(np.percentile(latencies, 99)) if latencies else 0.0,
        accepted_count=statuses["accepted"],
        partially_filled_count=statuses["partially_filled"],
        filled_count=statuses["filled"],
        rejected_count=statuses["rejected"],
    )
    return result, fills


def run_monte_carlo_database(
    database_path: str,
    runs: int = 100,
    events_per_run: int = 2500,
    seed: int = 42,
    ticker: str = "ALL",
) -> MonteCarloSummary:
    """Run bootstrap Monte Carlo simulations from database events."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if events_per_run < 1:
        raise ValueError("events_per_run must be at least 1")

    grouped = load_empirical_events(database_path, ticker)
    ticker_names = sorted(grouped)
    rng = np.random.default_rng(seed)
    results: List[MonteCarloRunResult] = []

    selected_tickers = (
        ticker_names if ticker.upper() == "ALL" else [ticker.upper()]
    )
    for selected_ticker in selected_tickers:
        for iteration in range(runs):
            result, _ = _execute_sampled_events(
                grouped[selected_ticker],
                events_per_run,
                rng,
            )
            results.append(
                MonteCarloRunResult(
                    iteration=iteration,
                    ticker=result.ticker,
                    event_count=result.event_count,
                    fill_count=result.fill_count,
                    volume=result.volume,
                    vwap=result.vwap,
                    fill_rate=result.fill_rate,
                    final_bid=result.final_bid,
                    final_ask=result.final_ask,
                    spread=result.spread,
                    midprice=result.midprice,
                    microprice=result.microprice,
                    imbalance=result.imbalance,
                    avg_slippage=result.avg_slippage,
                    orders_per_second=result.orders_per_second,
                    latency_p50_ns=result.latency_p50_ns,
                    latency_p99_ns=result.latency_p99_ns,
                    accepted_count=result.accepted_count,
                    partially_filled_count=result.partially_filled_count,
                    filled_count=result.filled_count,
                    rejected_count=result.rejected_count,
                )
            )

    summary = MonteCarloSummary(
        database_path=database_path,
        run_id=0,
        seed=seed,
        runs=runs,
        events_per_run=events_per_run,
        ticker_mode=ticker.upper(),
        results=results,
    )
    summary = _store_summary(summary)
    return summary


def _store_summary(summary: MonteCarloSummary) -> MonteCarloSummary:
    """Store Monte Carlo metadata and run results in SQLite."""
    connection = yahoo.create_database(summary.database_path)
    try:
        created_at = datetime.now(timezone.utc).isoformat()
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO monte_carlo_runs (
                    created_at, seed, runs, events_per_run, ticker_mode, status
                ) VALUES (?, ?, ?, ?, ?, 'completed')
                """,
                (
                    created_at,
                    summary.seed,
                    summary.runs,
                    summary.events_per_run,
                    summary.ticker_mode,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Could not create Monte Carlo run")
            run_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO monte_carlo_results (
                    run_id, iteration, ticker, event_count, fill_count,
                    volume, vwap, fill_rate, final_bid, final_ask, spread,
                    midprice, microprice, imbalance, avg_slippage,
                    orders_per_second, latency_p50_ns, latency_p99_ns,
                    accepted_count, partially_filled_count, filled_count,
                    rejected_count
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    (
                        run_id,
                        result.iteration,
                        result.ticker,
                        result.event_count,
                        result.fill_count,
                        result.volume,
                        result.vwap,
                        result.fill_rate,
                        result.final_bid,
                        result.final_ask,
                        result.spread,
                        result.midprice,
                        result.microprice,
                        result.imbalance,
                        result.avg_slippage,
                        result.orders_per_second,
                        result.latency_p50_ns,
                        result.latency_p99_ns,
                        result.accepted_count,
                        result.partially_filled_count,
                        result.filled_count,
                        result.rejected_count,
                    )
                    for result in summary.results
                ],
            )
    finally:
        connection.close()

    return MonteCarloSummary(
        database_path=summary.database_path,
        run_id=run_id,
        seed=summary.seed,
        runs=summary.runs,
        events_per_run=summary.events_per_run,
        ticker_mode=summary.ticker_mode,
        results=summary.results,
    )


def write_monte_carlo_outputs(
    summary: MonteCarloSummary,
    output_dir: Path,
) -> None:
    """Write Monte Carlo results, aggregate statistics, and chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result_rows = [
        {
            "iteration": result.iteration,
            "ticker": result.ticker,
            "event_count": result.event_count,
            "fill_count": result.fill_count,
            "volume": result.volume,
            "vwap": result.vwap,
            "fill_rate": result.fill_rate,
            "final_bid": result.final_bid,
            "final_ask": result.final_ask,
            "spread": result.spread,
            "midprice": result.midprice,
            "microprice": result.microprice,
            "imbalance": result.imbalance,
            "avg_slippage": result.avg_slippage,
            "orders_per_second": result.orders_per_second,
            "latency_p50_ns": result.latency_p50_ns,
            "latency_p99_ns": result.latency_p99_ns,
            "accepted_count": result.accepted_count,
            "partially_filled_count": result.partially_filled_count,
            "filled_count": result.filled_count,
            "rejected_count": result.rejected_count,
        }
        for result in summary.results
    ]
    results_df = pd.DataFrame(result_rows)
    results_df.to_csv(output_dir / "monte_carlo_results.csv", index=False)

    aggregate_by_ticker = summary.aggregate_by_ticker()
    aggregate_rows = [
        {"ticker": ticker_name, "metric": metric, **statistics}
        for ticker_name, metrics in aggregate_by_ticker.items()
        for metric, statistics in metrics.items()
    ]
    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_df.to_csv(output_dir / "monte_carlo_summary.csv", index=False)

    payload = {
        "database": summary.database_path,
        "run_id": summary.run_id,
        "seed": summary.seed,
        "runs": summary.runs,
        "events_per_run": summary.events_per_run,
        "ticker_mode": summary.ticker_mode,
        "aggregate_by_ticker": aggregate_by_ticker,
    }
    with open(
        output_dir / "monte_carlo_summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        import json

        json.dump(payload, handle, indent=2)

    ticker_names = sorted(results_df["ticker"].unique())
    columns = 5 if len(ticker_names) > 1 else 1
    rows = (len(ticker_names) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 3 * rows),
        squeeze=False,
    )
    axes_flat = axes.flatten()
    for axis, ticker_name in zip(axes_flat, ticker_names):
        ticker_values = results_df[
            results_df["ticker"] == ticker_name
        ]
        axis.hist(
            ticker_values["vwap"].dropna(),
            bins=min(20, summary.runs),
            color="tab:blue",
        )
        axis.set_title(ticker_name)
        axis.set_xlabel("VWAP (ticks)")
        axis.set_ylabel("Runs")
    for axis in axes_flat[len(ticker_names):]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(
        output_dir / "monte_carlo_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)
