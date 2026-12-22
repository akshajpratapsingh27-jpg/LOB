"""Command-line entry point for the simulator."""

from __future__ import annotations

import argparse
import json
import pathlib
import traceback

import numpy as np
import pandas as pd

from . import metrics, monte_carlo, plotter, report, runner, yahoo


def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Continuous double auction research simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--events", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="sim_output")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--source",
        choices=["synthetic", "yahoo", "monte_carlo"],
        default="synthetic",
        help="Event source: synthetic stochastic flow or Yahoo Finance",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(yahoo.DEFAULT_TICKERS),
        help="Comma-separated Yahoo ticker symbols",
    )
    parser.add_argument("--range", dest="range_", type=str, default="7d")
    parser.add_argument("--interval", type=str, default="1m")
    parser.add_argument("--database", type=str, default="market_events.db")
    parser.add_argument("--min-events", type=int, default=50000)
    parser.add_argument("--mc-runs", type=int, default=100)
    parser.add_argument("--mc-events", type=int, default=2500)
    parser.add_argument("--mc-ticker", type=str, default="ALL")
    parser.add_argument("--mc-seed", type=int, default=42)
    parser.add_argument("--reference-price", type=int, default=None)
    parser.add_argument(
        "--size-dist",
        choices=["geometric", "uniform", "constant"],
        default="geometric",
    )
    parser.add_argument("--size-param", type=float, default=1.0)
    parser.add_argument(
        "--offset-dist",
        choices=["uniform", "geometric", "constant"],
        default="uniform",
    )
    parser.add_argument("--offset-param", type=int, default=1)
    parser.add_argument("--p-buy-limit", type=float, default=0.2)
    parser.add_argument("--p-sell-limit", type=float, default=0.2)
    parser.add_argument("--p-buy-market", type=float, default=0.2)
    parser.add_argument("--p-sell-market", type=float, default=0.2)
    parser.add_argument("--p-cancel", type=float, default=0.2)
    return parser.parse_args(argv)


def run_simulation(args) -> runner.SimulationResult:
    """Run a seeded simulation from parsed arguments."""
    values = {
        "n_events": args.events,
        "seed": args.seed,
        "p_buy_limit": args.p_buy_limit,
        "p_sell_limit": args.p_sell_limit,
        "p_buy_market": args.p_buy_market,
        "p_sell_market": args.p_sell_market,
        "p_cancel": args.p_cancel,
        "size_distribution": args.size_dist,
        "size_param": args.size_param,
        "offset_distribution": args.offset_dist,
        "offset_param": args.offset_param,
        "reference_price": args.reference_price,
        "cancellation_target": "active_only",
    }
    if args.config:
        with open(args.config, "r", encoding="utf-8") as config_file:
            values.update(json.load(config_file))

    config = runner.SimulationConfig(**values)
    result = runner.SimulationRunner(config).run()
    result.market_metrics = metrics.compute_metrics_from_result(result)
    return result


def run_yahoo_simulation(args) -> yahoo.YahooRunSummary:
    """Fetch real Yahoo data, store it, and execute matching engines."""
    tickers = [ticker.strip() for ticker in args.tickers.split(",")]
    return yahoo.run_yahoo_database(
        database_path=args.database,
        tickers=tickers,
        range_=args.range_,
        interval=args.interval,
        min_events=args.min_events,
    )


def run_monte_carlo_simulation(
    args,
) -> monte_carlo.MonteCarloSummary:
    """Run database-calibrated Monte Carlo simulations."""
    return monte_carlo.run_monte_carlo_database(
        database_path=args.database,
        runs=args.mc_runs,
        events_per_run=args.mc_events,
        seed=args.mc_seed,
        ticker=args.mc_ticker,
    )


def save_results(result: runner.SimulationResult, output_dir: pathlib.Path) -> None:
    """Save metrics, trades, events, and final book state."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mm = result.market_metrics
    if not isinstance(mm, metrics.MarketMetrics):
        raise TypeError("result.market_metrics is not a MarketMetrics instance")

    pd.DataFrame(
        {
            "midprice": mm.midprice,
            "spread": mm.spread,
            "bid_depth": mm.bid_depth,
            "ask_depth": mm.ask_depth,
            "midreturn": mm.midreturn,
            "imbalance": mm.imbalance,
            "cumulative_volume": mm.cumulative_volume,
        }
    ).to_csv(output_dir / "metrics.csv", index=False)

    if len(mm.trade_price):
        pd.DataFrame(
            {
                "trade_price": mm.trade_price,
                "trade_quantity": mm.trade_quantity,
                "trade_imbalance": mm.trade_imbalance,
            }
        ).to_csv(output_dir / "trades.csv", index=False)

    if result.events:
        pd.DataFrame(
            [
                {
                    "time": event.time_index,
                    "event_type": event.event_type,
                    "side": event.side,
                    "order_type": event.order_type,
                    "quantity": event.quantity,
                    "limit_price": event.limit_price,
                    "order_id": event.order_id,
                }
                for event in result.events
            ]
        ).to_csv(output_dir / "events.csv", index=False)

    if result.final_book_state:
        state = _json_safe(result.final_book_state)
        with open(output_dir / "book_state.json", "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
    report.write_synthetic_outputs(result, output_dir)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def save_plots(result: runner.SimulationResult, output_dir: pathlib.Path) -> None:
    """Save all plotting outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_specs = [
        ("midprice.png", plotter.plot_midprice, "Midprice Simulation"),
        ("spread.png", plotter.plot_spread, "Quoted Spread"),
        ("depth.png", plotter.plot_depth, "Displayed Depth"),
        ("imbalance.png", plotter.plot_imbalance, "Order Imbalance"),
        (
            "cumulative_volume.png",
            plotter.plot_cumulative_volume,
            "Cumulative Volume",
        ),
    ]
    for filename, plot_function, title in plot_specs:
        figure = plot_function(result, title=title)
        figure.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
        plotter.plt.close(figure)

    figure = plotter.plot_market_chart(result)
    figure.savefig(output_dir / "market_chart.png", dpi=150, bbox_inches="tight")
    plotter.plt.close(figure)


def save_yahoo_summary(
    summary: yahoo.YahooRunSummary,
    output_dir: pathlib.Path,
) -> None:
    """Save a Yahoo execution summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "database": summary.database_path,
        "run_id": summary.run_id,
        "tickers": summary.tickers,
        "ticker_count": summary.ticker_count,
        "event_count": summary.event_count,
        "fill_count": summary.fill_count,
        "range": summary.range,
        "interval": summary.interval,
        "orders_per_second": summary.orders_per_second,
        "latency_p50_ns": summary.latency_p50_ns,
        "latency_p99_ns": summary.latency_p99_ns,
    }
    with open(output_dir / "yahoo_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    report.write_yahoo_outputs(summary, output_dir)


def main(argv=None) -> int:
    """Run the CLI and return an exit status."""
    args = parse_args(argv)
    output_dir = pathlib.Path(args.output)
    print("Running continuous double auction simulator...")
    print(f"  Events: {args.events}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {output_dir}")

    try:
        if args.source == "yahoo":
            summary = run_yahoo_simulation(args)
            save_yahoo_summary(summary, output_dir)
            print("\n=== Yahoo Finance Execution ===")
            print(f"  Database: {summary.database_path}")
            print(f"  Tickers: {summary.ticker_count}")
            print(f"  Events: {summary.event_count}")
            print(f"  Engine fills: {summary.fill_count}")
            print(f"  Run ID: {summary.run_id}")
            report.print_yahoo_report(summary)
            print(f"\nSimulation complete. Results saved to {output_dir}")
            return 0

        if args.source == "monte_carlo":
            summary = run_monte_carlo_simulation(args)
            monte_carlo.write_monte_carlo_outputs(summary, output_dir)
            print("\n=== Monte Carlo Simulation ===")
            print(f"  Database: {summary.database_path}")
            print(f"  Runs: {summary.runs}")
            print(f"  Events per run: {summary.events_per_run}")
            print(f"  Ticker mode: {summary.ticker_mode}")
            print(f"  Seed: {summary.seed}")
            print(f"  Run ID: {summary.run_id}")
            print(f"\nSimulation complete. Results saved to {output_dir}")
            return 0

        result = run_simulation(args)
        mm = result.market_metrics
        if not isinstance(mm, metrics.MarketMetrics):
            raise TypeError("metrics were not computed")

        print("\n=== Summary Statistics ===")
        print(f"  Total events: {len(result.events)}")
        print(f"  Valid midprice observations: {mm.valid_mid_observations}")
        print(f"  Valid spread observations: {mm.valid_spread_observations}")
        if mm.mean_midreturn is not None:
            print(f"  Mean midprice simple return: {mm.mean_midreturn:.6f}")
        if mm.mean_spread is not None:
            print(f"  Mean quoted spread: {mm.mean_spread:.2f} ticks")
        total_volume = (
            int(mm.cumulative_volume.iloc[-1])
            if len(mm.cumulative_volume)
            else 0
        )
        print(f"  Cumulative traded volume: {total_volume}")

        save_results(result, output_dir)
        save_plots(result, output_dir)
        report.print_synthetic_report(result)
        print(f"\nSimulation complete. Results saved to {output_dir}")
        return 0
    except Exception as error:
        print(f"Error running simulation: {error}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
