"""Console and file reporting for synthetic and Yahoo runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import metrics, runner, yahoo


def format_price(price: Optional[float]) -> str:
    """Format engine integer ticks as decimal prices."""
    return "-" if price is None else f"{price / 100.0:.2f}"


def format_order_book(state: Dict, levels: int = 5) -> str:
    """Format a final order book snapshot."""
    order_book = state.get("order_book", {})
    asks = order_book.get("asks", [])[:levels]
    bids = order_book.get("bids", [])[:levels]
    lines = ["ORDER BOOK", "SIDE   PRICE    QTY   ORDERS"]
    for level in reversed(asks):
        lines.append(
            f"ASK  {format_price(level['price']):>7} "
            f"{level['quantity']:>6} {level['order_count']:>7}"
        )
    top = state.get("top_of_book", {})
    spread = top.get("spread")
    midprice = top.get("midprice")
    lines.append(
        "----- "
        f"spread {format_price(spread)} | "
        f"mid {format_price(midprice)} -----"
    )
    for level in bids:
        lines.append(
            f"BID  {format_price(level['price']):>7} "
            f"{level['quantity']:>6} {level['order_count']:>7}"
        )
    return "\n".join(lines)


def format_top_of_book(top: Dict) -> str:
    """Format top-of-book values."""
    return (
        f"Best bid {format_price(top.get('best_bid'))} "
        f"(qty {top.get('bid_quantity', 0)}) | "
        f"Best ask {format_price(top.get('best_ask'))} "
        f"(qty {top.get('ask_quantity', 0)})\n"
        f"Spread {format_price(top.get('spread'))} | "
        f"Mid {format_price(top.get('midprice'))} | "
        f"Microprice {format_price(top.get('microprice'))}"
    )


def format_trade_tape(fills: List[dict], limit: int = 10) -> str:
    """Format recent fills as a trade tape."""
    lines = ["TRADE TAPE", "TIME    SIDE   PRICE    QTY   SLIPPAGE"]
    for fill in fills[-limit:]:
        slippage = fill.get("slippage")
        lines.append(
            f"{fill.get('time_index', 0):>4} "
            f"{str(fill.get('aggressor_side', '-')):>5} "
            f"{format_price(fill.get('price')):>7} "
            f"{fill.get('quantity', 0):>6} "
            f"{slippage / 100.0 if slippage is not None else 0.0:>9.4f}"
        )
    if len(lines) == 1:
        lines.append("(no trades)")
    return "\n".join(lines)


def format_order_events(events: List, limit: int = 10) -> str:
    """Format recent order lifecycle events."""
    lines = ["ORDER EVENTS", "TIME  STATUS              REASON"]
    for event in events[-limit:]:
        lines.append(
            f"{event.time_index:>4} "
            f"{event.status:<18} "
            f"{event.reason or '-'}"
        )
    if len(lines) == 1:
        lines.append("(no events)")
    return "\n".join(lines)


def format_market_metrics(mm: metrics.MarketMetrics) -> str:
    """Format requested market metrics."""
    return (
        "MARKET METRICS\n"
        f"Volume {mm.volume} | VWAP {format_price(mm.vwap)}\n"
        f"Order-book imbalance {mm.final_imbalance or 0.0:.4f} | "
        f"Microprice {format_price(mm.microprice)}\n"
        f"Average slippage {(mm.slippage or 0.0) / 100.0:.4f}"
    )


def format_performance(mm: metrics.MarketMetrics) -> str:
    """Format throughput and latency metrics."""
    return (
        "PERFORMANCE\n"
        f"Orders/sec {mm.orders_per_second or 0.0:.2f} | "
        f"p50 {mm.latency_p50_ns or 0.0:.0f} ns | "
        f"p99 {mm.latency_p99_ns or 0.0:.0f} ns"
    )


def print_synthetic_report(result: runner.SimulationResult) -> None:
    """Print the requested console report for a synthetic run."""
    state = result.final_book_state or {}
    mm = result.market_metrics
    if not isinstance(mm, metrics.MarketMetrics):
        raise TypeError("market metrics are not available")
    print("\n" + format_order_book(state))
    print("\n" + format_top_of_book(state.get("top_of_book", {})))
    print("\n" + format_trade_tape(result.fills))
    print("\n" + format_order_events(result.events))
    print("\n" + format_market_metrics(mm))
    print("\n" + format_performance(mm))


def print_yahoo_report(summary: yahoo.YahooRunSummary) -> None:
    """Print a compact report from a Yahoo database run."""
    connection = yahoo.create_database(summary.database_path)
    try:
        top_rows = connection.execute(
            """
            SELECT ticker, best_bid, best_ask, bid_quantity, ask_quantity,
                   spread, midprice, microprice
            FROM top_of_book
            WHERE run_id = ?
            ORDER BY ticker
            """,
            (summary.run_id,),
        ).fetchall()
        fill_rows = connection.execute(
            """
            SELECT time_index, aggressor_side, price, quantity, slippage
            FROM engine_fills
            WHERE run_id = ?
            ORDER BY fill_id DESC
            LIMIT 10
            """,
            (summary.run_id,),
        ).fetchall()
        metric_fill_rows = connection.execute(
            """
            SELECT price, quantity, slippage
            FROM engine_fills
            WHERE run_id = ?
            """,
            (summary.run_id,),
        ).fetchall()
        event_rows = connection.execute(
            """
            SELECT event_id, status, reason
            FROM market_events
            ORDER BY event_id DESC
            LIMIT 10
            """,
        ).fetchall()
        first_ticker = top_rows[0][0] if top_rows else None
        book_rows = []
        if first_ticker is not None:
            book_rows = connection.execute(
                """
                SELECT side, price, quantity, order_count
                FROM order_book_snapshots
                WHERE run_id = ? AND ticker = ?
                ORDER BY CASE side WHEN 'ask' THEN 0 ELSE 1 END,
                         CASE side WHEN 'ask' THEN price ELSE -price END
                LIMIT 10
                """,
                (summary.run_id, first_ticker),
            ).fetchall()
        run_row = connection.execute(
            """
            SELECT event_count, fill_count, orders_per_second,
                   latency_p50_ns, latency_p99_ns
            FROM execution_runs
            WHERE run_id = ?
            """,
            (summary.run_id,),
        ).fetchone()
    finally:
        connection.close()

    print("\nORDER BOOK")
    print(f"Ticker {first_ticker or '-'}")
    print("SIDE   PRICE    QTY   ORDERS")
    for side, price, quantity, order_count in book_rows:
        print(
            f"{side.upper():>4} "
            f"{format_price(price):>7} "
            f"{quantity:>6} "
            f"{order_count:>7}"
        )

    print("\nTOP OF BOOK")
    for row in top_rows:
        ticker, bid, ask, bid_qty, ask_qty, spread, mid, micro = row
        print(
            f"{ticker}: bid {format_price(bid)} ({bid_qty}) | "
            f"ask {format_price(ask)} ({ask_qty}) | "
            f"spread {format_price(spread)} | mid {format_price(mid)} | "
            f"micro {format_price(micro)}"
        )

    print("\nTRADE TAPE")
    for time_index, side, price, quantity, slippage in reversed(fill_rows):
        print(
            f"{time_index:>4} {side or '-':>5} "
            f"{format_price(price):>7} {quantity:>6} "
            f"{slippage / 100.0 if slippage is not None else 0.0:>9.4f}"
        )

    print("\nORDER EVENTS")
    for event_id, status, reason in reversed(event_rows):
        print(f"{event_id:>4} {status:<18} {reason or '-'}")

    if run_row:
        event_count, fill_count, orders_per_second, p50, p99 = run_row
        print("\nMARKET METRICS")
        print(f"Events {event_count} | Fills {fill_count}")
        total_volume = sum(row[1] for row in metric_fill_rows)
        vwap = (
            sum(row[0] * row[1] for row in metric_fill_rows) / total_volume
            if total_volume > 0
            else None
        )
        slippage_values = [
            row[2] for row in metric_fill_rows if row[2] is not None
        ]
        average_slippage = (
            sum(slippage_values) / len(slippage_values)
            if slippage_values
            else 0.0
        )
        bid_quantity = sum(row[3] for row in top_rows)
        ask_quantity = sum(row[4] for row in top_rows)
        total_quantity = bid_quantity + ask_quantity
        imbalance = (
            (bid_quantity - ask_quantity) / total_quantity
            if total_quantity > 0
            else 0.0
        )
        valid_tops = [row for row in top_rows if row[1] and row[2]]
        valid_quantity = sum(row[3] + row[4] for row in valid_tops)
        microprice = (
            sum(
                row[3] * row[2] + row[4] * row[1]
                for row in valid_tops
            )
            / valid_quantity
            if valid_quantity > 0
            else None
        )
        print(
            f"Volume {total_volume} | VWAP {format_price(vwap)} | "
            f"Imbalance {imbalance:.4f}"
        )
        print(
            f"Microprice {format_price(microprice)} | "
            f"Slippage {average_slippage / 100.0:.4f}"
        )
        print(
            "PERFORMANCE\n"
            f"Orders/sec {orders_per_second or 0.0:.2f} | "
            f"p50 {p50 or 0.0:.0f} ns | p99 {p99 or 0.0:.0f} ns"
        )


def write_synthetic_outputs(
    result: runner.SimulationResult,
    output_dir: Path,
) -> None:
    """Write requested synthetic output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    state = result.final_book_state or {}

    order_rows = []
    order_book = state.get("order_book", {})
    for side in ("bids", "asks"):
        for level in order_book.get(side, []):
            order_rows.append(
                {
                    "side": "bid" if side == "bids" else "ask",
                    "price": level["price"],
                    "quantity": level["quantity"],
                    "order_count": level["order_count"],
                }
            )
    pd.DataFrame(order_rows).to_csv(output_dir / "order_book.csv", index=False)

    pd.DataFrame([state.get("top_of_book", {})]).to_csv(
        output_dir / "top_of_book.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "time": fill.get("time_index", 0),
                "aggressor_side": fill.get("aggressor_side"),
                "price": fill.get("price"),
                "quantity": fill.get("quantity"),
                "reference_price": fill.get("reference_price"),
                "slippage": fill.get("slippage"),
            }
            for fill in result.fills
        ]
    ).to_csv(output_dir / "trade_tape.csv", index=False)
    pd.DataFrame(
        [
            {
                "time": event.time_index,
                "event_type": event.event_type,
                "status": event.status,
                "reason": event.reason,
                "side": event.side,
                "order_type": event.order_type,
                "quantity": event.quantity,
                "limit_price": event.limit_price,
                "order_id": event.order_id,
                "latency_ns": event.latency_ns,
            }
            for event in result.events
        ]
    ).to_csv(output_dir / "order_events.csv", index=False)

    mm = result.market_metrics
    if not isinstance(mm, metrics.MarketMetrics):
        raise TypeError("market metrics are not available")
    pd.DataFrame(
        [
            {
                "volume": mm.volume,
                "vwap": mm.vwap,
                "imbalance": mm.final_imbalance,
                "microprice": mm.microprice,
                "slippage": mm.slippage,
            }
        ]
    ).to_csv(output_dir / "market_metrics.csv", index=False)
    with open(output_dir / "performance.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "orders_per_second": mm.orders_per_second,
                "latency_p50_ns": mm.latency_p50_ns,
                "latency_p99_ns": mm.latency_p99_ns,
            },
            handle,
            indent=2,
        )


def write_yahoo_outputs(
    summary: yahoo.YahooRunSummary,
    output_dir: Path,
) -> None:
    """Write requested Yahoo database output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    connection = yahoo.create_database(summary.database_path)
    try:
        events = pd.read_sql_query(
            """
            SELECT event_id AS time, ticker, event_type, status, reason,
                   side, order_type, quantity, limit_price, order_id,
                   latency_ns
            FROM market_events
            ORDER BY event_id
            """,
            connection,
        )
        fills = pd.read_sql_query(
            """
            SELECT fill_id, ticker, time_index AS time, aggressor_side,
                   price, quantity, reference_price, slippage
            FROM engine_fills
            WHERE run_id = ?
            ORDER BY fill_id
            """,
            connection,
            params=(summary.run_id,),
        )
        order_book = pd.read_sql_query(
            """
            SELECT ticker, side, price, quantity, order_count
            FROM order_book_snapshots
            WHERE run_id = ?
            ORDER BY ticker, side, price
            """,
            connection,
            params=(summary.run_id,),
        )
        top = pd.read_sql_query(
            """
            SELECT ticker, best_bid, best_ask, bid_quantity, ask_quantity,
                   spread, midprice, microprice
            FROM top_of_book
            WHERE run_id = ?
            ORDER BY ticker
            """,
            connection,
            params=(summary.run_id,),
        )
        run = pd.read_sql_query(
            """
            SELECT event_count, fill_count, orders_per_second,
                   latency_p50_ns, latency_p99_ns
            FROM execution_runs
            WHERE run_id = ?
            """,
            connection,
            params=(summary.run_id,),
        )
        raw = pd.read_sql_query(
            """
            SELECT ticker, timestamp, close
            FROM market_events
            ORDER BY timestamp, ticker
            """,
            connection,
        )
    finally:
        connection.close()

    events.to_csv(output_dir / "order_events.csv", index=False)
    fills.to_csv(output_dir / "trade_tape.csv", index=False)
    order_book.to_csv(output_dir / "order_book.csv", index=False)
    top.to_csv(output_dir / "top_of_book.csv", index=False)

    metric_rows = []
    for ticker in sorted(fills["ticker"].unique()) if not fills.empty else []:
        ticker_fills = fills[fills["ticker"] == ticker]
        volume = int(ticker_fills["quantity"].sum())
        vwap = (
            float(
                (ticker_fills["price"] * ticker_fills["quantity"]).sum()
                / volume
            )
            if volume > 0
            else None
        )
        metric_rows.append(
            {
                "ticker": ticker,
                "volume": volume,
                "vwap": vwap,
                "slippage": float(ticker_fills["slippage"].mean()),
            }
        )
    if not fills.empty:
        total_volume = int(fills["quantity"].sum())
        metric_rows.append(
            {
                "ticker": "ALL",
                "volume": total_volume,
                "vwap": float(
                    (fills["price"] * fills["quantity"]).sum() / total_volume
                ),
                "slippage": float(fills["slippage"].mean()),
            }
        )
    metrics_df = pd.DataFrame(metric_rows)
    if not top.empty:
        top_metrics = top.copy()
        top_metrics["imbalance"] = (
            (top_metrics["bid_quantity"] - top_metrics["ask_quantity"])
            / (top_metrics["bid_quantity"] + top_metrics["ask_quantity"])
        )
        top_metrics["imbalance"] = top_metrics["imbalance"].where(
            top_metrics["bid_quantity"] + top_metrics["ask_quantity"] > 0
        )
        metrics_df = metrics_df.merge(
            top_metrics[
                ["ticker", "imbalance", "microprice"]
            ],
            on="ticker",
            how="left",
        )
        total_bid_quantity = int(top["bid_quantity"].sum())
        total_ask_quantity = int(top["ask_quantity"].sum())
        total_quantity = total_bid_quantity + total_ask_quantity
        if total_quantity > 0:
            overall_imbalance = (
                total_bid_quantity - total_ask_quantity
            ) / total_quantity
            valid_top = top[
                top["best_bid"].notna() & top["best_ask"].notna()
            ]
            valid_quantity = int(
                (
                    valid_top["bid_quantity"]
                    + valid_top["ask_quantity"]
                ).sum()
            )
            overall_microprice = (
                (
                    valid_top["bid_quantity"] * valid_top["best_ask"]
                    + valid_top["ask_quantity"] * valid_top["best_bid"]
                ).sum()
                / valid_quantity
                if valid_quantity > 0
                else None
            )
            all_row = metrics_df["ticker"] == "ALL"
            metrics_df.loc[all_row, "imbalance"] = overall_imbalance
            metrics_df.loc[all_row, "microprice"] = overall_microprice
    metrics_df.to_csv(output_dir / "market_metrics.csv", index=False)

    if not run.empty:
        run.iloc[0].to_json(output_dir / "performance.json", indent=2)

    if not raw.empty:
        average_price = raw.groupby("timestamp", as_index=False)["close"].mean()
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.plot(average_price["timestamp"], average_price["close"], "b-", linewidth=1)
        axis.set_title("Average Yahoo Close Price")
        axis.set_xlabel("Timestamp")
        axis.set_ylabel("Price")
        axis.grid(True, alpha=0.3)
        figure.savefig(output_dir / "price_chart.png", dpi=150, bbox_inches="tight")
        plt.close(figure)

    if not top.empty:
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(top["ticker"], top["bid_quantity"], label="Bid depth")
        axis.bar(
            top["ticker"],
            top["ask_quantity"],
            bottom=top["bid_quantity"],
            label="Ask depth",
        )
        axis.set_title("Top-of-Book Depth")
        axis.set_xlabel("Ticker")
        axis.set_ylabel("Quantity")
        axis.tick_params(axis="x", rotation=45)
        axis.legend()
        figure.savefig(output_dir / "depth_chart.png", dpi=150, bbox_inches="tight")
        plt.close(figure)
