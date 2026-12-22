"""Market microstructure metrics for the continuous double auction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class MarketMetrics:
    """Typed time-series market metrics."""

    midprice: pd.Series
    spread: pd.Series
    bid_depth: pd.Series
    ask_depth: pd.Series
    midreturn: pd.Series
    imbalance: pd.Series
    cumulative_volume: pd.Series
    trade_price: pd.Series
    trade_quantity: pd.Series
    trade_imbalance: pd.Series
    trade_time: pd.Series
    trade_side: pd.Series
    trade_slippage: pd.Series
    volume: int = 0
    vwap: Optional[float] = None
    microprice: Optional[float] = None
    slippage: Optional[float] = None
    valid_mid_observations: int = 0
    valid_spread_observations: int = 0
    mean_midreturn: Optional[float] = None
    mean_spread: Optional[float] = None
    midprice_at_end: Optional[float] = None
    final_imbalance: Optional[float] = None
    mean_imbalance: Optional[float] = None
    orders_per_second: Optional[float] = None
    latency_p50_ns: Optional[float] = None
    latency_p99_ns: Optional[float] = None

    @property
    def midprice_series(self) -> pd.Series:
        return self.midprice

    @property
    def spread_series(self) -> pd.Series:
        return self.spread

    @property
    def bid_depth_series(self) -> pd.Series:
        return self.bid_depth

    @property
    def ask_depth_series(self) -> pd.Series:
        return self.ask_depth

    @property
    def mid_returns(self) -> pd.Series:
        return self.midreturn

    @property
    def mid_returns_simple(self) -> pd.Series:
        return self.midreturn


def compute_metrics_from_result(result: object) -> MarketMetrics:
    """Compute typed metrics from a SimulationResult."""
    existing = getattr(result, "market_metrics", None)
    if isinstance(existing, MarketMetrics):
        return existing

    history = getattr(result, "book_history", []) or []
    n = len(history)
    midprices = [snap.get("midprice") for snap in history]
    spreads = [snap.get("spread") for snap in history]
    bid_depths = [snap.get("bid_depth", 0) for snap in history]
    ask_depths = [snap.get("ask_depth", 0) for snap in history]

    midprice_series = pd.Series(midprices, dtype="Float64")
    spread_series = pd.Series(spreads, dtype="Int64")
    bid_depth_series = pd.Series(bid_depths, dtype="Int64")
    ask_depth_series = pd.Series(ask_depths, dtype="Int64")

    midreturns: List[Optional[float]] = [np.nan]
    for i in range(1, n):
        prev = midprice_series.iloc[i - 1]
        cur = midprice_series.iloc[i]
        if pd.notna(prev) and pd.notna(cur) and float(prev) != 0:
            midreturns.append(float((float(cur) - float(prev)) / float(prev)))
        else:
            midreturns.append(np.nan)
    midreturn_series = pd.Series(midreturns, dtype="Float64")

    imbalance_values = []
    for bid, ask in zip(bid_depths, ask_depths):
        total = bid + ask
        imbalance_values.append((bid - ask) / total if total > 0 else np.nan)
    imbalance_series = pd.Series(imbalance_values, dtype="Float64")

    fills = getattr(result, "fills", []) or []
    fill_records = [_as_fill_dict(fill) for fill in fills]
    trade_price = pd.Series(
        [record["price"] for record in fill_records],
        dtype="Int64",
    )
    trade_quantity = pd.Series(
        [record["quantity"] for record in fill_records],
        dtype="Int64",
    )
    event_sides = {
        event.order_id: event.side
        for event in getattr(result, "events", [])
        if event.order_id is not None
    }
    trade_time = pd.Series(
        [record.get("time_index", 0) for record in fill_records],
        dtype="Int64",
    )
    trade_side = pd.Series(
        [
            record.get("aggressor_side")
            or event_sides.get(record.get("aggressor_order_id"))
            for record in fill_records
        ],
        dtype="string",
    )
    trade_slippage = pd.Series(
        [record.get("slippage") for record in fill_records],
        dtype="Float64",
    )

    trade_signs = []
    for record in fill_records:
        side = record.get("aggressor_side") or event_sides.get(
            record.get("aggressor_order_id")
        )
        trade_signs.append(1 if side == "bid" else -1 if side == "ask" else 0)
    trade_imbalance = pd.Series(trade_signs, dtype="Int64")

    volume_by_time = {}
    for record in fill_records:
        time_index = record.get("time_index", 0)
        volume_by_time[time_index] = (
            volume_by_time.get(time_index, 0) + record["quantity"]
        )
    cumulative = []
    running = 0
    for t in range(n):
        running += volume_by_time.get(t, 0)
        cumulative.append(running)
    cumulative_volume = pd.Series(cumulative, dtype="Int64")

    valid_mids = midprice_series.dropna()
    valid_spreads = spread_series.dropna()
    valid_returns = midreturn_series.dropna()
    valid_imbalances = imbalance_series.dropna()
    volume = int(sum(record["quantity"] for record in fill_records))
    vwap = (
        float(
            sum(
                record["price"] * record["quantity"]
                for record in fill_records
            )
            / volume
        )
        if volume > 0
        else None
    )
    final_top = history[-1].get("top_of_book", {}) if history else {}
    microprice = final_top.get("microprice")
    slippage_values = [
        float(record["slippage"])
        for record in fill_records
        if record.get("slippage") is not None
    ]
    slippage = (
        float(np.mean(slippage_values)) if slippage_values else None
    )
    latencies = [
        event.latency_ns
        for event in getattr(result, "events", [])
        if event.latency_ns > 0
    ]
    latency_total_ns = sum(latencies)
    orders_per_second = (
        len(latencies) / (latency_total_ns / 1_000_000_000)
        if latency_total_ns > 0
        else None
    )
    latency_p50_ns = (
        float(np.percentile(latencies, 50)) if latencies else None
    )
    latency_p99_ns = (
        float(np.percentile(latencies, 99)) if latencies else None
    )

    return MarketMetrics(
        midprice=midprice_series,
        spread=spread_series,
        bid_depth=bid_depth_series,
        ask_depth=ask_depth_series,
        midreturn=midreturn_series,
        imbalance=imbalance_series,
        cumulative_volume=cumulative_volume,
        trade_price=trade_price,
        trade_quantity=trade_quantity,
        trade_imbalance=trade_imbalance,
        trade_time=trade_time,
        trade_side=trade_side,
        trade_slippage=trade_slippage,
        volume=volume,
        vwap=vwap,
        microprice=float(microprice) if microprice is not None else None,
        slippage=slippage,
        valid_mid_observations=len(valid_mids),
        valid_spread_observations=len(valid_spreads),
        mean_midreturn=(
            float(np.mean(valid_returns.to_numpy(dtype=float)))
            if len(valid_returns)
            else None
        ),
        mean_spread=(
            float(np.mean(valid_spreads.to_numpy(dtype=float)))
            if len(valid_spreads)
            else None
        ),
        midprice_at_end=(
            float(valid_mids.iloc[-1]) if len(valid_mids) else None
        ),
        final_imbalance=(
            float(valid_imbalances.iloc[-1]) if len(valid_imbalances) else None
        ),
        mean_imbalance=(
            float(np.mean(valid_imbalances.to_numpy(dtype=float)))
            if len(valid_imbalances)
            else None
        ),
        orders_per_second=orders_per_second,
        latency_p50_ns=latency_p50_ns,
        latency_p99_ns=latency_p99_ns,
    )


def _as_fill_dict(fill: object) -> dict:
    if isinstance(fill, dict):
        return fill
    return {
        "aggressor_order_id": getattr(fill, "aggressor_order_id", None),
        "resting_order_id": getattr(fill, "resting_order_id", None),
        "price": getattr(fill, "price", 0),
        "quantity": getattr(fill, "quantity", 0),
        "time_index": getattr(fill, "time_index", 0),
    }
