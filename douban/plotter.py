"""
Matplotlib plotting functions for the continuous double auction simulator.

Provides time-series plots for midprice, spread, depth, imbalance, and
cumulative volume. Plots handle missing values and empty result sets gracefully.

All functions accept pandas Series with stable types (as produced by the
metrics module) and produce publication-ready figures.
"""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _extract_metrics(metrics: object) -> Any:
    """Extract MarketMetrics from a result or return the metrics object."""
    market_metrics = getattr(metrics, "market_metrics", None)
    if market_metrics is not None:
        return market_metrics
    return metrics


def _setup_axis(ax, title: str, ylabel: str, xlabel: str = "time index"):
    """Helper to set up a plot axis with labels and grid."""
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.locator_params(axis="x", nbins=5)


def plot_midprice(metrics: Any, title: str = "Midprice", figsize=(10, 3)) -> Any:
    """Plot midprice time series.

    Args:
        metrics: MarketMetrics instance or an object with a `midreturn` Series
            attribute, or a pandas Series directly.
        title: Plot title.
        figsize: Figure dimensions.

    Returns:
        matplotlib Figure object.
    """
    # Extract the midprice Series
    metrics = _extract_metrics(metrics)
    if hasattr(metrics, "midprice") and isinstance(metrics.midprice, pd.Series):
        series = metrics.midprice
    elif isinstance(metrics, pd.Series):
        series = metrics
    else:
        raise ValueError("Cannot extract midprice Series from metrics object")

    fig, ax = plt.subplots(figsize=figsize)
    # Plot only valid (non-NaN) values; show NaN as breaks
    valid = series.dropna()
    if len(valid) > 0:
        ax.plot(valid.index, valid.to_numpy(dtype=float), "b-", linewidth=1)
        # Mark missing observations
        missing = series[series.isna()]
        if len(missing) > 0:
            ax.scatter(missing.index, [np.nan] * len(missing), color="red", marker="x", s=30, label="missing mid")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "No midprice data available", ha="center", va="center", transform=ax.transAxes)

    _setup_axis(ax, title, "price (ticks)")
    return fig


def plot_spread(metrics: Any, title: str = "Quoted Spread", figsize=(10, 3)) -> Any:
    """Plot quoted spread time series in ticks.

    Args:
        metrics: MarketMetrics instance or pandas Series.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    metrics = _extract_metrics(metrics)
    if hasattr(metrics, "spread") and isinstance(metrics.spread, pd.Series):
        series = metrics.spread
    elif isinstance(metrics, pd.Series):
        series = metrics
    else:
        raise ValueError("Cannot extract spread Series from metrics object")

    fig, ax = plt.subplots(figsize=figsize)
    valid = series.dropna()
    if len(valid) > 0:
        ax.plot(valid.index, valid.to_numpy(dtype=float), "r-", linewidth=1)
        missing = series[series.isna()]
        if len(missing) > 0:
            ax.scatter(missing.index, [np.nan] * len(missing), color="red", marker="x", s=30, label="missing spread")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "No spread data available", ha="center", va="center", transform=ax.transAxes)

    _setup_axis(ax, title, "spread (ticks)")
    return fig


def plot_depth(metrics: Any, title: str = "Displayed Depth", figsize=(10, 3)) -> Any:
    """Plot best-bid and best-ask depth time series.

    Args:
        metrics: MarketMetrics instance or pandas Series.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    metrics = _extract_metrics(metrics)
    if hasattr(metrics, "bid_depth") and hasattr(metrics, "ask_depth"):
        bid_series = metrics.bid_depth
        ask_series = metrics.ask_depth
    elif isinstance(metrics, pd.Series):
        # Assume single series; not ideal but handle gracefully
        raise ValueError("plot_depth requires bid_depth and ask_depth Series")
    else:
        raise ValueError("Cannot extract depth Series from metrics object")

    fig, ax = plt.subplots(figsize=figsize)
    valid_bid = bid_series.dropna()
    valid_ask = ask_series.dropna()

    if len(valid_bid) > 0:
        ax.plot(valid_bid.index, valid_bid.to_numpy(dtype=float), "b-", linewidth=1, label="bid depth")
    if len(valid_ask) > 0:
        ax.plot(valid_ask.index, valid_ask.to_numpy(dtype=float), "r-", linewidth=1, label="ask depth")

    if len(valid_bid) > 0 or len(valid_ask) > 0:
        ax.legend(loc="upper right")
    else:
        ax.text(0.5, 0.5, "No depth data available", ha="center", va="center", transform=ax.transAxes)

    _setup_axis(ax, title, "depth (units)")
    return fig


def plot_imbalance(metrics: Any, title: str = "Order Imbalance", figsize=(10, 3)) -> Any:
    """Plot signed order imbalance time series.

    Args:
        metrics: MarketMetrics instance or pandas Series with `imbalance` attribute.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    metrics = _extract_metrics(metrics)
    if hasattr(metrics, "imbalance") and isinstance(metrics.imbalance, pd.Series):
        series = metrics.imbalance
    elif isinstance(metrics, pd.Series):
        series = metrics
    else:
        raise ValueError("Cannot extract imbalance Series from metrics object")

    fig, ax = plt.subplots(figsize=figsize)
    valid = series.dropna()
    if len(valid) > 0:
        # Color-code: positive=buy pressure, negative=sell pressure
        values = valid.to_numpy(dtype=float)
        colors = ["g" if v > 0 else "r" if v < 0 else "k" for v in values]
        ax.scatter(valid.index, values, c=colors, s=20, alpha=0.6)
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
        ax.legend(["imbalance"], loc="upper left")
    else:
        ax.text(0.5, 0.5, "No imbalance data available", ha="center", va="center", transform=ax.transAxes)

    _setup_axis(ax, title, "imbalance ( [-1, 1] )")
    return fig


def plot_cumulative_volume(metrics: Any, title: str = "Cumulative Volume", figsize=(10, 3)) -> Any:
    """Plot cumulative traded volume time series.

    Args:
        metrics: MarketMetrics instance or pandas Series with `cumulative_volume` attribute.
        title: Plot title.

    Returns:
        matplotlib Figure object.
    """
    metrics = _extract_metrics(metrics)
    if hasattr(metrics, "cumulative_volume") and isinstance(metrics.cumulative_volume, pd.Series):
        series = metrics.cumulative_volume
    elif isinstance(metrics, pd.Series):
        series = metrics
    else:
        raise ValueError("Cannot extract cumulative_volume Series from metrics object")

    fig, ax = plt.subplots(figsize=figsize)
    valid = series.dropna()
    if len(valid) > 0:
        ax.plot(valid.index, valid.to_numpy(dtype=float), "m-", linewidth=1)
    else:
        ax.text(0.5, 0.5, "No volume data available", ha="center", va="center", transform=ax.transAxes)

    _setup_axis(ax, title, "cumulative volume (units)")
    return fig


def plot_market_chart(
    metrics: Any,
    figsize=(12, 8),
) -> Any:
    """Plot a comprehensive market microstructure chart with multiple panels.

    Panels:
        1. Midprice (top)
        2. Quoted spread (second)
        3. Bid depth / Ask depth (third)
        4. Order imbalance (bottom left)
        5. Cumulative volume (bottom right)

    Args:
        metrics: MarketMetrics instance.
        figsize: Figure dimensions.

    Returns:
        matplotlib Figure object.
    """
    metrics = _extract_metrics(metrics)
    # Determine number of valid rows
    n = max(
        len(metrics.midprice),
        len(metrics.spread),
        len(metrics.bid_depth),
        len(metrics.ask_depth),
    )

    if n == 0:
        fig, axes = plt.subplots(3, 2, figsize=figsize)
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)
            ax.set_visible(False)
        return fig

    # Create subplots: 3 rows for time series, 2 columns for bottom pair
    # Actually let's do: 4 rows, 1 column for simplicity, or 2x2
    # Let's do 3 rows: midprice, spread, depth+imbalance, volume
    # We'll do a flexible 3x2 grid

    fig, axes = plt.subplots(3, 2, figsize=figsize)
    axes = axes.flatten()

    # Panel 0: Midprice
    valid_mid = metrics.midprice.dropna()
    if len(valid_mid) > 0:
        axes[0].plot(valid_mid.index, valid_mid.to_numpy(dtype=float), "b-", linewidth=1)
    _setup_axis(axes[0], "Midprice", "price (ticks)")
    axes[0].set_title("Midprice", fontsize=9)

    # Panel 1: Spread
    valid_spread = metrics.spread.dropna()
    if len(valid_spread) > 0:
        axes[1].plot(valid_spread.index, valid_spread.to_numpy(dtype=float), "r-", linewidth=1)
    _setup_axis(axes[1], "Quoted Spread", "spread (ticks)")
    axes[1].set_title("Spread", fontsize=9)

    # Panel 2: Depth
    valid_bid = metrics.bid_depth.dropna()
    valid_ask = metrics.ask_depth.dropna()
    if len(valid_bid) > 0:
        axes[2].plot(valid_bid.index, valid_bid.to_numpy(dtype=float), "b-", linewidth=1, label="bid")
    if len(valid_ask) > 0:
        axes[2].plot(valid_ask.index, valid_ask.to_numpy(dtype=float), "r-", linewidth=1, label="ask")
    if len(valid_bid) > 0 or len(valid_ask) > 0:
        axes[2].legend(loc="upper right", fontsize=7)
    _setup_axis(axes[2], "Displayed Depth", "depth (units)")
    axes[2].set_title("Depth", fontsize=9)

    # Panel 3: Imbalance
    valid_imbalance = metrics.imbalance.dropna()
    if len(valid_imbalance) > 0:
        imbalance_values = valid_imbalance.to_numpy(dtype=float)
        colors = ["g" if v > 0 else "r" if v < 0 else "k" for v in imbalance_values]
        axes[3].scatter(valid_imbalance.index, imbalance_values, c=colors, s=20, alpha=0.6)
        axes[3].axhline(0, color="k", linewidth=0.5, linestyle="--")
    _setup_axis(axes[3], "Order Imbalance", "imbalance")
    axes[3].set_title("Imbalance", fontsize=9)

    # Panel 4: Cumulative volume
    valid_vol = metrics.cumulative_volume.dropna()
    if len(valid_vol) > 0:
        axes[4].plot(valid_vol.index, valid_vol.to_numpy(dtype=float), "m-", linewidth=1)
    _setup_axis(axes[4], "Cumulative Volume", "volume (units)")
    axes[4].set_title("Cumulative Volume", fontsize=9)

    # Panel 5: Midreturns (if available)
    valid_returns = metrics.midreturn.dropna()
    if len(valid_returns) > 0:
        axes[5].plot(valid_returns.index, valid_returns.to_numpy(dtype=float), "c-", linewidth=1)
        axes[5].axhline(0, color="k", linewidth=0.5, linestyle="--")
        _setup_axis(axes[5], "Midprice Simple Returns", "return")
    else:
        axes[5].text(0.5, 0.5, "No return data", ha="center", va="center", transform=axes[5].transAxes)
    axes[5].set_title("Midreturns", fontsize=9)

    # Hide any unused subplots
    for i in range(n, 5):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig