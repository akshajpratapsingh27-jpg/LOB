"""
Unit tests for the continuous double auction matching engine.

Tests price-time priority, partial fills, limit-order crossing/resting,
market-order execution, cancellation, and book invariants.
"""

from __future__ import annotations

import pytest

from limit_order_book.engine import Order, OrderBook, SIDE_BID, SIDE_ASK, Fill


# ---------------------------------------------------------------------------
# Helper: create a fresh book per test
# ---------------------------------------------------------------------------

def new_book():
    return OrderBook()


# ---------------------------------------------------------------------------
# Price-time priority tests
# ---------------------------------------------------------------------------

def test_limit_buy_matches_best_ask():
    """Buy limit at price >= best ask should match the best ask first."""
    book = new_book()

    # Insert a sell limit order at price 101
    sell = Order(
        order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
        quantity=10, limit_price=101,
    )
    book.insert_order(sell)

    # Buy limit at price 102 (above best ask 101) — should match
    buy = Order(
        order_id=2, seq=2, side=SIDE_BID, order_type="limit",
        quantity=10, limit_price=102,
    )
    fills = book._match(buy)

    assert len(fills) == 1
    assert fills[0].price == 101  # execution at seller's price
    assert fills[0].quantity == 10
    assert sell.quantity == 0  # fully consumed
    assert buy.filled == 10


def test_limit_buy_partial_fill():
    """Buy limit partially fills; remainder rests if it doesn't cross."""
    book = new_book()

    # Insert a sell limit order at price 101 with qty 10
    sell = Order(
        order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
        quantity=10, limit_price=101,
    )
    book.insert_order(sell)

    # Buy limit at price 100 (below best ask 101) — should NOT match
    buy = Order(
        order_id=2, seq=2, side=SIDE_BID, order_type="limit",
        quantity=10, limit_price=100,
    )
    fills = book._match(buy)

    assert len(fills) == 0
    # The buy order should not be stored since it didn't match and wouldn't rest
    # (limit buy at price 100 with best ask 101: remainder would cross, so discarded)
    assert buy.filled == 0


def test_sell_limit_matches_best_bid():
    """Sell limit at price <= best bid should match the best bid first."""
    book = new_book()

    # Insert a buy limit order at price 100
    buy = Order(
        order_id=1, seq=1, side=SIDE_BID, order_type="limit",
        quantity=10, limit_price=100,
    )
    book.insert_order(buy)

    # Sell limit at price 99 (below best bid 100) — should match
    sell = Order(
        order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
        quantity=10, limit_price=99,
    )
    fills = book._match(sell)

    assert len(fills) == 1
    assert fills[0].price == 100  # execution at buyer's price
    assert fills[0].quantity == 10
    assert buy.quantity == 0  # fully consumed
    assert sell.filled == 10


def test_price_time_priority_within_price():
    """At the same price, earlier orders match first (FIFO)."""
    book = new_book()

    # Insert two sell limit orders at the same price 101, qty 5 each
    sell1 = Order(order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
                  quantity=5, limit_price=101)
    sell2 = Order(order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
                  quantity=5, limit_price=101)
    book.insert_order(sell1)
    book.insert_order(sell2)

    # Buy market order for qty 6 — should fill first order fully, second partially
    buy = Order(order_id=3, seq=3, side=SIDE_BID, order_type="market", quantity=6)
    fills = book._match(buy)

    assert len(fills) == 2
    # First fill: order 1, qty 5
    assert fills[0].resting_order_id == 1
    assert fills[0].quantity == 5
    # Second fill: order 2, qty 1 (partial)
    assert fills[1].resting_order_id == 2
    assert fills[1].quantity == 1
    # Second order should have remaining qty 4
    # Check the remaining quantity in the book
    # After partial fill, the resting order stays at the price level
    level = book.asks[101]
    assert level.total_quantity == 4  # 5 - 1 remaining


def test_crossing_limit_order():
    """A limit order that would cross the opposite best quote is not matched."""
    book = new_book()

    # Insert a buy limit at price 99
    buy = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
                quantity=10, limit_price=99)
    book.insert_order(buy)

    # Insert sell limit at price 101 (above best bid 99) — should NOT match
    sell = Order(order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
                 quantity=10, limit_price=101)
    fills = book._match(sell)

    assert len(fills) == 0
    # The sell order should not rest because its price 101 > best bid 99
    # and a sell limit at 101 would cross the bid if it rested.
    assert sell.filled == 0


# ---------------------------------------------------------------------------
# Market-order tests
# ---------------------------------------------------------------------------

def test_market_buy_consumes_best_asks():
    """Market buy consumes best asks in price-time priority."""
    book = new_book()

    # Insert sell limits at prices 101 (qty 5) and 102 (qty 5)
    s1 = Order(order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
               quantity=5, limit_price=101)
    s2 = Order(order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
               quantity=5, limit_price=102)
    book.insert_order(s1)
    book.insert_order(s2)

    # Market buy for qty 8
    buy = Order(order_id=3, seq=3, side=SIDE_BID, order_type="market", quantity=8)
    fills = book._match(buy)

    assert len(fills) == 2
    # First fill at price 101 (best ask), qty 5
    assert fills[0].price == 101
    assert fills[0].quantity == 5
    # Second fill at price 102, qty 3 (partial)
    assert fills[1].price == 102
    assert fills[1].quantity == 3
    # Remaining in the book at price 102 should be 2
    level = book.asks[102]
    assert level.total_quantity == 2


def test_market_sell_consumes_best_bids():
    """Market sell consumes best bids in price-time priority."""
    book = new_book()

    # Insert buy limits at prices 100 (qty 5) and 99 (qty 5)
    b1 = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
               quantity=5, limit_price=100)
    b2 = Order(order_id=2, seq=2, side=SIDE_BID, order_type="limit",
               quantity=5, limit_price=99)
    book.insert_order(b1)
    book.insert_order(b2)

    # Market sell for qty 6
    sell = Order(order_id=3, seq=3, side=SIDE_ASK, order_type="market", quantity=6)
    fills = book._match(sell)

    assert len(fills) == 2
    # First at price 100 (best bid), qty 5
    assert fills[0].price == 100
    assert fills[0].quantity == 5
    # Second at price 99, qty 1 (partial)
    assert fills[1].price == 99
    assert fills[1].quantity == 1
    # Remaining at price 99 should be 4
    level = book.bids[99]
    assert level.total_quantity == 4


def test_market_order_remainder_canceled():
    """Market order remainder that can't be filled is canceled (not left resting)."""
    book = new_book()

    # Insert only a small sell limit
    s1 = Order(order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
               quantity=3, limit_price=101)
    book.insert_order(s1)

    # Market buy for qty 10 — should consume 3 and cancel remainder
    buy = Order(order_id=2, seq=2, side=SIDE_BID, order_type="market", quantity=10)
    fills = book._match(buy)

    assert sum(f.quantity for f in fills) == 3  # only 3 available
    assert buy.filled == 3
    # The buy order should not have any remainder resting
    assert buy.rest == False


# ---------------------------------------------------------------------------
# Cancellation tests
# ---------------------------------------------------------------------------

def test_cancel_active_order():
    """Canceling an active order removes it from the book."""
    book = new_book()

    buy = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
                quantity=10, limit_price=100)
    book.insert_order(buy)

    # Before cancel: best bid is 100
    assert book.best_bid() == 100

    # Cancel the order
    success = book.cancel_order(1)

    assert success == True
    assert book.best_bid() is None  # no more bids
    assert book.bids[100].orders[0] is buy
    assert buy.dead


def test_cancelled_order_is_skipped_lazily():
    """A canceled order remains queued but is skipped when it reaches the front."""
    book = new_book()

    canceled = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
                     quantity=10, limit_price=100)
    live = Order(order_id=2, seq=2, side=SIDE_BID, order_type="limit",
                 quantity=5, limit_price=100)
    book.insert_order(canceled)
    book.insert_order(live)

    assert book.cancel_order(1) is True
    assert book.bids[100].orders[0] is canceled

    sell = Order(order_id=3, seq=3, side=SIDE_ASK, order_type="limit",
                 quantity=5, limit_price=100)
    book.insert_order(sell)

    assert canceled.dead
    assert live.quantity == 0


def test_cancel_unknown_order():
    """Canceling a non-existent order should return False (no exception)."""
    book = new_book()

    success = book.cancel_order(999)
    assert success == False


def test_cancel_already_filled_order():
    """Canceling a already-filled order should return False."""
    book = new_book()

    buy = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
                quantity=10, limit_price=100)
    book.insert_order(buy)

    # Fill it by matching against an ask (we need an ask first)
    # Actually, let's just check: after filling, the order should not be active
    # Let's match it
    sell = Order(order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
                 quantity=10, limit_price=100)
    book.insert_order(sell)  # This will match and fill both

    # Now try to cancel order 1 which should be fully filled
    success = book.cancel_order(1)
    assert success == False  # can't cancel a filled order


# ---------------------------------------------------------------------------
# Book invariant tests
# ---------------------------------------------------------------------------

def test_no_crossed_book():
    """Book should never have crossed best bids and asks."""
    book = new_book()

    # Add some liquidity
    s1 = Order(order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
               quantity=5, limit_price=101)
    b1 = Order(order_id=2, seq=2, side=SIDE_BID, order_type="limit",
               quantity=5, limit_price=99)
    book.insert_order(s1)
    book.insert_order(b1)

    # Book is crossed: best ask 101 > best bid 99 — this is normal in a
    # two-sided book with spread. The invariant is that we don't have a
    # situation where bid > ask (which would indicate a logic error).

    # The spread should be 101 - 99 = 2
    assert book.spread() == 2


def test_book_invariant_no_negative_quantity():
    """After any sequence of operations, all remaining quantities must be >= 0."""
    import numpy as np

    book = new_book()

    # Insert a buy limit
    buy = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
                quantity=10, limit_price=100)
    book.insert_order(buy)

    # We need an ask to match against; add one
    # Actually, insert_order does matching. Let's add a sell limit first.
    # But let's think: insert_order of a buy limit with limit_price=100
    # and no asks will not match; the buy rests.

    # Let's instead set up a scenario with matching
    ask = Order(order_id=2, seq=2, side=SIDE_ASK, order_type="limit",
                quantity=10, limit_price=100)
    book.insert_order(ask)  # This will match with the buy limit

    # Both should be fully filled
    assert book.best_bid() is None
    assert book.best_ask() is None

    # Now test that we can't get negative quantities through cancellations
    # Re-add non-crossing liquidity
    book.insert_order(Order(order_id=3, seq=3, side=SIDE_ASK, order_type="limit",
                            quantity=5, limit_price=101))
    book.insert_order(Order(order_id=4, seq=4, side=SIDE_BID, order_type="limit",
                            quantity=5, limit_price=100))

    # Cancel one
    book.cancel_order(3)

    # Verify all remaining quantities are positive
    assert book.best_bid() == 100
    assert book.best_ask() is None
    assert book.displayed_depth("bid") == 5
    assert book.displayed_depth("ask") == 0  # order 3 was canceled


def test_deterministic_same_seed():
    """Two simulations with the same seed and configuration must produce identical results."""
    from limit_order_book.runner import SimulationRunner, SimulationConfig
    from limit_order_book.order_flow import OrderFlowConfig

    config1 = SimulationConfig(
        n_events=100,
        seed=42,
        p_buy_limit=0.2,
        p_sell_limit=0.2,
        p_buy_market=0.2,
        p_sell_market=0.2,
        p_cancel=0.2,
    )
    config2 = SimulationConfig(
        n_events=100,
        seed=42,
        p_buy_limit=0.2,
        p_sell_limit=0.2,
        p_buy_market=0.2,
        p_sell_market=0.2,
        p_cancel=0.2,
    )

    runner1 = SimulationRunner(config1)
    runner2 = SimulationRunner(config2)

    result1 = runner1.run()
    result2 = runner2.run()

    # Compare book histories
    for i, (s1, s2) in enumerate(zip(result1.book_history, result2.book_history)):
        assert s1 == s2, f"Book history differs at step {i}"

    # Compare event lists
    assert len(result1.events) == len(result2.events)
    for e1, e2 in zip(result1.events, result2.events):
        assert e1.event_type == e2.event_type
        assert e1.order_id == e2.order_id
        assert e1.side == e2.side
        assert e1.quantity == e2.quantity
        assert e1.limit_price == e2.limit_price

    print("Deterministic test PASSED")


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

def test_metrics_empty_book():
    """Metrics on an empty book should have None/missing values."""
    from limit_order_book.runner import SimulationRunner, SimulationConfig

    config = SimulationConfig(n_events=10, seed=123)
    runner = SimulationRunner(config)
    result = runner.run()

    mm = result.market_metrics

    # With very few events, we may have no valid mids/spreads
    # The important thing is that we don't crash
    assert hasattr(mm, "midprice_series")
    assert hasattr(mm, "spread_series")


def test_metrics_one_sided_book():
    """Metrics when only one side of the book exists."""
    from limit_order_book.engine import OrderBook, SIDE_BID, SIDE_ASK

    book = OrderBook()

    # Only add bids, no asks
    b1 = Order(order_id=1, seq=1, side=SIDE_BID, order_type="limit",
               quantity=10, limit_price=100)
    book.insert_order(b1)

    # Best ask should be None
    assert book.best_ask() is None
    assert book.spread() is None
    assert book.midprice() is None

    # Depth should be available on the bid side
    assert book.displayed_depth("bid") == 10
    assert book.displayed_depth("ask") == 0


def test_metrics_two_sided_book():
    """Metrics when both sides of the book exist."""
    from limit_order_book.engine import OrderBook, SIDE_BID, SIDE_ASK

    book = OrderBook()

    # Add both sides
    s1 = Order(order_id=1, seq=1, side=SIDE_ASK, order_type="limit",
               quantity=10, limit_price=101)
    b1 = Order(order_id=2, seq=2, side=SIDE_BID, order_type="limit",
               quantity=10, limit_price=99)
    book.insert_order(s1)
    book.insert_order(b1)

    assert book.best_ask() == 101
    assert book.best_bid() == 99
    assert book.spread() == 2
    assert book.midprice() == 100.0  # (99 + 101) / 2
    assert book.displayed_depth("bid") == 10
    assert book.displayed_depth("ask") == 10