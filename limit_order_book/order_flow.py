"""
Stochastic baseline order-flow model.

Generates independent random events for a continuous double auction simulator.
All randomness is driven by a NumPy Generator (numpy.random.Generator) for
reproducibility. Event probabilities are normalized to sum to 1.0.

Event types:
1. Buy limit arrival
2. Sell limit arrival
3. Buy market arrival
4. Sell market arrival
5. Cancellation

Order sizes and limit-price offsets are drawn from configurable distributions.
All quantities and prices are positive integers (ticks / units).

When no valid reference quote exists, a documented initial/reference price is
used. Generated orders obey all validation rules from the matching engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from time import perf_counter_ns
import numpy as np

from . import engine

# Side constants shared with the matching engine
SIDE_BID = engine.SIDE_BID
SIDE_ASK = engine.SIDE_ASK

# Event type constants
BUY_LIMIT = "buy_limit"
SELL_LIMIT = "sell_limit"
BUY_MARKET = "buy_market"
SELL_MARKET = "sell_market"
CANCELLATION = "cancellation"


# ---------------------------------------------------------------------------
# Order-flow configuration
# ---------------------------------------------------------------------------

@dataclass
class OrderFlowConfig:
    """Configuration for the stochastic order-flow baseline.

    Parameters are probabilities (per event draw) for each of the 5 event types.
    All probabilities must be non-negative and the sum must be >= 0; they are
    normalized to sum to 1.0 internally.
    """

    p_buy_limit: float = 0.2
    p_sell_limit: float = 0.2
    p_buy_market: float = 0.2
    p_sell_market: float = 0.2
    p_cancel: float = 0.2

    # Order-size distributions (sample from these when an order arrives)
    # Defaults: most orders are small; occasional larger orders.
    size_distribution: str = "geometric"  # "geometric", "uniform", "constant"
    size_param: float = 1.0  # parameter for the chosen distribution (mean quantity)

    # Limit-price offset distributions (ticks relative to best quote or reference)
    # For a limit order, the price is reference_price + offset (buy: offset <= 0,
    # sell: offset >= 0). Offset is drawn from these distributions.
    offset_distribution: str = "uniform"  # "uniform", "geometric", "constant"
    offset_param: int = 1  # parameter for the chosen distribution

    # Reference price: used when no market quotes exist yet.
    # If None, the first order's price becomes the reference.
    reference_price: Optional[int] = None

    # Cancellation: which order IDs are eligible for cancellation?
    # "active_only" — only from currently active (non-filled) orders.
    # "all" — from all orders ever generated in this simulation.
    cancellation_target: str = "active_only"

    # Seed for reproducibility
    seed: Optional[int] = None

    def __post_init__(self):
        probs = [
            self.p_buy_limit,
            self.p_sell_limit,
            self.p_buy_market,
            self.p_sell_market,
            self.p_cancel,
        ]
        total = sum(probs)
        if total <= 0:
            raise ValueError("Sum of event probabilities must be > 0")
        # Normalize
        self._probs = [p / total for p in probs]


# ---------------------------------------------------------------------------
# Order size helpers
# ---------------------------------------------------------------------------

def _sample_order_size(
    config: OrderFlowConfig,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample a positive integer quantity from the configured size distribution."""
    if config.size_distribution == "constant":
        return max(1, int(config.size_param))
    elif config.size_distribution == "uniform":
        # Uniform integer in [1, size_param]
        rng = rng if rng is not None else np.random.default_rng()
        return max(1, int(rng.integers(1, int(config.size_param) + 1)))
    elif config.size_distribution == "geometric":
        # Geometric: P(X=k) = (1-p)^(k-1) * p
        # We use numpy's geometric: number of failures before first success
        p = 0.5  # success probability; mean = 1/p = 2
        rng = rng if rng is not None else np.random.default_rng()
        k = int(rng.geometric(p=p)) + 1  # +1 so minimum is 1
        return k
    else:
        raise ValueError(f"Unknown size_distribution: {config.size_distribution}")


# ---------------------------------------------------------------------------
# Limit-price offset helpers
# ---------------------------------------------------------------------------

def _sample_limit_offset(
    config: OrderFlowConfig,
    side: str,
    reference_price: int,
    best_quote: int,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample a limit-price offset for a new limit order.

    For a buy limit: price = reference_price + offset, where offset <= 0
    and price <= best_quote (if best_quote exists). We draw a non-positive
    offset from the configured distribution.

    For a sell limit: price = reference_price + offset, where offset >= 0
    and price >= best_quote (if best_quote exists). We draw a non-negative
    offset.

    If no valid reference quote exists, reference_price is used as-is.
    """
    rng = rng if rng is not None else np.random.default_rng()
    # Draw raw offset based on distribution
    if config.offset_distribution == "constant":
        offset_val = config.offset_param
    elif config.offset_distribution == "uniform":
        # Uniform integer offset in [-offset_param, offset_param]
        if side == "bid":  # buy limit: offset <= 0
            # Draw from [ -offset_param, 0 ]
            offset_val = int(rng.integers(-config.offset_param, 1))
        else:  # sell limit: offset >= 0
            offset_val = int(rng.integers(0, config.offset_param + 1))
    elif config.offset_distribution == "geometric":
        # Geometric draws positive values; we negate for buys.
        p = 0.5
        k = int(rng.geometric(p=p)) + 1  # >= 1
        if side == "bid":
            offset_val = -k
        else:
            offset_val = k
    else:
        raise ValueError(f"Unknown offset_distribution: {config.offset_distribution}")

    # Apply reference-price and best-quote constraints
    if side == "bid":
        # Buy limit: final price <= reference_price and <= best_quote
        if best_quote is not None:
            max_allowed = min(reference_price, best_quote)
            price = reference_price + offset_val
            # If the drawn price is too high, clamp to the maximum allowed
            if price > max_allowed:
                price = max_allowed
                offset_val = price - reference_price
        else:
            price = reference_price + offset_val
    else:
        # Sell limit: final price >= reference_price and >= best_quote
        if best_quote is not None:
            min_allowed = max(reference_price, best_quote)
            price = reference_price + offset_val
            if price < min_allowed:
                price = min_allowed
                offset_val = price - reference_price
        else:
            price = reference_price + offset_val

    # Ensure price is a positive integer
    price = max(1, price)
    return price


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

@dataclass
class OrderEvent:
    """Represents a single order-flow event.

    Attributes:
        time_index: monotonically increasing integer identifying the event order.
        event_type: one of BUY_LIMIT, SELL_LIMIT, BUY_MARKET, SELL_MARKET, CANCELLATION.
        order_id: unique identifier for the order (None for cancellation events that
                  don't create a new order).
        side: "bid" or "ask" (None for cancellation).
        order_type: "limit" or "market".
        quantity: order quantity (units).
        limit_price: limit price in ticks (None for market orders).
    """
    time_index: int
    event_type: str
    order_id: Optional[int] = None
    side: Optional[str] = None
    order_type: Optional[str] = None
    quantity: int = 0
    limit_price: Optional[int] = None
    status: str = "rejected"
    reason: Optional[str] = None
    latency_ns: int = 0


@dataclass
class OrderFlowResult:
    """Result from running the order-flow generator for N events.

    Contains the sequence of events, any fills that occurred (from matching),
    and the final book state.
    """
    events: List[OrderEvent]
    fills: List = field(default_factory=list)
    final_book_state: Optional[Dict] = None


# ---------------------------------------------------------------------------
# Event generator
# ---------------------------------------------------------------------------

class StochasticOrderFlow:
    """Baseline event generator with configurable independent random draws.

    Usage:
        flow = StochasticOrderFlow(config)
        result = flow.run(n_events, initial_book)
    """

    def __init__(self, config: OrderFlowConfig):
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        # Track order IDs generated so we can cancel them later if needed
        self._generated_order_ids: set[int] = set()

    def _sample_event_type(self) -> str:
        """Draw exactly one event type according to normalized probabilities."""
        r = self._rng.random()
        cumulative = 0.0
        for event_type, prob in zip(
            [BUY_LIMIT, SELL_LIMIT, BUY_MARKET, SELL_MARKET, CANCELLATION],
            self.config._probs,
        ):
            cumulative += prob
            if r < cumulative:
                return event_type
        # Fallback (shouldn't reach due to normalization)
        return BUY_LIMIT

    def _draw_order_side(self) -> str:
        """Randomly draw a side with equal probability."""
        return self._rng.choice([SIDE_BID, SIDE_ASK])

    def run(
        self,
        n_events: int,
        book: Optional[engine.OrderBook] = None,
    ) -> OrderFlowResult:
        """Run the stochastic order flow for N events.

        Args:
            n_events: number of events to generate.
            book: optional existing OrderBook to match against; if None, a new one
                  is created internally.

        Returns:
            OrderFlowResult containing events, fills, and final book state.
        """
        if book is None:
            book = engine.OrderBook()

        events: List[OrderEvent] = []
        fills: List = []

        reference_price = self.config.reference_price
        # If no reference price set yet, we'll derive it from the first order.
        ref_first = False

        for t in range(n_events):
            event_type = self._sample_event_type()

            if event_type == CANCELLATION:
                # Cancellation event
                # Select from active orders; handle empty book gracefully
                if book.active_order_ids():
                    target_id = int(self._rng.choice(list(book.active_order_ids())))
                    started = perf_counter_ns()
                    success = book.cancel_order(target_id)
                    latency_ns = perf_counter_ns() - started
                    # Record the event regardless of success
                    ev = OrderEvent(
                        time_index=t,
                        event_type=CANCELLATION,
                        order_id=target_id,
                        side=None,
                        order_type=None,
                        quantity=0,
                        limit_price=None,
                        status="cancelled" if success else "rejected",
                        reason=None if success else "inactive_order",
                        latency_ns=latency_ns,
                    )
                    events.append(ev)
                    # Record a fill record indicating the cancellation
                    fills.append(
                        {
                            "aggressor_order_id": target_id,
                            "resting_order_id": target_id,
                            "price": book.midprice() or 0,
                            "quantity": 0,
                            "time_index": t,
                            "is_cancellation": True,
                        }
                    )
                else:
                    # Empty book of active orders
                    ev = OrderEvent(
                        time_index=t,
                        event_type=CANCELLATION,
                        order_id=None,
                        side=None,
                        order_type=None,
                        quantity=0,
                        limit_price=None,
                        status="rejected",
                        reason="no_active_orders",
                        latency_ns=0,
                    )
                    events.append(ev)

            else:
                # Order arrival event
                # Determine reference price and best quote for this event
                if reference_price is None:
                    # First order sets the reference; use documented default 100
                    if not ref_first:
                        reference_price = 100
                        ref_first = True
                    else:
                        reference_price = 100  # documented initial reference price

                best_ask = book.best_ask()
                best_bid = book.best_bid()

                quantity = _sample_order_size(self.config, self._rng)

                if event_type == BUY_LIMIT:
                    price = _sample_limit_offset(
                        self.config,
                        SIDE_BID,
                        reference_price,
                        best_ask if best_ask is not None else reference_price,
                        self._rng,
                    )
                    ev = OrderEvent(
                        time_index=t,
                        event_type=BUY_LIMIT,
                        side=SIDE_BID,
                        order_type="limit",
                        quantity=quantity,
                        limit_price=price,
                    )
                    # Create an Order and let the engine match it
                    order = engine.Order(
                        order_id=0,  # will be assigned by engine
                        seq=t,
                        side=SIDE_BID,
                        order_type="limit",
                        quantity=quantity,
                        limit_price=price,
                    )
                    started = perf_counter_ns()
                    fills.extend(
                        _fill_to_dict(fill)
                        for fill in self.book_insert_order(book, order)
                    )
                    latency_ns = perf_counter_ns() - started
                    # The engine assigns order_id during insert_order
                    ev.order_id = order.order_id
                    ev.status = order.status
                    ev.reason = order.rejection_reason
                    ev.latency_ns = latency_ns
                    events.append(ev)

                elif event_type == SELL_LIMIT:
                    price = _sample_limit_offset(
                        self.config,
                        SIDE_ASK,
                        reference_price,
                        best_bid if best_bid is not None else reference_price,
                        self._rng,
                    )
                    ev = OrderEvent(
                        time_index=t,
                        event_type=SELL_LIMIT,
                        side=SIDE_ASK,
                        order_type="limit",
                        quantity=quantity,
                        limit_price=price,
                    )
                    order = engine.Order(
                        order_id=0,
                        seq=t,
                        side=SIDE_ASK,
                        order_type="limit",
                        quantity=quantity,
                        limit_price=price,
                    )
                    started = perf_counter_ns()
                    fills.extend(
                        _fill_to_dict(fill)
                        for fill in self.book_insert_order(book, order)
                    )
                    latency_ns = perf_counter_ns() - started
                    ev.order_id = order.order_id
                    ev.status = order.status
                    ev.reason = order.rejection_reason
                    ev.latency_ns = latency_ns
                    events.append(ev)

                elif event_type == BUY_MARKET:
                    quantity = _sample_order_size(self.config, self._rng)
                    ev = OrderEvent(
                        time_index=t,
                        event_type=BUY_MARKET,
                        side=SIDE_BID,
                        order_type="market",
                        quantity=quantity,
                    )
                    order = engine.Order(
                        order_id=0,
                        seq=t,
                        side=SIDE_BID,
                        order_type="market",
                        quantity=quantity,
                    )
                    started = perf_counter_ns()
                    fills.extend(
                        _fill_to_dict(fill)
                        for fill in self.book_insert_order(book, order)
                    )
                    latency_ns = perf_counter_ns() - started
                    ev.order_id = order.order_id
                    ev.status = order.status
                    ev.reason = order.rejection_reason
                    ev.latency_ns = latency_ns
                    events.append(ev)

                elif event_type == SELL_MARKET:
                    quantity = _sample_order_size(self.config, self._rng)
                    ev = OrderEvent(
                        time_index=t,
                        event_type=SELL_MARKET,
                        side=SIDE_ASK,
                        order_type="market",
                        quantity=quantity,
                    )
                    order = engine.Order(
                        order_id=0,
                        seq=t,
                        side=SIDE_ASK,
                        order_type="market",
                        quantity=quantity,
                    )
                    started = perf_counter_ns()
                    fills.extend(
                        _fill_to_dict(fill)
                        for fill in self.book_insert_order(book, order)
                    )
                    latency_ns = perf_counter_ns() - started
                    ev.order_id = order.order_id
                    ev.status = order.status
                    ev.reason = order.rejection_reason
                    ev.latency_ns = latency_ns
                    events.append(ev)

            # Snapshot book state after each event
            # (callers can access book_history via the runner)

        result = OrderFlowResult(
            events=events,
            fills=fills,
            final_book_state=book.snapshot(),
        )
        return result

    @staticmethod
    def book_insert_order(
        book: engine.OrderBook,
        order: engine.Order,
    ) -> List[engine.Fill]:
        """Insert an order into the book, performing immediate matching."""
        return book.insert_order(order)


def _fill_to_dict(fill: engine.Fill) -> Dict:
    """Convert an engine fill to the public result representation."""
    return {
        "aggressor_order_id": fill.aggressor_order_id,
        "resting_order_id": fill.resting_order_id,
        "price": fill.price,
        "quantity": fill.quantity,
        "time_index": fill.time_index,
        "aggressor_side": fill.aggressor_side,
        "reference_price": fill.reference_price,
        "slippage": fill.slippage,
    }