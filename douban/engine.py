"""
Matching engine for a continuous double auction.

Implements price-time priority: best price first, then earliest arrival.
Supports limit orders, market orders, and cancellations.
Partial fills are allowed. Market order remainders are canceled (not left resting).

Data structures:
- Price levels are ordered using heapq min-heaps for bids (price priority) and asks.
- Within each price level, orders are stored in a FIFO list (collections.deque)
  keyed by monotonically increasing arrival sequence numbers.
- Stale heap entries are tolerated but validated at pop time (lazy validation).
- Active orders are tracked in a dict by order_id for O(1) lookup/cancellation.

Trade semantics:
- Limit buy: matches resting sell orders at price <= limit, best price first,
  earliest arrival at that price. Any remainder rests at the limit price if it
  does not cross the opposite best quote after matching.
- Limit sell: matches resting buy orders at price >= limit, best price first,
  earliest arrival. Remainder rests if it does not cross below the opposite best quote.
- Market buy: consumes best asks; partial fill allowed; remainder canceled.
- Market sell: consumes best bids; partial fill allowed; remainder canceled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import heapq
from collections import deque


SIDE_BID = "bid"
SIDE_ASK = "ask"


@dataclass(order=True)
class Order:
    """Represents an order in the book.

    The `order_price` field uses `order_price` comparison for sorting, but we
    also need FIFO ordering within a price. The `seq` field breaks ties.
    """

    order_id: int
    seq: int
    side: str  # "bid" or "ask"
    order_type: str  # "limit", "market"
    quantity: int
    limit_price: Optional[int] = field(default=None, compare=False)
    filled: int = field(default=0, compare=False)
    rest: bool = field(default=False, compare=False)
    time_index: int = field(default=0, compare=False)
    original_quantity: int = field(default=0, compare=False)
    status: str = field(default="rejected", compare=False)
    rejection_reason: Optional[str] = field(default=None, compare=False)


@dataclass(frozen=True)
class Fill:
    """Record of a trade execution."""

    aggressor_order_id: int
    resting_order_id: int
    price: int
    quantity: int
    time_index: int
    aggressor_side: str = ""
    reference_price: Optional[float] = None
    slippage: Optional[float] = None


class PriceLevel:
    """A single price level at a given side of the book.

    Maintains FIFO order within the price using a deque of Order objects.
    """

    def __init__(self, price: int):
        self.price = price
        self.orders: deque[Order] = deque()
        self.total_quantity: int = 0

    def add_order(self, order: Order) -> None:
        self.orders.append(order)
        self.total_quantity += order.quantity

    def pop_left(self) -> Optional[Order]:
        """Remove and return the oldest order at this price level."""
        if not self.orders:
            return None
        order = self.orders.popleft()
        self.total_quantity -= order.quantity
        # If the level is now empty, clear total_quantity
        if self.total_quantity == 0:
            self.total_quantity = 0
        return order

    def peek_left(self) -> Optional[Order]:
        """Return the oldest order without removing it."""
        if not self.orders:
            return None
        return self.orders[0]


class OrderBook:
    """Central limit book with price-time priority.

    Maintains separate bid and ask sides. Each side is a dict mapping
    price -> PriceLevel. A min-heap of prices tracks active price levels
    for each side (stale entries are lazily filtered).
    """

    def __init__(self):
        # bid side: price -> PriceLevel
        self.bids: Dict[int, PriceLevel] = {}
        # ask side: price -> PriceLevel
        self.asks: Dict[int, PriceLevel] = {}
        # min-heap of bid prices (for best bid)
        self._bid_prices: List[int] = []
        # min-heap of ask prices (for best ask)
        self._ask_prices: List[int] = []
        # active orders by order_id for O(1) cancellation / fill tracking
        self.active: Dict[int, Order] = {}
        # monotonically increasing arrival sequence
        self._seq: int = 0
        # trade counter
        self._trade_seq: int = 0

    # ------------------------------------------------------------------
    # Order insertion
    # ------------------------------------------------------------------

    def insert_order(self, order: Order) -> List[Fill]:
        """Accept a new order into the book, performing immediate matching."""
        self._seq += 1
        order.seq = self._seq
        order.order_id = self._generate_order_id()
        order.time_index = self._seq
        order.original_quantity = order.quantity

        # Perform matching against the opposite side
        fills = self._match(order)

        # Store only a remainder that can rest. Fully filled and market-order
        # remainders are canceled.
        can_rest = order.order_type == "limit" and self._can_rest(order)
        if order.quantity > 0 and can_rest:
            order.rest = True
            self._rest_order(order)
            self.active[order.order_id] = order
            self._push_price_heap(order.side, order.limit_price)
        else:
            order.rest = False
            self.active.pop(order.order_id, None)
            if order.filled == 0:
                order.rejection_reason = (
                    "crossing"
                    if order.order_type == "limit" and not can_rest
                    else "no_liquidity"
                )
        _set_order_status(order)
        return fills

    def _generate_order_id(self) -> int:
        """Generate a monotonically increasing unique order ID."""
        # Use a counter based on total orders ever created; stored separately
        # to avoid collision with the internal _seq.
        # We'll keep a simple counter on the class.
        if not hasattr(self, "_order_id_counter"):
            self._order_id_counter = 0
        self._order_id_counter += 1
        return self._order_id_counter

    def _push_price_heap(self, side: str, price: Optional[int]) -> None:
        """Push price onto the appropriate heap; price may be None for market orders."""
        if price is None:
            return
        if side == SIDE_BID:
            heapq.heappush(self._bid_prices, -price)
        else:
            heapq.heappush(self._ask_prices, price)

    def _best_bid_price(self) -> Optional[int]:
        """Return the best (highest) bid price, pruning stale heap entries."""
        while self._bid_prices:
            p = -self._bid_prices[0]
            if p in self.bids and self.bids[p].total_quantity > 0:
                return p
            heapq.heappop(self._bid_prices)
        return None

    def _best_ask_price(self) -> Optional[int]:
        """Return the best (lowest) ask price, pruning stale heap entries."""
        while self._ask_prices:
            p = self._ask_prices[0]
            if p in self.asks and self.asks[p].total_quantity > 0:
                return p
            heapq.heappop(self._ask_prices)
        return None

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def _match(self, aggressor: Order) -> List[Fill]:
        """Match the aggressor order against the opposite side.

        Returns a list of Fill records.
        """
        fills: List[Fill] = []
        if aggressor.original_quantity == 0:
            aggressor.original_quantity = aggressor.quantity

        best_bid = self._best_bid_price()
        best_ask = self._best_ask_price()
        if best_bid is not None and best_ask is not None:
            reference_price: Optional[float] = (best_bid + best_ask) / 2.0
        else:
            reference_price = None

        if aggressor.side == SIDE_BID:
            # Buyer: look at asks
            opposite_side = SIDE_ASK
            opposite_book = self.asks
        else:
            # Seller: look at bids
            opposite_side = SIDE_BID
            opposite_book = self.bids

        remaining = aggressor.quantity

        while remaining > 0:
            # Ensure we have a valid best price on the opposite side
            if opposite_side == SIDE_ASK:
                bp = self._best_ask_price()
            else:
                bp = self._best_bid_price()

            if bp is None:
                # No opposing liquidity; remaining quantity is unfilled
                break

            opposite_level = opposite_book.get(bp)
            if opposite_level is None or opposite_level.total_quantity == 0:
                # Stale best price; remove it and continue
                continue

            # Get the FIFO order at this price level
            resting = opposite_level.pop_left()
            if resting is None:
                # Level became empty; clean up
                opposite_level.total_quantity = 0
                continue

            # Determine execution price
            if aggressor.order_type == "market":
                # Market orders execute at the best available price
                exec_price = bp
            else:
                # Limit order: only match if price is favorable
                limit_price = aggressor.limit_price
                if limit_price is None:
                    raise ValueError("Limit order requires a limit price")
                if aggressor.side == SIDE_BID and bp > limit_price:
                    # Bid too low — restore resting order and stop
                    # We put the order back since we popped it
                    # Actually, per spec: limit buy at price > limit shouldn't match.
                    # But we already popped it. Let's handle carefully.
                    # Restore it to the front of the level.
                    opposite_level.orders.appendleft(resting)
                    opposite_level.total_quantity += resting.quantity
                    break
                elif aggressor.side == SIDE_ASK and bp < limit_price:
                    opposite_level.orders.appendleft(resting)
                    opposite_level.total_quantity += resting.quantity
                    break
                else:
                    exec_price = bp

            # Execute fill
            exec_qty = min(remaining, resting.quantity)
            remaining -= exec_qty
            aggressor.quantity -= exec_qty
            aggressor.filled += exec_qty
            resting.quantity -= exec_qty
            self._trade_seq += 1

            fills.append(
                Fill(
                    aggressor_order_id=aggressor.order_id,
                    resting_order_id=resting.order_id,
                    price=exec_price,
                    quantity=exec_qty,
                    time_index=aggressor.time_index,
                    aggressor_side=aggressor.side,
                    reference_price=reference_price,
                    slippage=(
                        abs(exec_price - reference_price)
                        if reference_price is not None
                        else 0.0
                    ),
                )
            )

            # If resting order still has quantity, it stays at the front (FIFO)
            if resting.quantity > 0:
                opposite_level.orders.appendleft(resting)
                opposite_level.total_quantity += resting.quantity
            else:
                self.active.pop(resting.order_id, None)

        _set_order_status(aggressor)
        return fills

    def _can_rest(self, order: Order) -> bool:
        """Determine whether a limit-order remainder can rest on the book.

        A resting limit remainder must not cross the opposite best quote after
        matching completes.
        """
        limit_price = order.limit_price
        if limit_price is None:
            raise ValueError("Limit order requires a limit price")
        if order.side == SIDE_BID:
            best_ask = self._best_ask_price()
            # A bid rests only if its price <= best ask (i.e., it doesn't cross)
            if best_ask is not None and limit_price > best_ask:
                return False
        else:
            best_bid = self._best_bid_price()
            # An ask rests only if its price >= best bid
            if best_bid is not None and limit_price < best_bid:
                return False
        return True

    def _rest_order(self, order: Order) -> None:
        """Place a limit-order remainder as a resting limit order."""
        price = order.limit_price
        if price is None:
            raise ValueError("Limit order requires a limit price")
        if order.side == SIDE_BID:
            if price not in self.bids:
                self.bids[price] = PriceLevel(price)
            self.bids[price].add_order(order)
        else:
            if price not in self.asks:
                self.asks[price] = PriceLevel(price)
            self.asks[price].add_order(order)

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel_order(self, order_id: int) -> bool:
        """Cancel an active order by order_id.

        Returns True if the order was found and canceled, False otherwise.
        Does not raise; invalid IDs are silently ignored.
        """
        order = self.active.pop(order_id, None)
        if order is None:
            # Not active — may already be filled or never existed
            return False

        side = order.side
        price = order.limit_price if order.order_type == "limit" else None

        # Remove from the appropriate price level
        levels = self.bids if side == SIDE_BID else self.asks
        if price is not None and price in levels:
            level = levels[price]
            new_orders = deque()
            found = False
            for o in level.orders:
                if o.order_id == order_id:
                    found = True
                else:
                    new_orders.append(o)
            if found:
                level.orders = new_orders
                level.total_quantity -= order.quantity
                if level.total_quantity == 0:
                    del levels[price]

        return order is not None  # True if we found and removed it

    # ------------------------------------------------------------------
    # Book state queries
    # ------------------------------------------------------------------

    def best_bid(self) -> Optional[int]:
        """Best bid price, or None if no bids."""
        return self._best_bid_price()

    def best_ask(self) -> Optional[int]:
        """Best ask price, or None if no asks."""
        return self._best_ask_price()

    def spread(self) -> Optional[int]:
        """Quoted spread in ticks when both sides exist, else None."""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is not None and ask is not None:
            return ask - bid
        return None

    def midprice(self) -> Optional[float]:
        """Midprice when both sides exist: (best_bid + best_ask) / 2."""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is not None and ask is not None:
            return (bid + ask) / 2.0
        return None

    def displayed_depth(self, side: str, levels: int = 1) -> int:
        """Displayed depth at the best quote on the given side.

        Args:
            side: "bid" or "ask"
            levels: number of price levels to include (default 1 = best quote only)
        """
        if side == SIDE_BID:
            levels_dict = self.bids
        else:
            levels_dict = self.asks

        if not levels_dict:
            return 0

        # Sort prices: bids descending, asks ascending; filter out None keys
        if side == SIDE_BID:
            sorted_prices = sorted(
                (p for p in levels_dict.keys() if p is not None), reverse=True
            )[:levels]
        else:
            sorted_prices = sorted(
                (p for p in levels_dict.keys() if p is not None)
            )[:levels]

        depth = sum(levels_dict[p].total_quantity for p in sorted_prices)
        return depth

    def cumulative_depth(self, side: str, max_price: int, levels: int = 20) -> Tuple[List[int], List[int]]:
        """Cumulative depth over configurable price levels.

        Returns (price_levels, cumulative_depths) sorted toward the inside
        (bids descending, asks ascending).
        """
        if side == SIDE_BID:
            prices = sorted(
                (
                    p
                    for p in self.bids.keys()
                    if p is not None and p <= max_price
                ),
                reverse=True,
            )[:levels]
        else:
            prices = sorted(
                (
                    p
                    for p in self.asks.keys()
                    if p is not None and p <= max_price
                )
            )[:levels]

        cum = 0
        cum_list = []
        price_list = []
        for p in prices:
            cum += self.bids[p].total_quantity if side == SIDE_BID else self.asks[p].total_quantity
            cum_list.append(cum)
            price_list.append(p)
        return price_list, cum_list

    def active_order_ids(self) -> List[int]:
        """Return list of currently active order IDs."""
        return list(self.active.keys())

    def order_book(self, levels: int = 10) -> Dict[str, List[Dict[str, int]]]:
        """Return bid/ask levels with quantity and order count."""
        bid_prices = sorted(
            (
                price
                for price, level in self.bids.items()
                if level.total_quantity > 0
            ),
            reverse=True,
        )[:levels]
        ask_prices = sorted(
            price
            for price, level in self.asks.items()
            if level.total_quantity > 0
        )[:levels]
        return {
            "bids": [
                {
                    "price": price,
                    "quantity": self.bids[price].total_quantity,
                    "order_count": len(self.bids[price].orders),
                }
                for price in bid_prices
            ],
            "asks": [
                {
                    "price": price,
                    "quantity": self.asks[price].total_quantity,
                    "order_count": len(self.asks[price].orders),
                }
                for price in ask_prices
            ],
        }

    def top_of_book(self) -> Dict[str, Optional[float]]:
        """Return best quote quantities, spread, midprice, and microprice."""
        bid = self.best_bid()
        ask = self.best_ask()
        bid_quantity = self.bids[bid].total_quantity if bid is not None else 0
        ask_quantity = self.asks[ask].total_quantity if ask is not None else 0
        spread = ask - bid if bid is not None and ask is not None else None
        midprice = (bid + ask) / 2.0 if bid is not None and ask is not None else None
        total_quantity = bid_quantity + ask_quantity
        microprice = (
            (bid_quantity * ask + ask_quantity * bid) / total_quantity
            if bid is not None
            and ask is not None
            and total_quantity > 0
            else None
        )
        return {
            "best_bid": bid,
            "best_ask": ask,
            "bid_quantity": bid_quantity,
            "ask_quantity": ask_quantity,
            "spread": spread,
            "midprice": midprice,
            "microprice": microprice,
        }

    def total_traded_volume(self) -> int:
        """Total volume traded across all fills recorded so far."""
        # This is tracked externally via the simulation runner's fill records
        return 0  # placeholder; actual tracking done in runner

    def snapshot(self) -> Dict[str, object]:
        """Return a snapshot of the current book state."""
        return {
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "spread": self.spread(),
            "midprice": self.midprice(),
            "bid_depth": self.displayed_depth("bid"),
            "ask_depth": self.displayed_depth("ask"),
            "active_bids": sum(order.side == SIDE_BID for order in self.active.values()),
            "active_asks": sum(order.side == SIDE_ASK for order in self.active.values()),
            "order_book": self.order_book(),
            "top_of_book": self.top_of_book(),
        }


def _set_order_status(order: Order) -> None:
    """Set the public lifecycle status for an order."""
    if order.filled >= order.original_quantity and order.original_quantity > 0:
        order.status = "filled"
    elif order.filled > 0:
        order.status = "partially_filled"
    elif order.rest:
        order.status = "accepted"
    else:
        order.status = "rejected"