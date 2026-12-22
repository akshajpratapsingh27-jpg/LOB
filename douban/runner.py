"""Simulation runner for the continuous double auction."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Dict, List, Optional

import numpy as np

from . import engine
from . import metrics
from . import order_flow


SIDE_BID = engine.SIDE_BID
SIDE_ASK = engine.SIDE_ASK


@dataclass
class SimulationConfig:
    """Configuration for a single simulation run."""

    n_events: int = 1000
    seed: Optional[int] = 42
    p_buy_limit: float = 0.2
    p_sell_limit: float = 0.2
    p_buy_market: float = 0.2
    p_sell_market: float = 0.2
    p_cancel: float = 0.2
    size_distribution: str = "geometric"
    size_param: float = 1.0
    offset_distribution: str = "uniform"
    offset_param: int = 1
    reference_price: Optional[int] = None
    cancellation_target: str = "active_only"

    def __post_init__(self) -> None:
        if self.n_events < 0:
            raise ValueError("n_events must be non-negative")
        if self.reference_price is not None and self.reference_price < 1:
            raise ValueError("reference_price must be positive")
        if self.cancellation_target not in {"active_only", "all"}:
            raise ValueError("cancellation_target must be 'active_only' or 'all'")


@dataclass
class SimulationResult:
    """Structured result from a simulation run."""

    events: List[order_flow.OrderEvent]
    fills: List[dict] = field(default_factory=list)
    market_metrics: object = field(default_factory=dict)
    final_book_state: Optional[Dict] = None
    book_history: List[Dict] = field(default_factory=list)


class SimulationRunner:
    """Run a seeded simulation of the continuous double auction."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self.of_config = order_flow.OrderFlowConfig(
            p_buy_limit=config.p_buy_limit,
            p_sell_limit=config.p_sell_limit,
            p_buy_market=config.p_buy_market,
            p_sell_market=config.p_sell_market,
            p_cancel=config.p_cancel,
            size_distribution=config.size_distribution,
            size_param=config.size_param,
            offset_distribution=config.offset_distribution,
            offset_param=config.offset_param,
            reference_price=config.reference_price,
            cancellation_target=config.cancellation_target,
            seed=config.seed,
        )
        self.of = order_flow.StochasticOrderFlow(self.of_config)
        self.book = engine.OrderBook()
        self._reference_price = config.reference_price or 100

    def _process_event(
        self,
        t: int,
        event_type: str,
        of_config: order_flow.OrderFlowConfig,
    ) -> Optional[dict]:
        """Process one event and return its public event/fill information."""
        if event_type == order_flow.CANCELLATION:
            active_ids = self.book.active_order_ids()
            if not active_ids:
                return {
                    "time": t,
                    "event_type": event_type,
                    "order_id": None,
                    "success": False,
                    "status": "rejected",
                    "reason": "no_active_orders",
                    "latency_ns": 0,
                }
            target_id = int(self._rng.choice(active_ids))
            started = perf_counter_ns()
            success = self.book.cancel_order(target_id)
            latency_ns = perf_counter_ns() - started
            return {
                "time": t,
                "event_type": event_type,
                "order_id": target_id,
                "success": success,
                "status": "cancelled" if success else "rejected",
                "reason": None if success else "inactive_order",
                "latency_ns": latency_ns,
            }

        quantity = order_flow._sample_order_size(of_config, self._rng)
        best_ask = self.book.best_ask()
        best_bid = self.book.best_bid()

        if event_type == order_flow.BUY_LIMIT:
            price = order_flow._sample_limit_offset(
                of_config,
                SIDE_BID,
                self._reference_price,
                best_ask if best_ask is not None else self._reference_price,
                self._rng,
            )
            order = engine.Order(
                order_id=0,
                seq=t,
                side=SIDE_BID,
                order_type="limit",
                quantity=quantity,
                limit_price=price,
            )
        elif event_type == order_flow.SELL_LIMIT:
            price = order_flow._sample_limit_offset(
                of_config,
                SIDE_ASK,
                self._reference_price,
                best_bid if best_bid is not None else self._reference_price,
                self._rng,
            )
            order = engine.Order(
                order_id=0,
                seq=t,
                side=SIDE_ASK,
                order_type="limit",
                quantity=quantity,
                limit_price=price,
            )
        elif event_type == order_flow.BUY_MARKET:
            order = engine.Order(
                order_id=0,
                seq=t,
                side=SIDE_BID,
                order_type="market",
                quantity=quantity,
            )
        elif event_type == order_flow.SELL_MARKET:
            order = engine.Order(
                order_id=0,
                seq=t,
                side=SIDE_ASK,
                order_type="market",
                quantity=quantity,
            )
        else:
            raise ValueError(f"Unknown event type: {event_type}")

        started = perf_counter_ns()
        fills = self.book.insert_order(order)
        latency_ns = perf_counter_ns() - started
        result = {
            "time": t,
            "event_type": event_type,
            "side": order.side,
            "order_type": order.order_type,
            "order_id": order.order_id,
            "quantity": quantity,
            "limit_price": order.limit_price,
            "filled": order.filled,
            "rest": order.rest,
            "status": order.status,
            "reason": order.rejection_reason,
            "latency_ns": latency_ns,
            "fills": [
                {
                    "aggressor_order_id": fill.aggressor_order_id,
                    "resting_order_id": fill.resting_order_id,
                    "aggressor_side": order.side,
                    "price": fill.price,
                    "quantity": fill.quantity,
                    "time_index": fill.time_index,
                    "aggressor_side": fill.aggressor_side,
                    "reference_price": fill.reference_price,
                    "slippage": fill.slippage,
                }
                for fill in fills
            ],
        }
        return result

    def run(self) -> SimulationResult:
        """Run the configured number of events."""
        events: List[order_flow.OrderEvent] = []
        all_fills: List[dict] = []
        book_history: List[Dict] = []

        for t in range(self.config.n_events):
            event_type = self.of._sample_event_type()
            result = self._process_event(t, event_type, self.of_config)
            if result is None:
                continue

            events.append(
                order_flow.OrderEvent(
                    time_index=t,
                    event_type=result["event_type"],
                    order_id=result.get("order_id"),
                    side=result.get("side"),
                    order_type=result.get("order_type"),
                    quantity=result.get("quantity", 0),
                    limit_price=result.get("limit_price"),
                    status=result.get("status", "rejected"),
                    reason=result.get("reason"),
                    latency_ns=result.get("latency_ns", 0),
                )
            )
            all_fills.extend(result.get("fills", []))

            snapshot = self.book.snapshot()
            snapshot["time"] = t
            book_history.append(snapshot)

        result = SimulationResult(
            events=events,
            fills=all_fills,
            final_book_state=self.book.snapshot(),
            book_history=book_history,
        )
        result.market_metrics = metrics.compute_metrics_from_result(result)
        return result
