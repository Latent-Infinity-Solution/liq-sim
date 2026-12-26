"""Typed native cursor, order/event records and complete continuation envelope."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from liq.core import Fill, OrderRequest, PortfolioState

from liq.sim.checkpoint import SimulationCheckpoint
from liq.sim.continuation_context import (
    ContinuationContext as ContinuationContext,
)
from liq.sim.continuation_context import (
    ContinuationError as ContinuationError,
)
from liq.sim.continuation_context import (
    ExecutionProfile as ExecutionProfile,
)
from liq.sim.continuation_context import (
    _index,
    _require,
    _utc,
)
from liq.sim.simulator import RejectedOrder


@dataclass(frozen=True)
class ContinuationCursor:
    next_bar_index: int
    last_bar_timestamp: datetime | None
    next_bar_timestamp: datetime | None
    source_exhausted: bool = False

    def __post_init__(self) -> None:
        _require(_index(self.next_bar_index), "Invalid absolute cursor index")
        _require(
            _utc(self.last_bar_timestamp) and _utc(self.next_bar_timestamp),
            "Cursor timestamps must be UTC",
        )
        _require(type(self.source_exhausted) is bool, "Invalid source exhaustion flag")
        _require(
            not self.source_exhausted or self.next_bar_timestamp is None,
            "Exhausted cursor has a next timestamp",
        )
        _require(
            self.last_bar_timestamp is None
            or self.next_bar_timestamp is None
            or self.next_bar_timestamp >= self.last_bar_timestamp,
            "Cursor next time precedes last time",
        )

    def advance(
        self,
        *,
        absolute_bar_index: int,
        timestamp: datetime,
        next_bar_timestamp: datetime | None = None,
        source_exhausted: bool = False,
    ) -> ContinuationCursor:
        _require(
            _index(absolute_bar_index) and absolute_bar_index == self.next_bar_index,
            "Unexpected absolute cursor index",
        )
        _require(not self.source_exhausted, "Source cursor is exhausted")
        _require(
            isinstance(timestamp, datetime) and _utc(timestamp), "Record timestamp must be UTC"
        )
        _require(
            self.last_bar_timestamp is None or timestamp >= self.last_bar_timestamp,
            "Record time precedes cursor",
        )
        _require(
            self.next_bar_timestamp is None or timestamp == self.next_bar_timestamp,
            "Record time differs from actual prefetch",
        )
        return ContinuationCursor(
            absolute_bar_index + 1, timestamp, next_bar_timestamp, source_exhausted
        )


@dataclass(frozen=True)
class ExecutionSlice:
    request: OrderRequest
    executed_quantity: Decimal


@dataclass(frozen=True)
class OutstandingOrder:
    order: OrderRequest
    origin_bar_index: int
    sliced: bool
    executed_quantity: Decimal
    remaining_quantity: Decimal
    children: tuple[ExecutionSlice, ...]
    seen_fill_ids: tuple[UUID, ...]


@dataclass(frozen=True)
class RetiredOrder:
    order: OutstandingOrder
    disposition: str
    reason: str


@dataclass(frozen=True)
class PendingOrder:
    origin_bar_index: int
    order_id: UUID


@dataclass(frozen=True)
class ExecutionEvent:
    parent_order_id: UUID
    child_order_id: UUID
    fill: Fill
    absolute_bar_index: int


@dataclass(frozen=True)
class AllocatedIdentity:
    counter: int
    purpose: str
    identity: UUID


@dataclass(frozen=True)
class InputFillIdentity:
    fill_id: UUID
    parent_order_id: UUID
    child_order_id: UUID
    absolute_bar_index: int


@dataclass(frozen=True)
class NativeOpenMark:
    symbol: str
    timestamp: datetime
    open: Decimal
    fx_rates: dict[str, Decimal]

    def __post_init__(self) -> None:
        from copy import deepcopy

        _require(isinstance(self.fx_rates, dict), "Open mark requires an explicit FX map")
        object.__setattr__(self, "fx_rates", deepcopy(self.fx_rates))


@dataclass(frozen=True)
class NativeAccountView:
    portfolio_state: PortfolioState
    cursor: ContinuationCursor
    account_currency_unit_mark: Decimal
    cumulative_commissions: Decimal
    outstanding_parent_count: int
    settlement_entry_count: int


@dataclass(frozen=True)
class NativeStepDelta:
    cursor: ContinuationCursor
    execution_events: tuple[ExecutionEvent, ...]
    fills: tuple[Fill, ...]
    rejected_orders: tuple[RejectedOrder, ...]
    portfolio_state: PortfolioState
    equity_point: tuple[datetime, Decimal]
    funding_charged: Decimal
    slippage_samples: tuple[float, ...]
    retired_orders: tuple[RetiredOrder, ...]
    cumulative_commissions: Decimal
    halted: bool
    outstanding_parent_count: int
    settlement_entry_count: int


@dataclass(frozen=True)
class SimulatorContinuation:
    schema_version: int
    context: ContinuationContext
    cursor: ContinuationCursor
    native_checkpoint: SimulationCheckpoint
    outstanding: tuple[OutstandingOrder, ...]
    pending: tuple[PendingOrder, ...]
    active_order_ids: tuple[UUID, ...]
    became_eligible: tuple[tuple[UUID, bool], ...]
    fills: tuple[Fill, ...]
    equity_curve: tuple[tuple[datetime, Decimal], ...]
    portfolio_states: tuple[PortfolioState, ...]
    rejected_orders: tuple[RejectedOrder, ...]
    funding_charged: Decimal
    slippage_samples: tuple[float, ...]
    identity_counter: int
    halted: bool
    retired_orders: tuple[RetiredOrder, ...] = ()
    identity_allocations: tuple[AllocatedIdentity, ...] = ()
    input_fill_identities: tuple[InputFillIdentity, ...] = ()

    def to_bytes(self) -> bytes:
        from liq.sim.continuation_codec import encode_continuation

        return encode_continuation(self)

    @classmethod
    def from_bytes(cls, payload: bytes) -> SimulatorContinuation:
        from liq.sim.continuation_codec import decode_continuation

        return decode_continuation(payload)
