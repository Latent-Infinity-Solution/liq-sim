"""Transactional native execution sessions and stable public continuation API."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from liq.core import Bar, Fill, OrderRequest, PortfolioState

from liq.sim.continuation_codec import _validate
from liq.sim.continuation_context import (
    ContinuationContext,
    ContinuationError,
    ExecutionProfile,
    _allocate,
    _fingerprint,
    _index,
    _request_schema,
    _require,
)
from liq.sim.continuation_state import (
    AllocatedIdentity,
    ContinuationCursor,
    ExecutionEvent,
    ExecutionSlice,
    InputFillIdentity,
    NativeAccountView,
    NativeOpenMark,
    NativeStepDelta,
    OutstandingOrder,
    PendingOrder,
    RetiredOrder,
    SimulatorContinuation,
)
from liq.sim.continuation_view import _current_view
from liq.sim.continuation_work import ContinuationWork, _work_scope
from liq.sim.funding_model import slippage_percentiles
from liq.sim.providers import fee_model_from_config, slippage_model_from_config
from liq.sim.simulator import RejectedOrder, SimulationResult, Simulator

__all__ = [
    "NativeOpenMark",
    "NativeAccountView",
    "AllocatedIdentity",
    "NativeStepDelta",
    "InputFillIdentity",
    "ContinuationContext",
    "ContinuationCursor",
    "ContinuationError",
    "ExecutionEvent",
    "ExecutionProfile",
    "RetiredOrder",
    "ExecutionSlice",
    "OutstandingOrder",
    "PendingOrder",
    "SimulatorContinuation",
    "SimulatorSession",
]


def _model_identity(simulator: Simulator) -> None:
    for actual, expected in (
        (simulator.fee_model, fee_model_from_config(simulator.provider_config)),
        (simulator.slippage_model, slippage_model_from_config(simulator.provider_config)),
    ):
        _require(
            type(actual) is type(expected) and vars(actual) == vars(expected),
            "Unsupported runtime model override",
        )


@dataclass
class _History:
    fills: list[Fill] = field(default_factory=list)
    equity_curve: list[tuple[datetime, Decimal]] = field(default_factory=list)
    portfolio_states: list[PortfolioState] = field(default_factory=list)
    rejected_orders: list[RejectedOrder] = field(default_factory=list)
    slippage_samples: list[float] = field(default_factory=list)
    retired_orders: list[RetiredOrder] = field(default_factory=list)
    allocations: list[AllocatedIdentity] = field(default_factory=list)
    input_fills: list[InputFillIdentity] = field(default_factory=list)
    funding: Decimal = Decimal(0)
    commissions: Decimal = Decimal(0)
    reserved_ids: set[UUID] = field(default_factory=set)
    fill_ids: set[UUID] = field(default_factory=set)


class SimulatorSession:
    """Own a live frontier and append histories only after a validated transition."""

    def __init__(
        self, saved: SimulatorContinuation, *, work: ContinuationWork | None = None
    ) -> None:
        _validate(saved, saved.context)
        saved = deepcopy(saved)
        parents = saved.outstanding + tuple(r.order for r in saved.retired_orders)
        self._history = _History(
            list(saved.fills),
            list(saved.equity_curve),
            list(saved.portfolio_states),
            list(saved.rejected_orders),
            list(saved.slippage_samples),
            list(saved.retired_orders),
            list(saved.identity_allocations),
            list(saved.input_fill_identities),
            saved.funding_charged,
            sum((f.commission for f in saved.fills), Decimal(0)),
            {p.order.client_order_id for p in parents}
            | {a.identity for a in saved.identity_allocations}
            | {i.fill_id for i in saved.input_fill_identities},
            {f.fill_id for f in saved.fills},
        )
        self._saved = replace(
            saved,
            fills=(),
            equity_curve=(),
            portfolio_states=(),
            rejected_orders=(),
            slippage_samples=(),
            retired_orders=(),
            identity_allocations=(),
            input_fill_identities=(),
            funding_charged=Decimal(0),
        )

        self._work = work

    @classmethod
    def begin(
        cls,
        simulator: Simulator,
        context: ContinuationContext,
        *,
        next_bar_index: int = 0,
        next_bar_timestamp: datetime | None = None,
        work: ContinuationWork | None = None,
    ) -> SimulatorSession:
        _require(
            simulator.current_day is None
            and simulator.trades_today == 0
            and not simulator.active_brackets
            and not simulator.kill_switch_engaged
            and simulator.account_state.last_swap_time is None,
            "Fresh begin cannot import advanced legacy runtime; restore a complete session",
        )
        _model_identity(simulator)
        _require(
            simulator.participation == context.participation,
            "Simulator participation differs from the declared context",
        )
        _require(
            _fingerprint(
                simulator,
                context.execution_profile,
                context.instrument,
                context.maximum_position_exposure,
            )
            == context.simulator_fingerprint,
            "Simulator config fingerprint mismatch",
        )
        opening = simulator.to_checkpoint(context.run_id, context.config_hash)
        opening.random_state = random.Random(simulator.config.random_seed).getstate()
        saved = SimulatorContinuation(
            1,
            context,
            ContinuationCursor(next_bar_index, None, next_bar_timestamp),
            opening,
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            Decimal(0),
            (),
            0,
            False,
        )
        return cls(saved) if work is None else cls(saved, work=work)

    @classmethod
    def restore(
        cls,
        snapshot: SimulatorContinuation,
        *,
        expected_context: ContinuationContext,
        work: ContinuationWork | None = None,
    ) -> SimulatorSession:
        _require(snapshot.context == expected_context, "Continuation context mismatch")
        return cls(snapshot) if work is None else cls(snapshot, work=work)

    def _snapshot_value(self) -> SimulatorContinuation:
        """Assemble the complete internal frontier/history without validating or detaching."""
        history = self._history
        return replace(
            self._saved,
            fills=tuple(history.fills),
            equity_curve=tuple(history.equity_curve),
            portfolio_states=tuple(history.portfolio_states),
            rejected_orders=tuple(history.rejected_orders),
            slippage_samples=tuple(history.slippage_samples),
            retired_orders=tuple(history.retired_orders),
            identity_allocations=tuple(history.allocations),
            input_fill_identities=tuple(history.input_fills),
            funding_charged=history.funding,
        )

    def snapshot(self) -> SimulatorContinuation:
        saved = self._snapshot_value()
        _validate(saved, saved.context)
        return deepcopy(saved)

    def snapshot_candidate(self) -> SimulatorContinuation:
        """Detach complete state WITHOUT validation or encoding; never install it unchecked.

        Callers must reserve serialized working bytes before passing this candidate
        to the existing validation/encoding/restore APIs. Domain-object deepcopy
        still allocates memory and is not a serialized-byte or RAM guarantee.
        """
        return deepcopy(self._snapshot_value())

    def submit(self, order: OrderRequest, *, origin_bar_index: int, sliced: bool = False) -> None:
        if self._work is None:
            _request_schema(order)
        else:
            with _work_scope(self._work.request_schema(order)):
                _request_schema(order)
        _require(
            _index(origin_bar_index) and type(sliced) is bool, "Invalid submission origin/mode"
        )
        if self._saved.context.execution_profile == ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE:
            _require(
                order.symbol == self._saved.context.instrument
                and order.time_in_force.name == "GTC",
                "Native ecology profile requires its bound instrument/GTC",
            )
        _require(
            order.client_order_id not in self._history.reserved_ids,
            "Duplicate or retired parent identity",
        )
        parent = OutstandingOrder(
            order.model_copy(deep=True),
            origin_bar_index,
            sliced,
            Decimal(0),
            order.quantity,
            (),
            (),
        )
        self._saved = replace(
            self._saved,
            outstanding=self._saved.outstanding + (parent,),
            pending=tuple(
                sorted(
                    self._saved.pending + (PendingOrder(origin_bar_index, order.client_order_id),),
                    key=lambda p: p.origin_bar_index,
                )
            ),
            became_eligible=self._saved.became_eligible + ((order.client_order_id, False),),
        )
        self._history.reserved_ids.add(order.client_order_id)

    def admit_slice(self, parent_order_id: UUID, *, quantity: Decimal) -> OrderRequest:
        parents = list(self._saved.outstanding)
        index = next(
            (i for i, p in enumerate(parents) if p.order.client_order_id == parent_order_id), None
        )
        _require(index is not None, "Unknown parent identity")
        assert index is not None
        parent = parents[index]
        _require(parent.sliced, "Parent does not admit explicit slices")
        reserved = sum(
            (c.request.quantity - c.executed_quantity for c in parent.children), Decimal(0)
        )
        _require(
            isinstance(quantity, Decimal)
            and quantity.is_finite()
            and 0 < quantity <= parent.remaining_quantity - reserved,
            "Invalid or over-reserved slice quantity",
        )
        if self._work is None:
            identity = _allocate(self._saved.context, self._saved.identity_counter, "slice")
        else:
            with _work_scope(
                self._work.allocate_identity(
                    self._saved.context, self._saved.identity_counter, "slice"
                )
            ):
                identity = _allocate(self._saved.context, self._saved.identity_counter, "slice")
        _require(identity not in self._history.reserved_ids, "Generated identity collision")
        child = parent.order.model_copy(
            deep=True, update={"client_order_id": identity, "quantity": quantity}
        )
        parents[index] = replace(
            parent, children=parent.children + (ExecutionSlice(child, Decimal(0)),)
        )
        self._saved = replace(
            self._saved,
            outstanding=tuple(parents),
            identity_counter=self._saved.identity_counter + 1,
        )
        self._history.allocations.append(
            AllocatedIdentity(self._saved.identity_counter - 1, "slice", identity)
        )
        self._history.reserved_ids.add(identity)
        return child.model_copy(deep=True)

    def cancel(self, parent_order_id: UUID, *, reason: str) -> None:
        _require(isinstance(reason, str) and 0 < len(reason) <= 128, "Invalid cancellation reason")
        parent = next(
            (p for p in self._saved.outstanding if p.order.client_order_id == parent_order_id), None
        )
        _require(parent is not None, "Unknown or retired parent identity")
        assert parent is not None
        self._saved = replace(
            self._saved,
            outstanding=tuple(
                p for p in self._saved.outstanding if p.order.client_order_id != parent_order_id
            ),
            pending=tuple(p for p in self._saved.pending if p.order_id != parent_order_id),
            active_order_ids=tuple(i for i in self._saved.active_order_ids if i != parent_order_id),
            became_eligible=tuple(
                p for p in self._saved.became_eligible if p[0] != parent_order_id
            ),
        )
        self._history.retired_orders.append(RetiredOrder(parent, "cancelled", reason))

    def current_view(self, mark: NativeOpenMark) -> NativeAccountView:
        """Value the actual next open without advancing or settling the ledger."""
        return _current_view(self._saved, self._history.commissions, mark)

    def advance(
        self,
        bar: Bar,
        *,
        absolute_bar_index: int,
        next_bar_timestamp: datetime | None = None,
        source_exhausted: bool = False,
        fx_rates: dict[str, Decimal] | None = None,
        swap_rates: dict[str, Decimal] | None = None,
        execution_events: tuple[ExecutionEvent, ...] | None = None,
    ) -> NativeStepDelta:
        from liq.sim.continuation_step import advance_frontier

        candidate = advance_frontier(
            self._saved,
            self._history.reserved_ids,
            self._history.fill_ids,
            bar,
            absolute_bar_index=absolute_bar_index,
            next_bar_timestamp=next_bar_timestamp,
            source_exhausted=source_exhausted,
            fx_rates=fx_rates,
            swap_rates=swap_rates,
            execution_events=execution_events,
            cumulative_commissions=self._history.commissions,
            **({} if self._work is None else {"work": self._work}),
        )
        delta = candidate.delta
        detached = deepcopy(delta)
        history = self._history
        history.fills.extend(delta.fills)
        history.equity_curve.append(delta.equity_point)
        history.portfolio_states.append(delta.portfolio_state)
        history.rejected_orders.extend(delta.rejected_orders)
        history.slippage_samples.extend(delta.slippage_samples)
        history.retired_orders.extend(delta.retired_orders)
        history.allocations.extend(candidate.allocations)
        history.input_fills.extend(candidate.input_fill_identities)
        history.funding += delta.funding_charged
        history.commissions = delta.cumulative_commissions
        history.reserved_ids.update(a.identity for a in candidate.allocations)
        history.fill_ids.update(f.fill_id for f in delta.fills)
        history.reserved_ids.update(f.fill_id for f in delta.fills)
        self._saved = candidate.frontier
        return detached

    def result(self) -> SimulationResult:
        h = self._history
        return deepcopy(
            SimulationResult(
                list(h.fills),
                [eq for _, eq in h.equity_curve],
                list(h.equity_curve),
                list(h.portfolio_states),
                slippage_percentiles(
                    h.slippage_samples,
                    self._saved.native_checkpoint.simulator_config.slippage_reporting.percentiles,
                ),
                h.funding,
                list(h.rejected_orders),
            )
        )
