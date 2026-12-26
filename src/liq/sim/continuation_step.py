"""One staged native record, using the shared matching/accounting transition."""

from __future__ import annotations

import random
from collections.abc import Set
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from liq.core import Bar, Fill, OrderRequest

from liq.sim.continuation_context import (
    ContinuationError,
    ExecutionProfile,
    _allocate,
    _require,
)
from liq.sim.continuation_events import _apply_event, prepare_external_events
from liq.sim.continuation_state import (
    AllocatedIdentity,
    ExecutionEvent,
    ExecutionSlice,
    InputFillIdentity,
    NativeStepDelta,
    RetiredOrder,
    SimulatorContinuation,
)
from liq.sim.continuation_work import ContinuationWork, _work_scope
from liq.sim.fx import convert_to_usd
from liq.sim.simulator import Simulator, _SimulationState


@dataclass(frozen=True)
class StepCandidate:
    frontier: SimulatorContinuation
    delta: NativeStepDelta
    allocations: tuple[AllocatedIdentity, ...]
    input_fill_identities: tuple[InputFillIdentity, ...]


def advance_frontier(
    frontier: SimulatorContinuation,
    reserved: Set[UUID],
    seen: Set[UUID],
    bar: Bar,
    *,
    absolute_bar_index: int,
    next_bar_timestamp: datetime | None,
    source_exhausted: bool,
    fx_rates: dict[str, Decimal] | None,
    swap_rates: dict[str, Decimal] | None,
    execution_events: tuple[ExecutionEvent, ...] | None,
    cumulative_commissions: Decimal,
    work: ContinuationWork | None = None,
) -> StepCandidate:
    context = frontier.context
    context.validate_rates(fx_rates=fx_rates, swap_rates=swap_rates)
    _require(not frontier.halted, "Native session is halted")
    _require(isinstance(bar, Bar), "Advance requires an actual native Bar")
    cursor = frontier.cursor.advance(
        absolute_bar_index=absolute_bar_index,
        timestamp=bar.timestamp,
        next_bar_timestamp=next_bar_timestamp,
        source_exhausted=source_exhausted,
    )
    venue_only = context.execution_profile == ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE
    if venue_only:
        _require(bar.symbol == context.instrument, "Native ecology profile bar instrument mismatch")
        _require(not swap_rates, "Native ecology financing forbids swap rates")
    account = frontier.native_checkpoint.account_state
    _require(
        all(
            symbol == bar.symbol or record.net_quantity == 0
            for symbol, record in account.positions.items()
        ),
        "Missing actual mark for another held instrument",
    )
    if account.account_currency == "USD":
        try:
            convert_to_usd(Decimal(1), bar.symbol, fx_rates or {})
        except (KeyError, ArithmeticError) as error:
            raise ContinuationError("Required FX conversion is unavailable") from error
    parents = {p.order.client_order_id: deepcopy(p) for p in frontier.outstanding}
    pending = list(frontier.pending)
    active = list(frontier.active_order_ids)
    eligibility = dict(frontier.became_eligible)
    remaining_pending = []
    for admission in pending:
        if absolute_bar_index - admission.origin_bar_index >= context.min_order_delay_bars:
            _require(
                parents[admission.order_id].order.timestamp <= bar.timestamp,
                "Parent order timestamp is after the acting record",
            )
            active.append(admission.order_id)
            eligibility[admission.order_id] = True
        else:
            remaining_pending.append(admission)
    requests: list[OrderRequest] = []
    request_parents: dict[UUID, UUID] = {}
    for parent_id in active:
        parent = parents[parent_id]
        if parent.order.symbol != bar.symbol:
            continue
        children = (
            parent.children
            if parent.sliced
            else (ExecutionSlice(parent.order, parent.executed_quantity),)
        )
        for child in children:
            remaining = child.request.quantity - child.executed_quantity
            if remaining > 0:
                request = child.request.model_copy(deep=True, update={"quantity": remaining})
                requests.append(request)
                request_parents[request.client_order_id] = parent_id
    input_events = prepare_external_events(
        execution_events,
        requests,
        parents,
        active,
        bar,
        absolute_bar_index,
        frontier.native_checkpoint.provider_config.name,
        seen,
        reserved,
        context.participation,
    )
    allocations: list[AllocatedIdentity] = []
    allocated: set[UUID] = set()
    counter = frontier.identity_counter

    def allocate(purpose: str) -> UUID:
        nonlocal counter
        if work is None:
            identity = _allocate(context, counter, purpose)
        else:
            with _work_scope(work.allocate_identity(context, counter, purpose)):
                identity = _allocate(context, counter, purpose)
        _require(
            identity not in reserved and identity not in allocated, "Generated identity collision"
        )
        allocations.append(AllocatedIdentity(counter, purpose, identity))
        allocated.add(identity)
        counter += 1
        return identity

    accepted: list[ExecutionEvent] = []
    accepted_ids: set[UUID] = set()

    def observe(order: OrderRequest, fill: Fill) -> None:
        event = ExecutionEvent(
            request_parents[order.client_order_id], order.client_order_id, fill, absolute_bar_index
        )
        _apply_event(
            event,
            parents,
            active,
            bar,
            absolute_bar_index,
            frontier.native_checkpoint.provider_config.name,
            seen,
            accepted_ids,
            context.participation,
        )
        accepted.append(event)

    process_rng = random.getstate()
    try:
        simulator = Simulator.from_checkpoint(frontier.native_checkpoint)
        simulator.participation = context.participation
        runtime = _SimulationState(
            active_orders=requests, became_eligible={r.client_order_id: True for r in requests}
        )
        simulator._advance_bar(
            runtime,
            bar,
            absolute_bar_index,
            context.min_order_delay_bars,
            fx_rates,
            swap_rates,
            fill_id_factory=lambda: allocate("fill"),
            bracket_id_factory=lambda: allocate("bracket"),
            external_fills=None
            if input_events is None
            else {e.child_order_id: e.fill for e in input_events},
            on_fill=observe,
            venue_only=venue_only,
            venue_position_limit=float(context.maximum_position_exposure)
            if context.maximum_position_exposure is not None
            else None,
            strict_symbol=True,
        )
        _require(
            input_events is None or len(accepted) == len(input_events),
            "External event failed native venue/risk validation",
        )
        portfolio = runtime.portfolio_states[-1]
        if venue_only:
            _require(
                portfolio.equity > 0 and portfolio.equity.is_finite(),
                "Native ecology normalized equity is not representable",
            )
        checkpoint = simulator.to_checkpoint(context.run_id, context.config_hash)
    finally:
        random.setstate(process_rng)
    retired = []
    for parent_id in active:
        parent = parents[parent_id]
        if parent.remaining_quantity == 0:
            retired.append(RetiredOrder(parent, "filled", "filled"))
        elif parent.order.symbol == bar.symbol and parent.order.time_in_force.name == "DAY":
            retired.append(RetiredOrder(parent, "expired", "eligible-DAY-expiry"))
    retired_ids = {r.order.order.client_order_id for r in retired}
    orders = tuple(
        parents[p.order.client_order_id]
        for p in frontier.outstanding
        if p.order.client_order_id not in retired_ids
    )
    candidate = replace(
        frontier,
        native_checkpoint=checkpoint,
        cursor=cursor,
        outstanding=orders,
        pending=tuple(remaining_pending),
        active_order_ids=tuple(i for i in active if i not in retired_ids),
        became_eligible=tuple(
            (p.order.client_order_id, eligibility[p.order.client_order_id]) for p in orders
        ),
        identity_counter=counter,
        halted=runtime.halted,
    )
    delta = NativeStepDelta(
        cursor,
        tuple(accepted),
        tuple(runtime.fills),
        tuple(runtime.rejected_orders),
        portfolio,
        runtime.equity_curve[-1],
        runtime.funding_total,
        tuple(runtime.slippage_samples),
        tuple(retired),
        cumulative_commissions + sum((f.commission for f in runtime.fills), Decimal(0)),
        runtime.halted,
        len(candidate.outstanding),
        len(candidate.native_checkpoint.account_state.settlement_queue),
    )
    inputs = (
        ()
        if input_events is None
        else tuple(
            InputFillIdentity(
                e.fill.fill_id, e.parent_order_id, e.child_order_id, absolute_bar_index
            )
            for e in accepted
        )
    )
    return StepCandidate(candidate, delta, tuple(allocations), inputs)
