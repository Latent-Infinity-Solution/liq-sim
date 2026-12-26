"""Snapshot identity provenance for admitted events and contingent orders."""

from __future__ import annotations

from uuid import UUID

from liq.sim.brackets import BracketState, create_brackets
from liq.sim.continuation_context import (
    ContinuationContext,
    _allocate,
    _index,
    _request_schema,
    _require,
)
from liq.sim.continuation_state import InputFillIdentity, OutstandingOrder, SimulatorContinuation


def _allocations(
    saved: SimulatorContinuation, expected: ContinuationContext, ids: set[UUID]
) -> dict[UUID, str]:
    allocations = saved.identity_allocations
    _require(
        saved.identity_counter == len(allocations),
        "Allocation counter does not match journal length",
    )
    generated: dict[UUID, str] = {}
    for counter, record in enumerate(allocations):
        _require(
            _index(record.counter)
            and record.counter == counter
            and record.purpose in ("slice", "fill", "bracket"),
            "Invalid allocation journal counter/purpose",
        )
        _require(
            isinstance(record.identity, UUID)
            and record.identity == _allocate(expected, counter, record.purpose)
            and record.identity not in generated
            and record.identity not in ids,
            "Invalid or duplicate allocation journal identity",
        )
        generated[record.identity] = record.purpose
    return generated


def _input_ownership(
    saved: SimulatorContinuation,
    all_parent_map: dict[UUID, OutstandingOrder],
    generated: dict[UUID, str],
    ids: set[UUID],
) -> None:
    checkpoint = saved.native_checkpoint
    input_ids: dict[UUID, InputFillIdentity] = {}
    actual_fills = {fill.fill_id: fill for fill in saved.fills}
    first_index = saved.cursor.next_bar_index - len(saved.equity_curve)
    for record in saved.input_fill_identities:
        _require(
            isinstance(record.fill_id, UUID)
            and record.fill_id not in generated
            and record.fill_id not in ids
            and record.fill_id not in input_ids,
            "Duplicate or overlapping input fill identity",
        )
        _require(
            record.parent_order_id in all_parent_map
            and _index(record.absolute_bar_index)
            and record.absolute_bar_index < saved.cursor.next_bar_index,
            "Invalid input fill parent/cursor provenance",
        )
        parent = all_parent_map[record.parent_order_id]
        children = (
            {c.request.client_order_id for c in parent.children}
            if parent.sliced
            else {parent.order.client_order_id}
        )
        _require(
            record.child_order_id in children and record.fill_id in parent.seen_fill_ids,
            "Invalid input fill child/event provenance",
        )
        actual = actual_fills.get(record.fill_id)
        local_index = record.absolute_bar_index - first_index
        _require(
            actual is not None
            and actual.client_order_id == record.child_order_id
            and record.absolute_bar_index - parent.origin_bar_index
            >= saved.context.min_order_delay_bars
            and 0 <= local_index < len(saved.equity_curve)
            and actual.timestamp == saved.equity_curve[local_index][0],
            "Input fill eligibility/time/cursor provenance mismatch",
        )
        input_ids[record.fill_id] = record
    _require(
        all((generated.get(f.fill_id) == "fill") != (f.fill_id in input_ids) for f in saved.fills),
        "Fill identity ownership is unknown or overlapping",
    )
    _require(
        set(input_ids) <= {f.fill_id for f in saved.fills},
        "Input identity has no actual captured fill",
    )
    requests = {
        str(request.client_order_id): request
        for parent in all_parent_map.values()
        for request in (
            tuple(child.request for child in parent.children) if parent.sliced else (parent.order,)
        )
    }
    filled_requests = {str(fill.client_order_id): fill for fill in saved.fills}
    bracket_parents: set[str] = set()
    bracket_legs: set[UUID] = set()
    _require(isinstance(checkpoint.active_brackets, list), "Invalid active bracket state")
    for bracket in checkpoint.active_brackets:
        _require(isinstance(bracket, BracketState), "Invalid active bracket record")
        _require(
            bracket.parent_id in requests
            and bracket.parent_id in filled_requests
            and bracket.parent_id not in bracket_parents,
            "Bracket parent lacks a unique genuine filled request",
        )
        bracket_parents.add(bracket.parent_id)
        expected = create_brackets(
            filled_requests[bracket.parent_id].price,
            requests[bracket.parent_id],
            order_id_factory=lambda: UUID(int=0),
        )
        _require(
            bool(expected.stop_loss or expected.take_profit), "Bracket has no declared child legs"
        )
        for leg, declared in zip(
            (bracket.stop_loss, bracket.take_profit),
            (expected.stop_loss, expected.take_profit),
            strict=True,
        ):
            _require((leg is None) == (declared is None), "Bracket leg/declaration mismatch")
            if leg is not None and declared is not None:
                _request_schema(leg)
                _require(
                    generated.get(leg.client_order_id) == "bracket"
                    and leg.client_order_id not in bracket_legs
                    and str(leg.client_order_id) not in filled_requests,
                    "Bracket identity missing, duplicated or already consumed",
                )
                bracket_legs.add(leg.client_order_id)
                _require(
                    leg.model_dump(mode="python", exclude={"client_order_id"})
                    == declared.model_dump(mode="python", exclude={"client_order_id"}),
                    "Bracket leg differs from genuine filled child declaration",
                )
    _require(
        len({f.fill_id for f in saved.fills}) == len(saved.fills),
        "Duplicate cumulative fill identity",
    )
