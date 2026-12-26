"""Validated complete-child event transitions and supplied-event preflight."""

from __future__ import annotations

from collections.abc import Set
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from liq.core import Bar, OrderRequest

from liq.sim.config import ParticipationConfig
from liq.sim.continuation_context import (
    _index,
    _require,
    _utc,
)
from liq.sim.continuation_state import (
    ExecutionEvent,
    OutstandingOrder,
)


def _apply_event(
    event: ExecutionEvent,
    parents: dict[UUID, OutstandingOrder],
    active: list[UUID],
    bar: Bar,
    index: int,
    provider: str,
    seen: Set[UUID],
    new_seen: set[UUID],
    participation: ParticipationConfig | None = None,
) -> None:
    fill = event.fill
    _require(fill.fill_id not in seen and fill.fill_id not in new_seen, "Duplicate seen fill event")
    _require(
        event.parent_order_id in active and event.parent_order_id in parents,
        "Unknown or ineligible parent event identity",
    )
    parent = parents[event.parent_order_id]
    children = list(parent.children)
    child_index = next(
        (
            i
            for i, child in enumerate(children)
            if child.request.client_order_id == event.child_order_id
        ),
        None,
    )
    if parent.sliced:
        _require(child_index is not None, "Unknown admitted child event identity")
        assert child_index is not None
        remaining = children[child_index].request.quantity - children[child_index].executed_quantity
    else:
        _require(
            event.child_order_id == parent.order.client_order_id,
            "Whole-order event identity mismatch",
        )
        remaining = parent.remaining_quantity
    _require(
        fill.client_order_id == event.child_order_id
        and fill.symbol == parent.order.symbol
        and fill.symbol == bar.symbol
        and fill.side == parent.order.side
        and fill.provider == provider,
        "Fill parent/child/provider payload mismatch",
    )
    _require(
        _index(event.absolute_bar_index)
        and event.absolute_bar_index == index
        and isinstance(fill.timestamp, datetime)
        and _utc(fill.timestamp)
        and fill.timestamp == bar.timestamp
        and parent.order.timestamp <= bar.timestamp,
        "Fill time/cursor/eligibility mismatch",
    )
    _require(
        all(
            isinstance(v, Decimal) and v.is_finite()
            for v in (fill.quantity, fill.price, fill.commission)
        )
        and 0 < fill.quantity <= remaining
        and fill.quantity <= parent.remaining_quantity
        and fill.price > 0
        and fill.commission >= 0,
        "Invalid fill quantity/price/commission or overfill",
    )
    _require(
        fill.slippage is None or isinstance(fill.slippage, Decimal) and fill.slippage.is_finite(),
        "Invalid fill slippage",
    )
    if participation is None:
        complete = fill.quantity == remaining
        flag_ok = fill.is_partial is None or type(fill.is_partial) is bool and not fill.is_partial
    else:
        complete = fill.quantity <= participation.rate * bar.volume
        flag_ok = type(fill.is_partial) is bool and fill.is_partial == (fill.quantity < remaining)
    _require(complete and flag_ok, "Unsupported incomplete child or partial-flag event")
    if child_index is not None:
        child = children[child_index]
        children[child_index] = replace(
            child, executed_quantity=child.executed_quantity + fill.quantity
        )
    parents[event.parent_order_id] = replace(
        parent,
        executed_quantity=parent.executed_quantity + fill.quantity,
        remaining_quantity=parent.remaining_quantity - fill.quantity,
        children=tuple(children),
        seen_fill_ids=parent.seen_fill_ids + (fill.fill_id,),
    )
    new_seen.add(fill.fill_id)


def prepare_external_events(
    execution_events: tuple[ExecutionEvent, ...] | None,
    requests: list[OrderRequest],
    parents: dict[UUID, OutstandingOrder],
    active: list[UUID],
    bar: Bar,
    absolute_bar_index: int,
    provider: str,
    seen: Set[UUID],
    reserved: Set[UUID],
    participation: ParticipationConfig | None = None,
) -> tuple[ExecutionEvent, ...] | None:
    """Refuse unsupported supplied events before any kernel or RNG effect."""
    input_events = execution_events
    if input_events is not None:
        _require(
            isinstance(input_events, tuple)
            and all(isinstance(e, ExecutionEvent) for e in input_events),
            "Invalid external event sequence",
        )
        _require(all(e.fill.fill_id not in seen for e in input_events), "Duplicate seen fill event")
        supplied = tuple(e.child_order_id for e in input_events)
        _require(len(set(supplied)) == len(supplied), "Duplicate child event in one record")
        _require(
            supplied == tuple(r.client_order_id for r in requests if r.client_order_id in supplied),
            "External events violate admitted request priority",
        )
        planned = dict(parents)
        planned_ids: set[UUID] = set()
        for event in input_events:
            _require(
                event.fill.fill_id not in reserved or event.fill.fill_id in seen,
                "Input fill collides with reserved identity",
            )
            _apply_event(
                event,
                planned,
                active,
                bar,
                absolute_bar_index,
                provider,
                seen,
                planned_ids,
                participation,
            )
    return input_events
