"""Complete order membership, identity ownership and execution conservation."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from liq.core import Fill

from liq.sim.continuation_context import (
    ContinuationContext,
    _index,
    _request_schema,
    _require,
    _utc,
)
from liq.sim.continuation_identities import _allocations, _input_ownership
from liq.sim.continuation_state import OutstandingOrder, SimulatorContinuation


def _membership(saved: SimulatorContinuation) -> None:
    parents = {p.order.client_order_id: p for p in saved.outstanding}
    _require(len(parents) == len(saved.outstanding), "Duplicate parent identity")
    pending_ids = tuple(p.order_id for p in saved.pending)
    active_ids = saved.active_order_ids
    _require(
        len(set(pending_ids + active_ids)) == len(pending_ids + active_ids)
        and set(pending_ids + active_ids) == set(parents),
        "Invalid pending/active membership",
    )
    _require(
        tuple(p.origin_bar_index for p in saved.pending)
        == tuple(sorted(p.origin_bar_index for p in saved.pending)),
        "Pending origins must be sorted",
    )
    for pending in saved.pending:
        _require(
            pending.origin_bar_index == parents[pending.order_id].origin_bar_index,
            "Pending origin mismatch",
        )
    eligibility = dict(saved.became_eligible)
    _require(
        len(eligibility) == len(saved.became_eligible)
        and set(eligibility) == set(parents)
        and all(type(v) is bool for v in eligibility.values()),
        "Invalid eligibility client identities",
    )
    _require(
        all(eligibility[k] for k in active_ids) and all(not eligibility[k] for k in pending_ids),
        "Eligibility/membership mismatch",
    )


def _retired(saved: SimulatorContinuation) -> tuple[OutstandingOrder, ...]:
    retired = tuple(r.order for r in saved.retired_orders)
    for record in saved.retired_orders:
        _require(
            record.disposition in ("filled", "expired", "cancelled")
            and isinstance(record.reason, str)
            and 0 < len(record.reason) <= 128,
            "Invalid retirement disposition/reason",
        )
        _require(
            (record.order.remaining_quantity == 0) == (record.disposition == "filled"),
            "Retired residual/disposition mismatch",
        )
    all_parents = saved.outstanding + retired
    all_parent_map = {p.order.client_order_id: p for p in all_parents}
    ids = set(all_parent_map)
    _require(len(ids) == len(all_parents), "Duplicate active/retired parent identity")
    return all_parents


def _residuals(
    all_parents: tuple[OutstandingOrder, ...],
    generated: dict[UUID, str],
    ids: set[UUID],
    participating: bool = False,
) -> None:
    events: set[UUID] = set()
    for parent in all_parents:
        _request_schema(parent.order)
        _require(
            _index(parent.origin_bar_index) and type(parent.sliced) is bool,
            "Invalid order origin/mode",
        )
        quantities = (parent.order.quantity, parent.executed_quantity, parent.remaining_quantity)
        _require(
            all(isinstance(q, Decimal) and q.is_finite() for q in quantities),
            "Nonfinite order quantity",
        )
        _require(
            parent.sliced
            or participating
            or parent.executed_quantity in (Decimal(0), parent.order.quantity),
            "Unsupported incomplete whole-order execution state",
        )
        _require(
            parent.executed_quantity >= 0
            and parent.remaining_quantity >= 0
            and parent.order.quantity == parent.executed_quantity + parent.remaining_quantity,
            "Residual quantity conservation mismatch",
        )
        reserved = Decimal(0)
        executed = Decimal(0)
        for child in parent.children:
            _require(
                parent.sliced and child.request.client_order_id not in ids,
                "Duplicate or invalid child identity",
            )
            _require(
                generated.get(child.request.client_order_id) == "slice",
                "Child identity missing allocation journal",
            )
            ids.add(child.request.client_order_id)
            _request_schema(child.request)
            _require(
                child.request.model_dump(mode="python", exclude={"quantity", "client_order_id"})
                == parent.order.model_dump(mode="python", exclude={"quantity", "client_order_id"}),
                "Child request payload mismatch",
            )
            _require(
                isinstance(child.executed_quantity, Decimal)
                and child.executed_quantity.is_finite()
                and (
                    0 <= child.executed_quantity <= child.request.quantity
                    if participating
                    else child.executed_quantity in (Decimal(0), child.request.quantity)
                ),
                "Invalid child quantity",
            )
            reserved += child.request.quantity - child.executed_quantity
            executed += child.executed_quantity
        _require(
            not parent.sliced or executed == parent.executed_quantity,
            "Child/parent quantity conservation mismatch",
        )
        _require(reserved <= parent.remaining_quantity, "Reserved quantity exceeds residual")
        _require(
            len(set(parent.seen_fill_ids)) == len(parent.seen_fill_ids)
            and not events.intersection(parent.seen_fill_ids),
            "Duplicate fill event identity",
        )
        events.update(parent.seen_fill_ids)


def _fill_graph(
    saved: SimulatorContinuation,
    parents: tuple[OutstandingOrder, ...],
    generated: dict[UUID, str],
    participating: bool = False,
) -> None:
    parent_map = {p.order.client_order_id: p for p in parents}
    request_parent: dict[UUID, UUID] = {}
    quantities: dict[UUID, Decimal] = {}
    request_quantities: dict[UUID, Decimal] = {}
    events: dict[UUID, list[UUID]] = {key: [] for key in parent_map}
    for parent_id, parent in parent_map.items():
        requests = tuple(c.request for c in parent.children) if parent.sliced else (parent.order,)
        for request in requests:
            _require(request.client_order_id not in request_parent, "Duplicate request ownership")
            request_parent[request.client_order_id] = parent_id
            quantities[request.client_order_id] = Decimal(0)
            request_quantities[request.client_order_id] = request.quantity
    for fill in saved.fills:
        _require(
            isinstance(fill, Fill)
            and isinstance(fill.fill_id, UUID)
            and isinstance(fill.client_order_id, UUID),
            "Invalid fill identity state",
        )
        _require(
            all(
                isinstance(v, Decimal) and v.is_finite()
                for v in (fill.quantity, fill.price, fill.commission)
            )
            and fill.quantity > 0
            and fill.price > 0
            and fill.commission >= 0,
            "Invalid fill financial scalar",
        )
        if not participating:
            _require(
                fill.is_partial is None or type(fill.is_partial) is bool and not fill.is_partial,
                "Unsupported partial child fill in complete history",
            )
        _require(
            isinstance(fill.timestamp, datetime)
            and _utc(fill.timestamp)
            and saved.cursor.last_bar_timestamp is not None
            and fill.timestamp <= saved.cursor.last_bar_timestamp
            and fill.provider == saved.native_checkpoint.provider_config.name,
            "Fill provider/time provenance mismatch",
        )
        parent_id = request_parent.get(fill.client_order_id)
        if parent_id is None:
            _require(
                generated.get(fill.client_order_id) == "bracket",
                "Fill has no admitted request provenance",
            )
        else:
            parent = parent_map[parent_id]
            residual = request_quantities[fill.client_order_id] - quantities[fill.client_order_id]
            if participating:
                _require(
                    fill.quantity <= residual
                    and type(fill.is_partial) is bool
                    and fill.is_partial == (fill.quantity < residual),
                    "Participation fill quantity or partial flag disagrees with residual",
                )
            else:
                _require(
                    quantities[fill.client_order_id] == 0 and fill.quantity == residual,
                    "Unsupported incomplete child quantity or repeated complete child event",
                )
            _require(
                fill.symbol == parent.order.symbol and fill.side == parent.order.side,
                "Fill order payload mismatch",
            )
            events[parent_id].append(fill.fill_id)
            quantities[fill.client_order_id] += fill.quantity
    for parent_id, parent in parent_map.items():
        _require(
            tuple(events[parent_id]) == parent.seen_fill_ids,
            "Parent seen event/fill provenance mismatch",
        )
        if parent.sliced:
            _require(
                all(
                    quantities[c.request.client_order_id] == c.executed_quantity
                    for c in parent.children
                ),
                "Child executed quantity disagrees with genuine fills",
            )
        else:
            _require(
                quantities[parent.order.client_order_id] == parent.executed_quantity,
                "Parent executed quantity disagrees with genuine fills",
            )


def _order_graph(saved: SimulatorContinuation, expected: ContinuationContext) -> None:
    _membership(saved)
    all_parents = _retired(saved)
    all_parent_map = {p.order.client_order_id: p for p in all_parents}
    ids = set(all_parent_map)
    generated = _allocations(saved, expected, ids)
    participating = expected.participation is not None
    _residuals(all_parents, generated, ids, participating)
    _require(
        {identity for identity, purpose in generated.items() if purpose == "slice"}
        == {child.request.client_order_id for parent in all_parents for child in parent.children},
        "Slice allocation has no owned request state",
    )
    _require(
        {identity for identity, purpose in generated.items() if purpose == "fill"}
        == {fill.fill_id for fill in saved.fills if fill.fill_id in generated},
        "Fill allocation has no owned execution state",
    )
    _input_ownership(saved, all_parent_map, generated, ids)
    _fill_graph(saved, all_parents, generated, participating)
