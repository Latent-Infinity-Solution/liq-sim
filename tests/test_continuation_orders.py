"""Pure-state continuation contracts grouped by responsibility."""

import random
from dataclasses import replace
from decimal import Decimal

import pytest

from ._continuation_support import context, continuation, order, simulator


def test_pending_order_keeps_absolute_origin_and_submission_order() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim), next_bar_index=5)
    first, second = order("first"), order("second")
    session.submit(first, origin_bar_index=4)
    session.submit(second, origin_bar_index=4)
    saved = session.snapshot()
    assert tuple(p.origin_bar_index for p in saved.pending) == (4, 4)
    assert tuple(p.order_id for p in saved.pending) == (
        first.client_order_id,
        second.client_order_id,
    )
    assert tuple(p.order for p in saved.outstanding) == (first, second)
    assert saved.cursor.next_bar_index == 5
    assert all(isinstance(key, type(first.client_order_id)) for key, _ in saved.became_eligible)


def test_duplicate_parent_refuses_without_state_change() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    parent = order("duplicate")
    session.submit(parent, origin_bar_index=0)
    before = session.snapshot()
    with pytest.raises(api.ContinuationError, match="duplicate|identity"):
        session.submit(parent, origin_bar_index=0)
    assert session.snapshot() == before


def test_explicit_slices_reserve_parent_quantity_without_clock_reset() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim), next_bar_index=5)
    parent = order("sliced")
    session.submit(parent, origin_bar_index=4, sliced=True)
    child = session.admit_slice(parent.client_order_id, quantity=Decimal("2"))
    before = session.snapshot()
    assert child.client_order_id != parent.client_order_id
    assert child.quantity == 2
    assert child.symbol == parent.symbol
    assert child.side == parent.side
    assert child.timestamp == parent.timestamp
    assert child.external_client_order_id == parent.external_client_order_id
    state = before.outstanding[0]
    assert state.order == parent
    assert state.origin_bar_index == 4
    assert state.remaining_quantity == parent.quantity
    assert state.executed_quantity == 0
    assert tuple(c.request for c in state.children) == (child,)
    with pytest.raises(api.ContinuationError, match="quantity|remaining|reserve"):
        session.admit_slice(parent.client_order_id, quantity=Decimal("2"))
    assert session.snapshot() == before


@pytest.mark.parametrize("quantity", ["0", "-1", "NaN", "Infinity"])
def test_invalid_slice_quantity_does_not_allocate_identity(quantity: str) -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    parent = order("invalid-slice")
    session.submit(parent, origin_bar_index=0, sliced=True)
    before = session.snapshot()
    with pytest.raises(api.ContinuationError, match="quantity|finite"):
        session.admit_slice(parent.client_order_id, quantity=Decimal(quantity))
    assert session.snapshot() == before


def test_slice_ids_resume_counter_and_distinguish_owners() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("owner-scoped")
    session.submit(parent, origin_bar_index=0, sliced=True)
    first = session.admit_slice(parent.client_order_id, quantity=Decimal("1"))
    saved = session.snapshot()
    restored = api.SimulatorSession.restore(saved, expected_context=declared)
    live_next = session.admit_slice(parent.client_order_id, quantity=Decimal("1"))
    resumed_next = restored.admit_slice(parent.client_order_id, quantity=Decimal("1"))
    assert live_next == resumed_next
    assert first.client_order_id != resumed_next.client_order_id
    other_sim = simulator()
    other = api.SimulatorSession.begin(other_sim, context(api, other_sim, owner="account-b"))
    other.submit(parent, origin_bar_index=0, sliced=True)
    other_first = other.admit_slice(parent.client_order_id, quantity=Decimal("1"))
    assert other_first.client_order_id != first.client_order_id


def test_invalid_residual_restore_is_atomic() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("invalid-residual")
    session.submit(parent, origin_bar_index=0, sliced=True)
    saved = session.snapshot()
    invalid = replace(saved.outstanding[0], remaining_quantity=parent.quantity + 1)
    before_rng = random.getstate()
    with pytest.raises(api.ContinuationError, match="quantity|residual|conservation"):
        api.SimulatorSession.restore(
            replace(saved, outstanding=(invalid,)), expected_context=declared
        )
    assert random.getstate() == before_rng
    assert session.snapshot() == saved


def test_cancelled_unexecuted_parent_retires_identity_without_account_change() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    parent = order("unexecuted-cancellation")
    session.submit(parent, origin_bar_index=0, sliced=True)
    before = session.snapshot()
    session.cancel(parent.client_order_id, reason="departed-owner")
    after = session.snapshot()
    assert after.native_checkpoint == before.native_checkpoint
    assert after.outstanding == after.pending == after.active_order_ids == ()
    assert len(after.retired_orders) == 1
    assert after.retired_orders[0].order.order == parent
    assert after.retired_orders[0].order.remaining_quantity == parent.quantity
    assert after.retired_orders[0].disposition == "cancelled"
    with pytest.raises(api.ContinuationError, match="duplicate|identity|retired"):
        session.submit(parent, origin_bar_index=0, sliced=True)
    assert session.snapshot() == after


def test_allocation_journal_binds_child_identity_and_counter() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    parent = order("journal")
    session.submit(parent, origin_bar_index=0, sliced=True)
    child = session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    assert len(saved.identity_allocations) == saved.identity_counter == 1
    allocation = saved.identity_allocations[0]
    assert allocation.counter == 0
    assert allocation.purpose == "slice"
    assert allocation.identity == child.client_order_id


@pytest.mark.parametrize("mutation", ["counter", "purpose", "uuid", "duplicate"])
def test_restore_refuses_corrupt_allocation_journal(mutation: str) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("bad-journal")
    session.submit(parent, origin_bar_index=0, sliced=True)
    session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    record = saved.identity_allocations[0]
    if mutation == "counter":
        invalid = replace(saved, identity_counter=10**100)
    elif mutation == "purpose":
        invalid = replace(saved, identity_allocations=(replace(record, purpose="unknown"),))
    elif mutation == "uuid":
        invalid = replace(
            saved, identity_allocations=(replace(record, identity=parent.client_order_id),)
        )
    else:
        invalid = replace(saved, identity_allocations=(record, record), identity_counter=2)
    with pytest.raises(api.ContinuationError, match="allocation|identity|counter|journal"):
        api.SimulatorSession.restore(invalid, expected_context=declared)
    assert session.snapshot() == saved


@pytest.mark.parametrize("purpose", ["slice", "fill"])
def test_generated_journal_refuses_allocations_with_no_owned_state(purpose: str) -> None:
    from liq.sim.continuation_context import _allocate

    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    saved = session.snapshot()
    record = api.AllocatedIdentity(0, purpose, _allocate(declared, 0, purpose))
    with pytest.raises(api.ContinuationError, match="allocation|identity|owned|journal"):
        api.SimulatorSession.restore(
            replace(saved, identity_counter=1, identity_allocations=(record,)),
            expected_context=declared,
        )


def test_submit_refuses_mutated_request_schema_atomically() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    before = session.snapshot()
    malformed = order("malformed-request-negative").model_copy(update={"order_type": "unsupported"})
    ambient = random.getstate()
    with pytest.raises(api.ContinuationError, match="request|schema"):
        session.submit(malformed, origin_bar_index=0)
    assert random.getstate() == ambient
    assert session.snapshot() == before
