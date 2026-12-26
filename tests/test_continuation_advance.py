"""Native advance, supplied execution events and their refusals; hand-built OHLC records."""

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

import pytest
from liq.core import Bar, Fill
from liq.core.enums import OrderSide, OrderType, TimeInForce

from liq.sim.continuation import (
    ContinuationContext,
    ContinuationError,
    ExecutionEvent,
    ExecutionProfile,
    SimulatorContinuation,
    SimulatorSession,
)

from ._continuation_support import context, continuation, order, simulator

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def bar(index: int, *, symbol: str = "AAPL", low: str = "99", high: str = "101") -> Bar:
    return Bar(
        symbol=symbol,
        timestamp=T0 + timedelta(minutes=index),
        open=Decimal(100),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(100),
        volume=Decimal(1000),
    )


def opened(**kwargs) -> SimulatorSession:
    api = continuation()
    sim = simulator()
    return SimulatorSession.begin(sim, context(api, sim), **kwargs)


def venue_session() -> SimulatorSession:
    sim = simulator()
    sim.provider_config.borrow_rate_annual = Decimal(0)
    declared = context(continuation(), sim)
    selected = ContinuationContext.for_simulator(
        sim,
        run_id=declared.run_id,
        owner_id=declared.owner_id,
        config_hash=declared.config_hash,
        source_hash=declared.source_hash,
        cost_scenario_id=declared.cost_scenario_id,
        dependency_versions=declared.dependency_versions,
        execution_profile=ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        instrument="AAPL",
        maximum_position_exposure=Decimal(str(sim.config.max_position_pct)),
    )
    return SimulatorSession.begin(sim, selected)


def supplied_fill(
    request, index: int, *, tag: str = "supplied", unvalidated: bool = False, **changes
) -> Fill:
    values = {
        "fill_id": uuid5(NAMESPACE_URL, f"fill-{tag}"),
        "client_order_id": request.client_order_id,
        "symbol": request.symbol,
        "side": request.side,
        "quantity": request.quantity,
        "price": Decimal(100),
        "commission": Decimal(0),
        "provider": "coinbase",
        "is_partial": False,
        "timestamp": bar(index).timestamp,
    }
    values.update(changes)
    # model_construct reaches values the Fill validators would already refuse.
    return Fill.model_construct(**values) if unvalidated else Fill(**values)


def event(request, index: int, **changes) -> ExecutionEvent:
    return ExecutionEvent(
        changes.pop("parent", request.client_order_id),
        changes.pop("child", request.client_order_id),
        supplied_fill(request, index, **changes),
        changes.pop("at", index),
    )


def test_whole_order_fills_after_delay_and_round_trips_through_bytes() -> None:
    session = opened()
    request = order("whole")
    session.submit(request, origin_bar_index=0)
    first = session.advance(bar(0), absolute_bar_index=0)
    assert first.fills == () and first.outstanding_parent_count == 1
    second = session.advance(bar(1), absolute_bar_index=1)
    assert len(second.fills) == 1 and second.retired_orders[0].disposition == "filled"
    assert second.cumulative_commissions == sum(f.commission for f in second.fills)
    saved = session.snapshot()
    ambient = random.getstate()
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved
    assert random.getstate() == ambient
    restored = SimulatorSession.restore(saved, expected_context=saved.context)
    assert restored.snapshot() == saved
    assert restored.result().fills == session.result().fills


def test_sliced_parent_executes_its_admitted_children() -> None:
    session = opened()
    request = order("sliced", quantity="4")
    session.submit(request, origin_bar_index=0, sliced=True)
    child = session.admit_slice(request.client_order_id, quantity=Decimal(4))
    session.advance(bar(0), absolute_bar_index=0)
    delta = session.advance(bar(1), absolute_bar_index=1)
    assert [f.client_order_id for f in delta.fills] == [child.client_order_id]
    assert session.snapshot().retired_orders[0].disposition == "filled"


def test_unfilled_day_order_expires_on_its_first_eligible_record() -> None:
    session = opened()
    day = order("day").model_copy(
        update={
            "order_type": OrderType.LIMIT,
            "limit_price": Decimal(50),
            "time_in_force": TimeInForce.DAY,
        }
    )
    session.submit(day, origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    delta = session.advance(bar(1), absolute_bar_index=1)
    assert delta.fills == ()
    assert [(r.disposition, r.reason) for r in delta.retired_orders] == [
        ("expired", "eligible-DAY-expiry")
    ]
    assert delta.outstanding_parent_count == 0


def test_resting_gtc_order_for_another_symbol_is_left_untouched() -> None:
    session = opened()
    other = order("other").model_copy(update={"symbol": "MSFT"})
    session.submit(other, origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    delta = session.advance(bar(1), absolute_bar_index=1)
    assert delta.fills == () and delta.outstanding_parent_count == 1


def test_supplied_complete_event_is_applied_and_journaled() -> None:
    session = opened()
    request = order("supplied")
    session.submit(request, origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    supplied = event(request, 1)
    delta = session.advance(bar(1), absolute_bar_index=1, execution_events=(supplied,))
    assert delta.execution_events == (supplied,)
    saved = session.snapshot()
    assert [i.fill_id for i in saved.input_fill_identities] == [supplied.fill.fill_id]
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved


def test_supplied_event_for_an_admitted_slice_is_applied() -> None:
    session = opened()
    request = order("supplied-slice", quantity="2")
    session.submit(request, origin_bar_index=0, sliced=True)
    child = session.admit_slice(request.client_order_id, quantity=Decimal(2))
    session.advance(bar(0), absolute_bar_index=0)
    supplied = event(child, 1, parent=request.client_order_id)
    delta = session.advance(bar(1), absolute_bar_index=1, execution_events=(supplied,))
    assert len(delta.execution_events) == 1


def test_empty_supplied_sequence_is_not_the_same_as_none() -> None:
    session = opened()
    request = order("empty")
    session.submit(request, origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    delta = session.advance(bar(1), absolute_bar_index=1, execution_events=())
    assert delta.fills == () and delta.execution_events == ()


def _primed(quantity: str = "3", *, sliced: bool = False):
    session = opened()
    request = order("primed", quantity=quantity)
    session.submit(request, origin_bar_index=0, sliced=sliced)
    session.advance(bar(0), absolute_bar_index=0)
    return session, request


REFUSED_EVENTS = {
    "not_a_tuple": lambda r: [event(r, 1)],
    "not_events": lambda r: ("x",),
    "duplicate_child": lambda r: (event(r, 1), event(r, 1, tag="second")),
    "unknown_parent": lambda r: (event(r, 1, parent=uuid5(NAMESPACE_URL, "nobody")),),
    "whole_child_mismatch": lambda r: (event(r, 1, child=uuid5(NAMESPACE_URL, "nobody")),),
    "wrong_symbol": lambda r: (event(r, 1, symbol="MSFT"),),
    "wrong_side": lambda r: (event(r, 1, side=OrderSide.SELL),),
    "wrong_provider": lambda r: (event(r, 1, provider="other"),),
    "wrong_index": lambda r: (event(r, 1, at=5),),
    "wrong_time": lambda r: (event(r, 1, timestamp=bar(3).timestamp),),
    "overfill": lambda r: (event(r, 1, quantity=Decimal(9)),),
    "zero_price": lambda r: (event(r, 1, price=Decimal(0), unvalidated=True),),
    "negative_commission": lambda r: (event(r, 1, commission=Decimal(-1), unvalidated=True),),
    "incomplete": lambda r: (event(r, 1, quantity=Decimal(1)),),
    "partial_flag": lambda r: (event(r, 1, is_partial=True),),
    "nonfinite_slippage": lambda r: (event(r, 1, slippage=Decimal("NaN"), unvalidated=True),),
}


@pytest.mark.parametrize("name", REFUSED_EVENTS)
def test_unsupported_supplied_events_are_refused_without_changing_state(name: str) -> None:
    session, request = _primed()
    before = session.snapshot()
    ambient = random.getstate()
    with pytest.raises(ContinuationError):
        session.advance(
            bar(1), absolute_bar_index=1, execution_events=REFUSED_EVENTS[name](request)
        )
    assert session.snapshot() == before
    assert random.getstate() == ambient


def test_supplied_event_for_a_seen_fill_is_refused() -> None:
    session, request = _primed()
    session.advance(bar(1), absolute_bar_index=1, execution_events=(event(request, 1),))
    with pytest.raises(ContinuationError, match="Duplicate|Unknown|ineligible"):
        session.advance(bar(2), absolute_bar_index=2, execution_events=(event(request, 2),))


def test_supplied_event_may_not_reuse_a_reserved_identity() -> None:
    session, request = _primed()
    with pytest.raises(ContinuationError, match="reserved"):
        session.advance(
            bar(1),
            absolute_bar_index=1,
            execution_events=(event(request, 1, fill_id=request.client_order_id),),
        )


def test_slice_event_with_unknown_child_or_overfilled_child_is_refused() -> None:
    session, request = _primed("4", sliced=True)
    child = session.admit_slice(request.client_order_id, quantity=Decimal(4))
    with pytest.raises(ContinuationError, match="priority"):
        session.advance(
            bar(1),
            absolute_bar_index=1,
            execution_events=(event(request, 1, child=uuid5(NAMESPACE_URL, "ghost")),),
        )
    with pytest.raises(ContinuationError, match="overfill|quantity"):
        session.advance(
            bar(1),
            absolute_bar_index=1,
            execution_events=(
                event(child, 1, parent=request.client_order_id, quantity=Decimal(9)),
            ),
        )


def test_events_must_follow_admitted_request_priority() -> None:
    session = opened()
    first, second = order("first"), order("second")
    session.submit(first, origin_bar_index=0)
    session.submit(second, origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    with pytest.raises(ContinuationError, match="priority"):
        session.advance(
            bar(1),
            absolute_bar_index=1,
            execution_events=(event(second, 1, tag="b"), event(first, 1, tag="a")),
        )


def test_halted_session_refuses_to_advance() -> None:
    session, _ = _primed()
    session._saved = type(session._saved)(**{**session._saved.__dict__, "halted": True})
    with pytest.raises(ContinuationError, match="halted"):
        session.advance(bar(1), absolute_bar_index=1)


def test_advance_requires_a_native_bar_and_the_next_absolute_index() -> None:
    session = opened()
    with pytest.raises(ContinuationError, match="actual native Bar"):
        session.advance(object(), absolute_bar_index=0)  # type: ignore[arg-type]
    with pytest.raises(ContinuationError, match="cursor index"):
        session.advance(bar(0), absolute_bar_index=3)


def test_another_held_instrument_without_a_mark_is_refused() -> None:
    session = opened()
    session.submit(order("held"), origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    session.advance(bar(1), absolute_bar_index=1)
    with pytest.raises(ContinuationError, match="another held instrument"):
        session.advance(bar(2, symbol="MSFT"), absolute_bar_index=2)


def test_cross_currency_symbol_without_a_rate_is_refused() -> None:
    session = opened()
    with pytest.raises(ContinuationError, match="FX conversion"):
        session.advance(bar(0, symbol="EUR_JPY"), absolute_bar_index=0)


def test_venue_profile_refuses_foreign_bar_swap_rates_and_foreign_order() -> None:
    session = venue_session()
    with pytest.raises(ContinuationError, match="instrument mismatch"):
        session.advance(bar(0, symbol="MSFT"), absolute_bar_index=0)
    with pytest.raises(ContinuationError, match="swap"):
        session.advance(bar(0), absolute_bar_index=0, swap_rates={"AAPL": Decimal(0)})
    with pytest.raises(ContinuationError, match="bound instrument"):
        session.submit(order("foreign").model_copy(update={"symbol": "MSFT"}), origin_bar_index=0)
    with pytest.raises(ContinuationError, match="bound instrument"):
        session.submit(
            order("day").model_copy(update={"time_in_force": TimeInForce.DAY}), origin_bar_index=0
        )


def test_venue_profile_fills_and_round_trips() -> None:
    session = venue_session()
    session.submit(order("venue"), origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    delta = session.advance(bar(1), absolute_bar_index=1)
    assert len(delta.fills) == 1
    saved = session.snapshot()
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved
