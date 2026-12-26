"""Matcher-emitted partial fills carried through the native continuation."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

import pytest
from liq.core import Bar, Fill

from liq.sim.config import ParticipationConfig, ProviderConfig
from liq.sim.continuation import (
    ContinuationContext,
    ContinuationError,
    ExecutionEvent,
    SimulatorContinuation,
    SimulatorSession,
)
from liq.sim.simulator import Simulator

from ._continuation_support import order

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def bar(index: int) -> Bar:
    return Bar(
        symbol="AAPL",
        timestamp=T0 + timedelta(minutes=index),
        open=Decimal(100),
        high=Decimal(101),
        low=Decimal(99),
        close=Decimal(100),
        volume=Decimal(100),
    )


def make_sim(rate: str | None = "0.1") -> Simulator:
    return Simulator(
        provider_config=ProviderConfig(
            name="coinbase",
            asset_classes=["crypto"],
            fee_model="PerShare",
            fee_params={"per_share": "0.01"},
            slippage_model="VolumeWeighted",
        ),
        participation=None if rate is None else ParticipationConfig(rate=Decimal(rate)),
    )


def ctx(sim: Simulator, **kwargs) -> ContinuationContext:
    return ContinuationContext.for_simulator(
        sim,
        run_id="participation",
        owner_id="account-a",
        config_hash="a" * 64,
        source_hash="b" * 64,
        cost_scenario_id="identity-only-not-a-cost-run",
        dependency_versions=(("liq-sim", "contract-test"),),
        **kwargs,
    )


def run(session: SimulatorSession, indices) -> list[Fill]:
    return [f for i in indices for f in session.advance(bar(i), absolute_bar_index=i).fills]


def primed(rate: str | None = "0.1", sliced: bool = False):
    sim = make_sim(rate)
    session = SimulatorSession.begin(sim, ctx(sim))
    parent = order("residual", quantity="24")
    session.submit(parent, origin_bar_index=0, sliced=sliced)
    if sliced:
        session.admit_slice(parent.client_order_id, quantity=Decimal(24))
    return sim, session, parent


def test_default_context_carries_no_participation_declaration() -> None:
    sim = make_sim(None)
    assert ctx(sim).input_bindings == () and ctx(sim).participation is None


def test_unsliced_parent_fills_in_matcher_partials_then_completes() -> None:
    _, session, parent = primed()
    fills = run(session, range(0, 5))
    assert [f.quantity for f in fills] == [Decimal(10), Decimal(10), Decimal(4)]
    assert [f.is_partial for f in fills] == [True, True, False]
    assert {f.client_order_id for f in fills} == {parent.client_order_id}
    assert session.snapshot().retired_orders[0].disposition == "filled"


def test_sliced_child_partials_complete() -> None:
    _, session, _ = primed(sliced=True)
    fills = run(session, range(0, 5))
    assert [f.quantity for f in fills] == [Decimal(10), Decimal(10), Decimal(4)]


def test_snapshot_mid_residual_restore_continues_identically() -> None:
    sim, live, _ = primed()
    run(live, range(0, 2))
    saved = live.snapshot()
    assert saved.outstanding[0].executed_quantity == 10
    assert saved.outstanding[0].remaining_quantity == 14
    revived = SimulatorContinuation.from_bytes(saved.to_bytes())
    assert revived == saved
    restored = SimulatorSession.restore(revived, expected_context=ctx(sim))
    assert run(restored, range(2, 5)) == run(live, range(2, 5))
    assert restored.snapshot().to_bytes() == live.snapshot().to_bytes()
    assert restored.result().fills == live.result().fills


def test_restore_under_a_different_rate_refuses() -> None:
    _, session, _ = primed()
    run(session, range(0, 2))
    saved = session.snapshot()
    with pytest.raises(ContinuationError, match="context"):
        SimulatorSession.restore(saved, expected_context=ctx(make_sim("0.2")))
    with pytest.raises(ContinuationError, match="context"):
        SimulatorSession.restore(saved, expected_context=ctx(make_sim(None)))


def test_begin_refuses_simulator_context_participation_mismatch() -> None:
    declared = ctx(make_sim("0.1"))
    with pytest.raises(ContinuationError, match="articipation"):
        SimulatorSession.begin(make_sim("0.2"), declared)
    with pytest.raises(ContinuationError, match="articipation"):
        SimulatorSession.begin(make_sim(None), declared)


def test_forged_partial_without_declaration_is_refused() -> None:
    sim, session, _ = primed()
    run(session, range(0, 2))
    saved = session.snapshot()
    plain = ctx(make_sim(None))
    forged = replace(saved, context=plain)
    with pytest.raises(ContinuationError):
        SimulatorSession.restore(forged, expected_context=plain)
    with pytest.raises(ContinuationError):
        SimulatorContinuation.from_bytes(
            replace(saved, context=replace(plain, input_bindings=())).to_bytes()
        )


def test_malformed_declaration_is_refused() -> None:
    sim = make_sim()
    base = ctx(sim)
    for value in ("not-json", '{"rate":"0.1"}', '{"rate":"2","lot":"1"}'):
        with pytest.raises(ContinuationError, match="articipation"):
            replace(base, input_bindings=(("participation", value),))


def fill_for(request, quantity: str, *, partial: bool) -> Fill:
    return Fill(
        fill_id=uuid5(NAMESPACE_URL, f"supplied-{quantity}-{partial}"),
        client_order_id=request.client_order_id,
        symbol="AAPL",
        side=request.side,
        quantity=Decimal(quantity),
        price=Decimal(100),
        commission=Decimal(0),
        provider="coinbase",
        is_partial=partial,
        timestamp=bar(1).timestamp,
    )


@pytest.mark.parametrize(
    ("quantity", "partial", "accepted"),
    [("10", True, True), ("10", False, False), ("11", True, False), ("24", False, False)],
)
def test_supplied_partial_event_needs_declaration_cap_and_flag(quantity, partial, accepted) -> None:
    _, session, parent = primed()
    session.advance(bar(0), absolute_bar_index=0)
    events = (
        ExecutionEvent(
            parent.client_order_id,
            parent.client_order_id,
            fill_for(parent, quantity, partial=partial),
            1,
        ),
    )
    if accepted:
        delta = session.advance(bar(1), absolute_bar_index=1, execution_events=events)
        assert delta.fills[0].quantity == Decimal(10)
        assert session.snapshot().outstanding[0].remaining_quantity == 14
    else:
        with pytest.raises(ContinuationError):
            session.advance(bar(1), absolute_bar_index=1, execution_events=events)
