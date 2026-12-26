"""Advance and validate through bracket legs, queued settlement, cross pairs and refusals."""

import hashlib
import json
import random
from dataclasses import replace
from datetime import datetime
from decimal import Decimal

import pytest
from liq.core.enums import OrderSide

from liq.sim.config import ProviderConfig
from liq.sim.continuation import (
    ContinuationError,
    SimulatorContinuation,
    SimulatorSession,
)
from liq.sim.simulator import Simulator

from ._continuation_support import context, continuation, order, simulator
from .test_continuation_advance import bar

RATES = {"USD_JPY": Decimal(150)}


def digest(rates: dict[str, Decimal]) -> str:
    text = json.dumps({k: str(v) for k, v in rates.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def session_for(sim: Simulator, **binding) -> SimulatorSession:
    declared = context(continuation(), sim)
    bound = replace(declared, **binding) if binding else declared
    return SimulatorSession.begin(sim, bound)


def bracketed(identity: str, **metadata):
    return order(identity).model_copy(update={"metadata": metadata})


def test_bracket_legs_are_journaled_then_trigger_and_round_trip() -> None:
    session = session_for(simulator())
    session.submit(
        bracketed("bracket", stop_loss_price="90", take_profit_price="105"),
        origin_bar_index=0,
    )
    session.advance(bar(0), absolute_bar_index=0)
    opened = session.advance(bar(1), absolute_bar_index=1)
    assert len(opened.fills) == 1
    live = session.snapshot()
    assert len(live.native_checkpoint.active_brackets) == 1
    assert SimulatorContinuation.from_bytes(live.to_bytes()) == live
    closed = session.advance(bar(2, high="110"), absolute_bar_index=2)
    assert [f.price for f in closed.fills] == [Decimal(105)]
    settled = session.snapshot()
    assert SimulatorContinuation.from_bytes(settled.to_bytes()) == settled


def test_single_bracket_leg_round_trips() -> None:
    session = session_for(simulator())
    session.submit(bracketed("stop-only", stop_loss_price="90"), origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    session.advance(bar(1), absolute_bar_index=1)
    saved = session.snapshot()
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved


def test_stop_leg_fill_is_attributed_to_its_bracket_allocation() -> None:
    session = session_for(simulator())
    session.submit(bracketed("stopped", stop_loss_price="95"), origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    session.advance(bar(1), absolute_bar_index=1)
    closed = session.advance(bar(2, low="90"), absolute_bar_index=2)
    assert closed.fills and closed.fills[0].client_order_id in {
        a.identity for a in session.snapshot().identity_allocations if a.purpose == "bracket"
    }


def test_second_slice_after_a_completed_first_slice_only_requests_the_remainder() -> None:
    session = session_for(simulator())
    request = order("two-slices", quantity="4")
    session.submit(request, origin_bar_index=0, sliced=True)
    first = session.admit_slice(request.client_order_id, quantity=Decimal(2))
    session.advance(bar(0), absolute_bar_index=0)
    done = session.advance(bar(1), absolute_bar_index=1)
    assert [f.client_order_id for f in done.fills] == [first.client_order_id]
    second = session.admit_slice(request.client_order_id, quantity=Decimal(2))
    delta = session.advance(bar(2), absolute_bar_index=2)
    assert [f.client_order_id for f in delta.fills] == [second.client_order_id]
    saved = session.snapshot()
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved


def test_non_usd_account_skips_the_usd_conversion_probe() -> None:
    sim = Simulator(
        provider_config=ProviderConfig(
            name="coinbase",
            asset_classes=["crypto"],
            fee_model="ZeroCommission",
            slippage_model="VolumeWeighted",
            account_currency="EUR",
        )
    )
    session = session_for(sim)
    session.submit(order("eur"), origin_bar_index=0)
    session.advance(bar(0), absolute_bar_index=0)
    assert len(session.advance(bar(1), absolute_bar_index=1).fills) == 1


def test_bound_cross_pair_position_round_trips_with_its_rate() -> None:
    sim = simulator()
    session = session_for(sim, input_bindings=(("fx_rates", digest(RATES)),))
    request = order("cross").model_copy(update={"symbol": "EUR_JPY"})
    session.submit(request, origin_bar_index=0)
    for index in range(2):
        session.advance(
            bar(index, symbol="EUR_JPY"), absolute_bar_index=index, fx_rates=dict(RATES)
        )
    saved = session.snapshot()
    assert "EUR_JPY" in saved.native_checkpoint.account_state.positions
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved


def test_queued_settlement_survives_a_round_trip_and_refuses_a_matured_entry() -> None:
    sim = Simulator(
        provider_config=ProviderConfig(
            name="coinbase",
            asset_classes=["crypto"],
            fee_model="ZeroCommission",
            slippage_model="VolumeWeighted",
            settlement_days=2,
        )
    )
    session = session_for(sim)
    session.submit(order("settle-buy"), origin_bar_index=0)
    session.submit(
        order("settle-sell").model_copy(update={"side": OrderSide.SELL}), origin_bar_index=2
    )
    for index in range(4):
        session.advance(bar(index), absolute_bar_index=index)
    saved = session.snapshot()
    queue = saved.native_checkpoint.account_state.settlement_queue
    assert queue
    assert SimulatorContinuation.from_bytes(saved.to_bytes()) == saved
    queue[0].release_time = saved.cursor.last_bar_timestamp
    with pytest.raises(ContinuationError, match="matured"):
        saved.to_bytes()
    queue[0].release_time = datetime(2024, 1, 1)
    with pytest.raises(ContinuationError, match="settlement"):
        saved.to_bytes()
    queue[0].amount = Decimal("NaN")
    with pytest.raises(ContinuationError, match="settlement"):
        saved.to_bytes()


def test_invalid_session_rng_state_is_refused_before_encoding() -> None:
    session = session_for(simulator())
    saved = session.snapshot()
    version, internal, gauss = saved.native_checkpoint.random_state
    for state in ((version, ("x", *internal[1:]), gauss), (version, internal[:3], gauss)):
        saved.native_checkpoint.random_state = state
        with pytest.raises(ContinuationError, match="RNG"):
            saved.to_bytes()


def test_corrupt_payload_is_refused_without_touching_the_ambient_stream() -> None:
    session = session_for(simulator())
    session.submit(order("payload"), origin_bar_index=0)
    payload = session.snapshot().to_bytes()
    ambient = random.getstate()
    with pytest.raises(ContinuationError):
        SimulatorContinuation.from_bytes(payload[:-3])
    assert random.getstate() == ambient


def test_codec_hooks_refuse_unsupported_values() -> None:
    from liq.sim import continuation_codec as codec

    with pytest.raises(TypeError, match="Unsupported continuation value"):
        codec._encode_model(object())
    with pytest.raises(TypeError, match="Unsupported continuation model"):
        codec._decode_model(int, 1)
