"""Pure-state continuation contracts grouped by responsibility."""

import random
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

import msgspec
import pytest

from ._continuation_support import context, continuation, order, simulator


def test_empty_session_roundtrips_complete_state() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    saved = session.snapshot()
    decoded = api.SimulatorContinuation.from_bytes(saved.to_bytes())
    restored = api.SimulatorSession.restore(decoded, expected_context=declared)
    assert restored.snapshot() == saved
    assert saved.cursor.next_bar_index == 0
    assert saved.cursor.last_bar_timestamp is None
    assert saved.cursor.next_bar_timestamp is None
    assert not saved.cursor.source_exhausted
    assert saved.pending == saved.active_order_ids == saved.outstanding == ()
    assert saved.fills == saved.equity_curve == saved.portfolio_states == ()
    assert saved.slippage_samples == ()
    assert saved.funding_charged == 0
    assert saved.identity_counter == 0
    assert saved.native_checkpoint.starting_equity == sim.starting_equity


@pytest.mark.parametrize("version", [0, 2, True])
def test_restore_refuses_foreign_session_schema(version: int) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    before = random.getstate()
    with pytest.raises(api.ContinuationError, match="schema"):
        api.SimulatorSession.restore(
            replace(saved, schema_version=version), expected_context=declared
        )
    assert random.getstate() == before


def test_decoder_refuses_missing_session_schema() -> None:
    api = continuation()
    sim = simulator()
    saved = api.SimulatorSession.begin(sim, context(api, sim)).snapshot()
    data = msgspec.msgpack.decode(saved.to_bytes())
    del data["schema_version"]
    with pytest.raises(api.ContinuationError, match="schema|required"):
        api.SimulatorContinuation.from_bytes(msgspec.msgpack.encode(data))


def test_bare_native_checkpoint_is_not_complete_continuation(tmp_path) -> None:
    api = continuation()
    sim = simulator()
    path = tmp_path / "native-only.msgpack"
    sim.to_checkpoint(backtest_id="native-only", config_hash="native-only").save(path)
    with pytest.raises(api.ContinuationError, match="schema|session|continuation"):
        api.SimulatorContinuation.from_bytes(path.read_bytes())


def test_decoder_refuses_unknown_nested_context_fields() -> None:
    api = continuation()
    sim = simulator()
    saved = api.SimulatorSession.begin(sim, context(api, sim)).snapshot()
    data = msgspec.msgpack.decode(saved.to_bytes())
    data["context"]["unknown_future_field"] = "unrecognized"
    with pytest.raises(api.ContinuationError, match="field|schema|continuation"):
        api.SimulatorContinuation.from_bytes(msgspec.msgpack.encode(data))


def test_decoder_refuses_float_in_decimal_order_quantity() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    session.submit(order("decimal-wire-boundary"), origin_bar_index=0)
    data = msgspec.msgpack.decode(session.snapshot().to_bytes())
    data["outstanding"][0]["order"]["quantity"] = float(data["outstanding"][0]["order"]["quantity"])
    with pytest.raises(api.ContinuationError, match="Decimal|scalar|continuation|encoding"):
        api.SimulatorContinuation.from_bytes(msgspec.msgpack.encode(data))


@pytest.mark.parametrize("quantity", [None, 0, "0"])
def test_restore_refuses_malformed_child_quantity_with_typed_error(quantity: object) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("malformed-child")
    session.submit(parent, origin_bar_index=0, sliced=True)
    session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    child = replace(saved.outstanding[0].children[0], executed_quantity=quantity)
    invalid = replace(saved.outstanding[0], children=(child,))
    before_rng = random.getstate()
    with pytest.raises(api.ContinuationError, match="quantity|Decimal|state"):
        api.SimulatorSession.restore(
            replace(saved, outstanding=(invalid,)), expected_context=declared
        )
    assert random.getstate() == before_rng
    assert session.snapshot() == saved


@pytest.mark.parametrize(
    "payload",
    [
        Decimal("1"),
        uuid5(NAMESPACE_URL, "metadata"),
        datetime(2024, 1, 1, tzinfo=UTC),
        ("tuple",),
        float("nan"),
        float("inf"),
    ],
)
def test_strict_session_refuses_lossy_metadata_before_admission(payload: object) -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    before = session.snapshot()
    parent = order("lossy-metadata").model_copy(update={"metadata": {"nested": [payload]}})
    with pytest.raises(api.ContinuationError, match="metadata|JSON|finite"):
        session.submit(parent, origin_bar_index=0)
    assert session.snapshot() == before


def test_accepted_nested_json_metadata_roundtrips_and_detaches() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    nested = {"nested": [{"value": "original"}], "enabled": True, "nothing": None}
    parent = order("json-metadata").model_copy(update={"metadata": nested})
    session.submit(parent, origin_bar_index=0)
    saved = session.snapshot()
    nested["nested"][0]["value"] = "changed"
    assert session.snapshot() == saved
    restored = api.SimulatorSession.restore(
        api.SimulatorContinuation.from_bytes(saved.to_bytes()), expected_context=declared
    )
    assert restored.snapshot() == saved


@pytest.mark.parametrize("field", ["metadata", "reference_price"])
def test_restore_refuses_changed_child_payload(field: str) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("changed-child-payload")
    session.submit(parent, origin_bar_index=0, sliced=True)
    session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    child = saved.outstanding[0].children[0]
    request = child.request.model_copy(
        update={field: {"unadmitted": True} if field == "metadata" else Decimal(1)}
    )
    invalid = replace(saved.outstanding[0], children=(replace(child, request=request),))
    with pytest.raises(api.ContinuationError, match="payload|child"):
        api.SimulatorSession.restore(
            replace(saved, outstanding=(invalid,)), expected_context=declared
        )
    assert session.snapshot() == saved


def test_complete_encoding_is_canonical_for_json_mapping_order() -> None:
    api = continuation()
    first_sim, second_sim = simulator(), simulator()
    first = api.SimulatorSession.begin(first_sim, context(api, first_sim))
    second = api.SimulatorSession.begin(second_sim, context(api, second_sim))
    first.submit(
        order("canonical-json").model_copy(
            update={"metadata": {"left": 1, "right": {"a": True, "b": None}}}
        ),
        origin_bar_index=0,
    )
    second.submit(
        order("canonical-json").model_copy(
            update={"metadata": {"right": {"b": None, "a": True}, "left": 1}}
        ),
        origin_bar_index=0,
    )
    assert first.snapshot() == second.snapshot()
    assert first.snapshot().to_bytes() == second.snapshot().to_bytes()


@pytest.mark.parametrize("kind", ["cycle", "nonstring-key", "oversized-integer"])
def test_noncanonical_metadata_refuses_atomically(kind: str) -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    bad = {}
    if kind == "cycle":
        bad["self"] = bad
    elif kind == "nonstring-key":
        bad["nested"] = {1: "not-a-string-key"}
    else:
        bad["nested"] = 2**64
    before = session.snapshot()
    with pytest.raises(api.ContinuationError, match="JSON|metadata|encoding"):
        session.submit(
            order("noncanonical-json").model_copy(update={"metadata": bad}), origin_bar_index=0
        )
    assert session.snapshot() == before


@pytest.mark.parametrize("value", ["NaN", "sNaN"])
def test_nonfinite_decimal_wire_refuses_without_core_arithmetic_leak(value: str) -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    session.submit(order("nonfinite-decimal-wire"), origin_bar_index=0)
    data = msgspec.msgpack.decode(session.snapshot().to_bytes())
    data["outstanding"][0]["order"]["quantity"] = value
    with pytest.raises(api.ContinuationError, match="Decimal|finite|encoding|continuation"):
        api.SimulatorContinuation.from_bytes(msgspec.msgpack.encode(data))


@pytest.mark.parametrize("request_owner", ["parent", "child"])
def test_restore_refuses_zero_quantity_request_models(request_owner: str) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("zero-request-negative")
    session.submit(parent, origin_bar_index=0, sliced=True)
    session.admit_slice(parent.client_order_id, quantity=parent.quantity / 2)
    saved = session.snapshot()
    original = saved.outstanding[0]
    if request_owner == "child":
        child = replace(
            original.children[0],
            request=original.children[0].request.model_copy(update={"quantity": Decimal(0)}),
        )
        malformed = replace(original, children=(child,))
    else:
        malformed = replace(
            original,
            order=original.order.model_copy(update={"quantity": Decimal(0)}),
            remaining_quantity=Decimal(0),
            children=(),
        )
        saved = replace(saved, identity_counter=0, identity_allocations=())
    with pytest.raises(api.ContinuationError, match="quantity|request|schema"):
        api.SimulatorSession.restore(
            replace(saved, outstanding=(malformed,)), expected_context=declared
        )
