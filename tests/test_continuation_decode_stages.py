"""Fixed parse-stage mechanics with every parser and validator intercepted."""

import weakref
from types import SimpleNamespace

import pytest


@pytest.fixture
def held(monkeypatch):
    from liq.sim import continuation_codec as api

    events, failures = [], {}
    raw = {"context": object(), "native_checkpoint": object()}
    checkpoint = SimpleNamespace(random_state=[3, [11, 17], None])
    saved = SimpleNamespace(native_checkpoint=checkpoint, context=object())

    def effect(name):
        events.append(name)
        if name in failures:
            raise failures[name]

    def decode(payload):
        assert payload == b"opaque-neutral-stage"
        effect("parse")
        return raw

    def convert(value, *, type, dec_hook):
        assert value is raw
        assert type is api.SimulatorContinuation and dec_hook is api._decode_model
        effect("convert")
        return saved

    def shape(original, candidate):
        assert original is raw and candidate is saved
        effect("shape")

    def validate(candidate, expected):
        assert candidate is saved and expected is saved.context
        assert checkpoint.random_state == (3, (11, 17), None)
        effect("validate")

    monkeypatch.setattr(api.msgspec.msgpack, "decode", decode)
    monkeypatch.setattr(api.msgspec, "convert", convert)
    monkeypatch.setattr(api, "fields", lambda _kind: tuple(SimpleNamespace(name=n) for n in raw))
    monkeypatch.setattr(api, "_check_shape", shape)
    monkeypatch.setattr(api, "_validate", validate)
    return SimpleNamespace(
        api=api,
        raw=raw,
        saved=saved,
        events=events,
        failures=failures,
        payload=b"opaque-neutral-stage",
        effect=effect,
    )


def test_private_stage_keeps_raw_and_saved_without_running_validator(held):
    raw, saved = held.api._parse_continuation(held.payload)
    assert raw is held.raw and saved is held.saved
    assert held.events == ["parse", "convert", "shape"]
    assert saved.native_checkpoint.random_state == (3, (11, 17), None)


def test_public_wrapper_consumes_fixed_private_stage_then_validates(held, monkeypatch):
    def stage(payload):
        assert payload is held.payload
        held.effect("stage")
        held.saved.native_checkpoint.random_state = (3, (11, 17), None)
        return held.raw, held.saved

    monkeypatch.setattr(held.api, "_parse_continuation", stage, raising=False)
    assert held.api.decode_continuation(held.payload) is held.saved
    assert held.events == ["stage", "validate"]


def test_actual_stage_order_and_same_candidate_reach_public_validation(held):
    assert held.api.decode_continuation(held.payload) is held.saved
    assert held.events == ["parse", "convert", "shape", "validate"]


def test_public_validation_retains_the_original_raw_graph(held, monkeypatch):
    class Marker:
        pass

    marker = Marker()
    reference = weakref.ref(marker)
    pending = [{"context": marker, "native_checkpoint": None}]
    del marker

    def stage(_payload):
        return pending.pop(), held.saved

    def validate(candidate, expected):
        assert candidate is held.saved and expected is held.saved.context
        assert reference() is not None

    monkeypatch.setattr(held.api, "_parse_continuation", stage, raising=False)
    monkeypatch.setattr(held.api, "_validate", validate)
    assert held.api.decode_continuation(held.payload) is held.saved
    assert reference() is None


@pytest.mark.parametrize("root", [None, [], {}, {"unknown": None}])
def test_root_admission_refuses_before_conversion(held, monkeypatch, root):
    monkeypatch.setattr(held.api.msgspec.msgpack, "decode", lambda _payload: root)
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert isinstance(caught.value.__cause__, held.api.ContinuationError)
    assert held.events == []


@pytest.mark.parametrize("stage", ["parse", "convert", "shape", "validate"])
@pytest.mark.parametrize("error_type", [TypeError, ValueError, IndexError])
def test_public_errors_translate_once_with_original_cause(held, stage, error_type):
    primary = error_type("owned stage failure")
    held.failures[stage] = primary
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert caught.value.__cause__ is primary
    assert held.events[-1] == stage
    assert held.events.count("parse") == 1


@pytest.mark.parametrize("stage", ["parse", "convert", "shape"])
def test_private_stage_does_not_translate_its_failure(held, stage):
    primary = ValueError("owned parse stop")
    held.failures[stage] = primary
    with pytest.raises(ValueError) as caught:
        held.api._parse_continuation(held.payload)
    assert caught.value is primary and held.events[-1] == stage


@pytest.mark.parametrize("stage", ["parse", "convert", "shape", "validate"])
def test_cancellation_keeps_identity_cause_context_and_trace_tail(held, stage):
    cause, context, primary = LookupError("cause"), ArithmeticError("context"), KeyboardInterrupt()
    try:
        raise context
    except ArithmeticError:
        try:
            raise primary from cause
        except KeyboardInterrupt:
            tail = primary.__traceback__
    held.failures[stage] = primary
    with pytest.raises(KeyboardInterrupt) as caught:
        held.api.decode_continuation(held.payload)
    assert caught.value is primary and primary.__cause__ is cause
    assert primary.__context__ is context
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail and held.events[-1] == stage


def test_native_decode_error_preserves_original_cause(held):
    primary = held.api.msgspec.DecodeError("owned decode failure")
    held.failures["parse"] = primary
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert caught.value.__cause__ is primary and held.events == ["parse"]


def test_shape_refusal_keeps_existing_continuation_cause_translation(held):
    primary = held.api.ContinuationError("owned shape refusal")
    held.failures["shape"] = primary
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert caught.value is not primary and caught.value.__cause__ is primary
    assert held.events == ["parse", "convert", "shape"]


def test_rng_normalization_error_precedes_validation(held):
    held.saved.native_checkpoint.random_state = ()
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert isinstance(caught.value.__cause__, IndexError)
    assert held.events == ["parse", "convert", "shape"]


def test_failed_validator_traceback_keeps_raw_owner(held, monkeypatch):
    class Marker:
        pass

    marker = Marker()
    reference = weakref.ref(marker)
    pending = [{"context": marker}]
    del marker
    primary = ValueError("owned validation stop")

    def stage(_payload):
        return pending.pop(), held.saved

    def validate(_candidate, _expected):
        assert reference() is not None
        raise primary

    monkeypatch.setattr(held.api, "_parse_continuation", stage)
    monkeypatch.setattr(held.api, "_validate", validate)
    with pytest.raises(held.api.ContinuationError) as caught:
        held.api.decode_continuation(held.payload)
    assert caught.value.__cause__ is primary and reference() is not None
