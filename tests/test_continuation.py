"""Pure-state continuation contracts grouped by responsibility."""

import hashlib
import random
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from ._continuation_support import context, continuation, simulator


def test_session_binds_actual_simulator_configuration() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    sim.config.random_seed += 1
    before = random.getstate()
    with pytest.raises(api.ContinuationError, match="config|fingerprint"):
        api.SimulatorSession.begin(sim, declared)
    assert random.getstate() == before


def test_restore_refuses_mixed_owner_before_rng_installation() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    saved = session.snapshot()
    expected = replace(declared, owner_id="another-owner")
    before = random.getstate()
    with pytest.raises(api.ContinuationError, match="context|owner"):
        api.SimulatorSession.restore(saved, expected_context=expected)
    assert random.getstate() == before
    assert session.snapshot() == saved


def test_snapshot_does_not_alias_live_native_account() -> None:
    api = continuation()
    sim = simulator()
    session = api.SimulatorSession.begin(sim, context(api, sim))
    saved = session.snapshot()
    saved.native_checkpoint.account_state.cash = Decimal("0")
    assert session.snapshot().native_checkpoint.account_state.cash == sim.config.initial_capital


def test_restored_account_does_not_alias_input_snapshot() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    restored = api.SimulatorSession.restore(saved, expected_context=declared)
    saved.native_checkpoint.account_state.cash = Decimal("0")
    assert restored.snapshot().native_checkpoint.account_state.cash == sim.config.initial_capital


@pytest.mark.parametrize("index", [-1, True])
def test_restore_refuses_invalid_absolute_cursor(index: int) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    with pytest.raises(api.ContinuationError, match="cursor|index"):
        cursor = replace(saved.cursor, next_bar_index=index)
        api.SimulatorSession.restore(replace(saved, cursor=cursor), expected_context=declared)


def test_restore_refuses_naive_next_time() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    with pytest.raises(api.ContinuationError, match="UTC|timestamp|time"):
        cursor = replace(saved.cursor, next_bar_timestamp=datetime(2024, 1, 1))
        api.SimulatorSession.restore(replace(saved, cursor=cursor), expected_context=declared)


def test_cursor_preserves_distinct_records_at_equal_utc_time() -> None:
    api = continuation()
    stamp = datetime(2024, 1, 1, tzinfo=UTC)
    cursor = api.ContinuationCursor(
        next_bar_index=7,
        last_bar_timestamp=stamp,
        next_bar_timestamp=stamp,
    )
    following = replace(cursor, next_bar_index=8)
    assert following.last_bar_timestamp == following.next_bar_timestamp == stamp
    assert following.next_bar_index == cursor.next_bar_index + 1


def test_cursor_refuses_backwards_next_time() -> None:
    api = continuation()
    with pytest.raises(api.ContinuationError, match="time|cursor"):
        api.ContinuationCursor(
            next_bar_index=7,
            last_bar_timestamp=datetime(2024, 1, 2, tzinfo=UTC),
            next_bar_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )


@pytest.mark.parametrize("keys", [("fx_rates", "fx_rates"), ("swap_rates", "fx_rates")])
def test_context_refuses_duplicate_or_unsorted_rate_bindings(keys: tuple[str, str]) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    digest = hashlib.sha256(b"pure-binding-metadata-no-rate-values").hexdigest()
    with pytest.raises(api.ContinuationError, match="binding|duplicate|sort"):
        api.ContinuationContext.for_simulator(
            sim,
            run_id=declared.run_id,
            owner_id=declared.owner_id,
            config_hash=declared.config_hash,
            source_hash=declared.source_hash,
            cost_scenario_id=declared.cost_scenario_id,
            dependency_versions=declared.dependency_versions,
            input_bindings=tuple((key, digest) for key in keys),
        )


def test_rate_binding_checks_declared_empty_map() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    wrong = hashlib.sha256(b"not-the-empty-map").hexdigest()
    bound = replace(declared, input_bindings=(("fx_rates", wrong),))
    before_rng = random.getstate()
    with pytest.raises(api.ContinuationError, match="binding|rate|hash"):
        bound.validate_rates(fx_rates=None, swap_rates=None)
    assert random.getstate() == before_rng


def test_rate_binding_normalizes_none_and_empty() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    digest = hashlib.sha256(b"{}").hexdigest()
    bound = replace(declared, input_bindings=(("fx_rates", digest), ("swap_rates", digest)))
    bound.validate_rates(fx_rates=None, swap_rates={})
    bound.validate_rates(fx_rates={}, swap_rates=None)


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_rate_binding_refuses_nonfinite_metadata(value: str) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    with pytest.raises(api.ContinuationError, match="finite|rate|binding"):
        declared.validate_rates(fx_rates={"binding-only": Decimal(value)}, swap_rates=None)


def test_cursor_advances_equal_time_records_by_absolute_index() -> None:
    api = continuation()
    stamp = datetime(2024, 1, 1, tzinfo=UTC)
    cursor = api.ContinuationCursor(7, stamp, stamp)
    following = cursor.advance(absolute_bar_index=7, timestamp=stamp, next_bar_timestamp=stamp)
    assert following.next_bar_index == 8
    assert following.last_bar_timestamp == following.next_bar_timestamp == stamp
    with pytest.raises(api.ContinuationError, match="index|cursor"):
        following.advance(absolute_bar_index=7, timestamp=stamp)
    assert following.next_bar_index == 8


@pytest.mark.parametrize("index", [6, 8, True])
def test_cursor_refuses_skipped_or_repeated_absolute_record(index: int) -> None:
    api = continuation()
    stamp = datetime(2024, 1, 1, tzinfo=UTC)
    cursor = api.ContinuationCursor(7, stamp, stamp)
    with pytest.raises(api.ContinuationError, match="index|cursor"):
        cursor.advance(absolute_bar_index=index, timestamp=stamp)
    assert cursor.next_bar_index == 7


def test_cursor_refuses_wrong_prefetched_time_without_changing_state() -> None:
    api = continuation()
    before = datetime(2024, 1, 1, tzinfo=UTC)
    expected = datetime(2024, 1, 2, tzinfo=UTC)
    cursor = api.ContinuationCursor(7, before, expected)
    with pytest.raises(api.ContinuationError, match="time|prefetch"):
        cursor.advance(absolute_bar_index=7, timestamp=before)
    assert cursor.next_bar_timestamp == expected


def test_session_api_is_exported_from_simulator_package() -> None:
    import liq.sim

    api = continuation()
    assert getattr(liq.sim, "SimulatorSession", None) is api.SimulatorSession
    assert getattr(liq.sim, "SimulatorContinuation", None) is api.SimulatorContinuation
    assert getattr(liq.sim, "NativeStepDelta", None) is api.NativeStepDelta


def test_configuration_context_is_available_before_runtime() -> None:
    assert hasattr(continuation().ContinuationContext, "for_configuration"), (
        "pure configuration context admission is absent"
    )


@pytest.mark.parametrize("delay", [None, 0])
@pytest.mark.parametrize(
    "profile,fingerprint",
    [
        ("full_native", "49a64170d8ec3b9923b58429283ea506b47d08e4850f57ff7a084c481939476f"),
        (
            "native_fifo_ecology_venue",
            "99d5363c45d59ebae14674fd26b906dd0d87b06cb4bc82c248a8ad19c306a06c",
        ),
    ],
)
def test_configuration_context_matches_original_without_runtime(
    monkeypatch, profile: str, fingerprint: str, delay: int | None
) -> None:
    from dataclasses import fields

    api, sim = continuation(), simulator()
    sim.provider_config.borrow_rate_annual = Decimal(0)
    base = context(api, sim)
    native = profile == "native_fifo_ecology_venue"
    selected = replace(
        base,
        execution_profile=api.ExecutionProfile(profile),
        instrument="AAPL" if native else None,
        maximum_position_exposure=Decimal(str(sim.config.max_position_pct)) if native else None,
    )
    kwargs = {
        f.name: getattr(selected, f.name)
        for f in fields(selected)
        if f.name != "simulator_fingerprint"
    }
    kwargs["min_order_delay_bars"] = delay
    expected = api.ContinuationContext.for_simulator(sim, **kwargs)
    actual_state = random.getstate
    before = actual_state()

    def forbidden(*args, **kwargs):
        pytest.fail("pure context entered Simulator or ambient RNG")

    monkeypatch.setattr(type(sim), "__init__", forbidden)
    for name in ("getstate", "setstate", "seed"):
        monkeypatch.setattr(random, name, forbidden)
    result = api.ContinuationContext.for_configuration(sim.provider_config, sim.config, **kwargs)
    assert result == expected and result.simulator_fingerprint == fingerprint
    assert result.min_order_delay_bars == (
        sim.config.min_order_delay_bars if delay is None else delay
    )
    assert actual_state() == before


@pytest.mark.parametrize("fault", ["tuple", "nonfinite", "decimal", "typed-nan", "literal"])
def test_configuration_context_refuses_original_metadata_before_runtime(
    monkeypatch, fault: str
) -> None:
    from dataclasses import fields

    api, sim = continuation(), simulator()
    selected = context(api, sim)
    kwargs = {
        f.name: getattr(selected, f.name)
        for f in fields(selected)
        if f.name != "simulator_fingerprint"
    }
    match fault:
        case "tuple":
            sim.provider_config.fee_params = {"negative": (1,)}
        case "nonfinite":
            sim.provider_config.slippage_params = {"negative": float("nan")}
        case "decimal":
            sim.provider_config.fee_params = {"negative": Decimal(1)}
        case "typed-nan":
            sim.provider_config.pdt_min_equity = Decimal("NaN")
        case "literal":
            sim.config.funding.scenario = "MALFORMED_NEGATIVE"
        case _:
            pytest.fail("unknown original-configuration control")
    actual_state = random.getstate
    before = actual_state()

    def forbidden(*args, **kwargs):
        pytest.fail("refused configuration entered Simulator or ambient RNG")

    monkeypatch.setattr(type(sim), "__init__", forbidden)
    for name in ("getstate", "setstate", "seed"):
        monkeypatch.setattr(random, name, forbidden)
    with pytest.raises(api.ContinuationError, match="Metadata|JSON|configuration|schema"):
        api.ContinuationContext.for_configuration(sim.provider_config, sim.config, **kwargs)
    assert actual_state() == before
