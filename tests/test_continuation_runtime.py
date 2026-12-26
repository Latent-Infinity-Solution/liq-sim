"""Pure-state continuation contracts grouped by responsibility."""

import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from liq.sim.brackets import BracketState

from ._continuation_support import context, continuation, simulator


@pytest.mark.parametrize("model", ["fee_model", "slippage_model"])
def test_begin_refuses_unregistered_runtime_model(model: str) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    setattr(sim, model, object())
    before_rng = random.getstate()
    with pytest.raises(api.ContinuationError, match="model|override"):
        api.SimulatorSession.begin(sim, declared)
    assert random.getstate() == before_rng


def test_explicit_native_profile_is_bound_to_instrument_and_venue_limit() -> None:
    api = continuation()
    sim = simulator()
    sim.provider_config.borrow_rate_annual = Decimal(0)
    declared = context(api, sim)
    selected = api.ContinuationContext.for_simulator(
        sim,
        run_id=declared.run_id,
        owner_id=declared.owner_id,
        config_hash=declared.config_hash,
        source_hash=declared.source_hash,
        cost_scenario_id=declared.cost_scenario_id,
        dependency_versions=declared.dependency_versions,
        execution_profile=api.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        instrument="AAPL",
        maximum_position_exposure=Decimal(str(sim.config.max_position_pct)),
    )
    assert selected.simulator_fingerprint != declared.simulator_fingerprint
    session = api.SimulatorSession.begin(sim, selected)
    assert (
        session.snapshot().context.execution_profile
        == api.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE
    )


def test_native_profile_requires_explicit_instrument_and_limit() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    with pytest.raises(api.ContinuationError, match="profile|instrument|limit"):
        api.ContinuationContext.for_simulator(
            sim,
            run_id=declared.run_id,
            owner_id=declared.owner_id,
            config_hash=declared.config_hash,
            source_hash=declared.source_hash,
            cost_scenario_id=declared.cost_scenario_id,
            dependency_versions=declared.dependency_versions,
            execution_profile=api.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        )


@pytest.mark.parametrize("setting", ["funding", "pdt", "borrow"])
def test_native_profile_refuses_unsupported_financing_or_pdt(setting: str) -> None:
    api = continuation()
    sim = simulator()
    sim.provider_config.borrow_rate_annual = Decimal(0)
    if setting == "funding":
        sim.config.funding.enabled = True
    elif setting == "pdt":
        sim.provider_config.pdt_enabled = True
    else:
        sim.provider_config.borrow_rate_annual = Decimal("0.01")
    declared = context(api, sim)
    with pytest.raises(
        api.ContinuationError,
        match={"funding": "funding", "pdt": "PDT", "borrow": "borrow"}[setting],
    ):
        selected = api.ContinuationContext.for_simulator(
            sim,
            run_id=declared.run_id,
            owner_id=declared.owner_id,
            config_hash=declared.config_hash,
            source_hash=declared.source_hash,
            cost_scenario_id=declared.cost_scenario_id,
            dependency_versions=declared.dependency_versions,
            execution_profile=api.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
            instrument="AAPL",
            maximum_position_exposure=Decimal(str(sim.config.max_position_pct)),
        )
        api.SimulatorSession.begin(sim, selected)


@pytest.mark.parametrize("name", ["fee_params", "slippage_params"])
def test_session_refuses_lossy_provider_parameter_metadata(name: str) -> None:
    api = continuation()
    sim = simulator()
    setattr(sim.provider_config, name, {"unsupported": Decimal(1)})
    before_rng = random.getstate()
    with pytest.raises(api.ContinuationError, match="JSON|metadata|parameter"):
        declared = context(api, sim)
        api.SimulatorSession.begin(sim, declared)
    assert random.getstate() == before_rng


def test_fresh_session_rng_is_bound_to_declared_seed_not_ambient_draws() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    expected = random.Random(sim.config.random_seed).getstate()
    random.seed(999)
    ambient = random.getstate()
    session = api.SimulatorSession.begin(sim, declared)
    assert random.getstate() == ambient
    assert session.snapshot().native_checkpoint.random_state == expected


@pytest.mark.parametrize("lifecycle", ["day", "trades", "brackets", "kill", "swap"])
def test_fresh_begin_refuses_observable_legacy_runtime(lifecycle: str) -> None:
    api = continuation()
    sim = simulator()
    if lifecycle == "day":
        sim.current_day = datetime(2024, 1, 1, tzinfo=UTC)
    elif lifecycle == "trades":
        sim.trades_today = 1
    elif lifecycle == "brackets":
        sim.active_brackets.append(BracketState(None, None, "existing-runtime"))
    elif lifecycle == "kill":
        sim.kill_switch_engaged = True
    else:
        sim.account_state.last_swap_time = datetime(2024, 1, 1, tzinfo=UTC)
    declared = context(api, sim)
    before = sim.to_checkpoint("opening", declared.config_hash)
    ambient = random.getstate()
    with pytest.raises(api.ContinuationError, match="fresh|legacy|advanced|opening"):
        api.SimulatorSession.begin(sim, declared)
    assert random.getstate() == ambient
    assert sim.to_checkpoint("opening", declared.config_hash) == before


def test_restore_keeps_advanced_private_rng_and_ambient_stream() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    advanced = random.Random(sim.config.random_seed)
    for _ in range(4):
        advanced.random()
    saved.native_checkpoint.random_state = advanced.getstate()
    expected = advanced.random()
    random.seed(999)
    ambient = random.getstate()
    restored = api.SimulatorSession.restore(saved, expected_context=declared)
    actual = random.Random()
    actual.setstate(restored.snapshot().native_checkpoint.random_state)
    assert actual.random() == expected
    assert random.getstate() == ambient


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("nested", [False, True])
def test_nonfinite_typed_configuration_refuses_before_session_admission(
    nonfinite: float, nested: bool
) -> None:
    api = continuation()
    sim = simulator()
    if nested:
        sim.config.risk_caps.equity_floor_pct = nonfinite
    else:
        sim.config.max_daily_loss_pct = nonfinite
    ambient = random.getstate()
    with pytest.raises(api.ContinuationError, match="finite|JSON|configuration"):
        context(api, sim)
    assert random.getstate() == ambient


@pytest.mark.parametrize("malformation", ["decimal-nonfinite", "literal", "sequence-normalization"])
def test_mutated_typed_configuration_refuses_lossy_roundtrip(malformation: str) -> None:
    api = continuation()
    sim = simulator()
    malformed = {
        "decimal-nonfinite": sim.provider_config.model_copy(
            update={"pdt_min_equity": Decimal("NaN")}
        ),
        "literal": sim.provider_config,
        "sequence-normalization": sim.provider_config,
    }
    sim.provider_config = malformed[malformation]
    if malformation == "literal":
        sim.config.funding = sim.config.funding.model_copy(update={"scenario": "unsupported"})
    if malformation == "sequence-normalization":
        sim.config.slippage_reporting.percentiles = list(
            reversed(sim.config.slippage_reporting.percentiles)
        )
    ambient = random.getstate()
    with pytest.raises(api.ContinuationError, match="configuration|canonical|schema"):
        context(api, sim)
    assert random.getstate() == ambient


@pytest.mark.parametrize(
    "damage",
    [
        "profile",
        "clock",
        "unknown-clock",
        "symbol",
        "nan",
        "zero",
        "currency",
        "fx",
        "exhausted",
        "halted",
    ],
)
def test_open_view_refuses_malformed_metadata_before_any_effect(damage: str) -> None:
    """MALFORMED_NEGATIVE marks exercise refusal only, never market evidence."""
    from dataclasses import replace
    from datetime import timedelta

    api = continuation()
    sim = simulator()
    sim.provider_config.borrow_rate_annual = Decimal(0)
    if damage == "currency":
        sim.provider_config.account_currency = "EUR"
        sim.account_state.account_currency = "EUR"
    declared = context(api, sim)
    selected = api.ContinuationContext.for_simulator(
        sim,
        run_id=declared.run_id,
        owner_id=declared.owner_id,
        config_hash=declared.config_hash,
        source_hash=declared.source_hash,
        cost_scenario_id=declared.cost_scenario_id,
        dependency_versions=declared.dependency_versions,
        execution_profile=api.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        instrument="AAPL",
        maximum_position_exposure=Decimal(str(sim.config.max_position_pct)),
    )
    acting = datetime(2024, 1, 1, tzinfo=UTC)
    session = api.SimulatorSession.begin(
        sim,
        declared if damage == "profile" else selected,
        next_bar_timestamp=None if damage == "unknown-clock" else acting,
    )
    before = session.snapshot()
    if damage == "exhausted":
        before = replace(
            before, cursor=replace(before.cursor, source_exhausted=True, next_bar_timestamp=None)
        )
        session = api.SimulatorSession.restore(before, expected_context=before.context)
    if damage == "halted":
        before = replace(before, halted=True)
        session = api.SimulatorSession.restore(before, expected_context=before.context)
    before = session.snapshot()
    ambient = random.getstate()
    mark = api.NativeOpenMark(
        "foreign" if damage == "symbol" else "AAPL",
        acting + timedelta(seconds=1) if damage == "clock" else acting,
        Decimal("NaN") if damage == "nan" else Decimal(0) if damage == "zero" else Decimal(1),
        {"unbound": Decimal(1)} if damage == "fx" else {},
    )
    # When/Then: malformed metadata must never install/settle/advance a native transition.
    with pytest.raises(api.ContinuationError):
        session.current_view(mark)
    assert session.snapshot() == before
    assert random.getstate() == ambient
