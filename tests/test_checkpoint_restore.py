"""Lossless checkpoint rehydration and compatibility boundaries."""

import random
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from liq.sim.accounting import PositionRecord
from liq.sim.brackets import BracketState
from liq.sim.checkpoint import (
    CheckpointFormatError,
    SimulationCheckpoint,
)
from liq.sim.config import ProviderConfig, SimulatorConfig
from liq.sim.risk_caps import enforce_equity_floor, enforce_frequency_cap
from liq.sim.simulator import Simulator


def checkpoint_simulator() -> Simulator:
    return Simulator(
        provider_config=ProviderConfig(
            name="coinbase",
            asset_classes=["crypto"],
            fee_model="ZeroCommission",
            slippage_model="VolumeWeighted",
        )
    )


def test_simulator_restore_continues_saved_random_stream(tmp_path: Path) -> None:
    # Given a simulator whose random stream has already advanced.
    cfg = ProviderConfig(
        name="coinbase",
        asset_classes=["crypto"],
        fee_model="ZeroCommission",
        slippage_model="VolumeWeighted",
    )
    sim = Simulator(provider_config=cfg)
    for _ in range(5):
        random.random()
    reference = random.Random()
    reference.setstate(random.getstate())
    expected = tuple(reference.random() for _ in range(3))
    path = tmp_path / "advanced.msgpack"
    sim.to_checkpoint(backtest_id="rng-continuation", config_hash="same-config").save(path)
    random.seed(999)

    # When the public simulator restoration path consumes the serialized checkpoint.
    loaded = SimulationCheckpoint.load(path, expected_config_hash="same-config")
    Simulator.from_checkpoint(loaded)

    # Then future draws continue at the saved cursor rather than the original seed.
    assert tuple(random.random() for _ in range(3)) == expected


def test_simulator_restore_keeps_zero_cash(tmp_path: Path) -> None:
    # Given an existing simulator account with no remaining cash.
    cfg = ProviderConfig(
        name="coinbase",
        asset_classes=["crypto"],
        fee_model="ZeroCommission",
        slippage_model="VolumeWeighted",
    )
    sim = Simulator(provider_config=cfg)
    sim.account_state.cash = Decimal("0")
    path = tmp_path / "zero-cash.msgpack"
    sim.to_checkpoint(backtest_id="zero-cash", config_hash="same-config").save(path)

    # When that account is restored through the public checkpoint APIs.
    loaded = SimulationCheckpoint.load(path, expected_config_hash="same-config")
    restored = Simulator.from_checkpoint(loaded)

    # Then restoration does not inject a new allocation of initial capital.
    assert restored.account_state.cash == Decimal("0")


def test_simulator_restore_preserves_session_risk_decisions(tmp_path: Path) -> None:
    # Given an in-session account that has exhausted its frequency cap and equity floor.
    cfg = ProviderConfig(
        name="coinbase",
        asset_classes=["crypto"],
        fee_model="ZeroCommission",
        slippage_model="VolumeWeighted",
    )
    sim_cfg = SimulatorConfig()
    sim_cfg.risk_caps.frequency_cap_per_day = 1
    sim_cfg.risk_caps.equity_floor_pct = 0.5
    sim = Simulator(provider_config=cfg, config=sim_cfg)
    sim.current_day = datetime(2024, 1, 1, tzinfo=UTC)
    sim.trades_today = 1
    sim.account_state.cash = sim.starting_equity / 4
    expected = (
        enforce_frequency_cap(sim.trades_today, sim_cfg.risk_caps.frequency_cap_per_day),
        enforce_equity_floor(
            sim.account_state.cash, sim_cfg.risk_caps.equity_floor_pct, sim.starting_equity
        ),
    )
    assert expected == (False, False)
    path = tmp_path / "session-risk.msgpack"
    sim.to_checkpoint(backtest_id="session-risk", config_hash="same-config").save(path)

    # When the in-session checkpoint is restored without consuming another bar.
    loaded = SimulationCheckpoint.load(path, expected_config_hash="same-config")
    restored = Simulator.from_checkpoint(loaded)

    # Then both actual admission decisions remain refusals across the restart.
    observed = (
        enforce_frequency_cap(restored.trades_today, sim_cfg.risk_caps.frequency_cap_per_day),
        enforce_equity_floor(
            restored.account_state.cash,
            sim_cfg.risk_caps.equity_floor_pct,
            restored.starting_equity,
        ),
    )
    assert observed == expected


def test_checkpoint_swap_clock_roundtrip_is_isolated(tmp_path: Path) -> None:
    sim = checkpoint_simulator()
    saved_time = datetime(2024, 1, 1, tzinfo=UTC)
    sim.account_state.last_swap_time = saved_time
    checkpoint = sim.to_checkpoint(backtest_id="swap-clock", config_hash="same-config")
    path = tmp_path / "swap-clock.msgpack"
    checkpoint.save(path)
    loaded = SimulationCheckpoint.load(path)
    restored = Simulator.from_checkpoint(loaded)
    assert restored.account_state.last_swap_time == saved_time
    restored.account_state.last_swap_time = None
    assert loaded.account_state.last_swap_time == saved_time
    sim.account_state.last_swap_time = None
    assert checkpoint.account_state.last_swap_time == saved_time


@pytest.mark.parametrize("boundary", ["capture", "restore"])
def test_checkpoint_mutable_state_is_detached(boundary: str) -> None:
    sim = checkpoint_simulator()
    sim.account_state.positions["state-only"] = PositionRecord()
    sim.active_brackets.append(BracketState(None, None, "original-parent"))
    checkpoint = sim.to_checkpoint(backtest_id="detached-state", config_hash="same-config")
    actor = sim if boundary == "capture" else Simulator.from_checkpoint(checkpoint)
    actor.account_state.positions.clear()
    actor.active_brackets[0].parent_id = "changed-parent"
    actor.active_brackets.clear()
    assert "state-only" in checkpoint.account_state.positions
    assert len(checkpoint.active_brackets) == 1
    assert checkpoint.active_brackets[0].parent_id == "original-parent"


@pytest.mark.parametrize("version", [None, 0, 1, 3, True, 2.0, "2"])
def test_checkpoint_refuses_incompatible_schema(tmp_path: Path, version: object) -> None:
    import msgspec

    path = tmp_path / "schema.msgpack"
    checkpoint_simulator().to_checkpoint(backtest_id="schema", config_hash="same-config").save(path)
    data = msgspec.msgpack.decode(path.read_bytes())
    if version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = version
    path.write_bytes(msgspec.msgpack.encode(data))
    with pytest.raises(CheckpointFormatError, match="schema.*restart|schema.*re-run"):
        SimulationCheckpoint.load(path)


@pytest.mark.parametrize(
    "field", ["trades_today", "starting_equity", "last_swap_time", "current_day"]
)
def test_checkpoint_refuses_missing_continuation_fields(tmp_path: Path, field: str) -> None:
    import msgspec

    path = tmp_path / "required-state.msgpack"
    checkpoint_simulator().to_checkpoint(
        backtest_id="required-state", config_hash="same-config"
    ).save(path)
    data = msgspec.msgpack.decode(path.read_bytes())
    if field == "last_swap_time":
        data["account_state"].pop(field, None)
    else:
        data.pop(field, None)
    path.write_bytes(msgspec.msgpack.encode(data))
    with pytest.raises(CheckpointFormatError, match="required|missing"):
        SimulationCheckpoint.load(path)


def test_fresh_simulator_still_funds_account() -> None:
    sim = checkpoint_simulator()
    assert sim.account_state.cash == sim.config.initial_capital
    assert sim.starting_equity == sim.config.initial_capital


@pytest.mark.parametrize("boundary", ["capture", "restore"])
def test_checkpoint_configuration_is_detached(boundary: str) -> None:
    sim = checkpoint_simulator()
    sim.config.risk_caps.frequency_cap_per_day = 1
    percentiles = tuple(sim.config.slippage_reporting.percentiles)
    saved = sim.to_checkpoint(backtest_id="detached-config", config_hash="same-config")
    actor = sim if boundary == "capture" else Simulator.from_checkpoint(saved)
    actor.provider_config.asset_classes.append("equity")
    actor.config.risk_caps.frequency_cap_per_day = 2
    actor.config.slippage_reporting.percentiles.clear()
    assert saved.provider_config.asset_classes == ["crypto"]
    assert saved.simulator_config.risk_caps.frequency_cap_per_day == 1
    assert tuple(saved.simulator_config.slippage_reporting.percentiles) == percentiles
