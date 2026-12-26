"""Pure-state snapshot capture boundary; no market data."""

import builtins
import json
import os
import random
from decimal import Decimal
from pathlib import Path

import pytest

import liq.sim.continuation as native
from liq.sim.continuation import (
    ContinuationContext,
    ContinuationError,
    SimulatorContinuation,
    SimulatorSession,
)

from ._continuation_support import context, continuation, simulator


def _opened() -> SimulatorSession:
    sim = simulator()
    sim.provider_config.fee_params["nonfinancial_capture_metadata"] = {"labels": ["original"]}
    return SimulatorSession.begin(sim, context(continuation(), sim))


def test_detached_unvalidated_snapshot_candidate_api_exists() -> None:
    assert callable(getattr(SimulatorSession, "snapshot_candidate", None)), (
        "complete detached UNVALIDATED candidate API is missing"
    )


def test_snapshot_candidate_does_not_validate_encode_draw_rng_or_open_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _opened()
    assert callable(getattr(session, "snapshot_candidate", None))
    before = session.snapshot()
    ambient = random.getstate()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("candidate touched validation/serialization/RNG/source before credit")

    with monkeypatch.context() as guarded:
        guarded.setattr(native, "_validate", forbidden)
        guarded.setattr(json, "dumps", forbidden)
        guarded.setattr(SimulatorContinuation, "to_bytes", forbidden)
        guarded.setattr(random, "getstate", forbidden)
        guarded.setattr(random, "setstate", forbidden)
        guarded.setattr(random, "random", forbidden)
        guarded.setattr(random, "Random", forbidden)
        guarded.setattr(builtins, "open", forbidden)
        guarded.setattr(os, "open", forbidden)
        guarded.setattr(Path, "open", forbidden)
        candidate = session.snapshot_candidate()
    assert candidate == before
    assert random.getstate() == ambient
    assert candidate.native_checkpoint.random_state == before.native_checkpoint.random_state


def test_default_snapshot_still_validates_before_deep_detachment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _opened()
    events: list[str] = []
    original_validate, original_copy = native._validate, native.deepcopy

    def checked(saved: SimulatorContinuation, expected: ContinuationContext) -> None:
        events.append("validate")
        return original_validate(saved, expected)

    def detached(saved: SimulatorContinuation) -> SimulatorContinuation:
        events.append("deepcopy")
        return original_copy(saved)

    with monkeypatch.context() as guarded:
        guarded.setattr(native, "_validate", checked)
        guarded.setattr(native, "deepcopy", detached)
        session.snapshot()
    assert events == ["validate", "deepcopy"]


def test_snapshot_candidate_detaches_nested_config_and_live_frontier() -> None:
    session = _opened()
    assert callable(getattr(session, "snapshot_candidate", None))
    before = session.snapshot()
    candidate = session.snapshot_candidate()
    candidate.native_checkpoint.provider_config.fee_params["nonfinancial_capture_metadata"][
        "labels"
    ].append("candidate-only")
    candidate.native_checkpoint.account_state.settlement_queue.clear()
    candidate.native_checkpoint.provider_config.asset_classes.append("candidate-only")
    assert session.snapshot() == before
    again = session.snapshot_candidate()
    assert again == before
    assert again is not candidate
    assert again.native_checkpoint.account_state is not before.native_checkpoint.account_state


def test_candidate_is_explicitly_unvalidated_and_existing_guards_still_refuse() -> None:
    session = _opened()
    assert callable(getattr(session, "snapshot_candidate", None))
    # MALFORMED NEGATIVE mutable configuration; no bars/fills/financial positive.
    session._saved.native_checkpoint.provider_config.pdt_min_equity = Decimal("NaN")
    candidate = session.snapshot_candidate()
    assert candidate.native_checkpoint.provider_config.pdt_min_equity.is_nan()
    with pytest.raises(ContinuationError, match="configuration|schema"):
        session.snapshot()
    with pytest.raises(ContinuationError, match="configuration|schema"):
        candidate.to_bytes()
    with pytest.raises(ContinuationError, match="configuration|schema"):
        SimulatorSession.restore(candidate, expected_context=candidate.context)
