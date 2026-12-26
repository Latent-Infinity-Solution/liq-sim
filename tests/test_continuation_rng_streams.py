"""Every persistent random stream of a native continuation, and what its cursor decides.

Two streams are saved: the identity allocation stream (uuid5 over run, owner,
counter and purpose; cursor ``identity_counter``) and the native checkpoint's
Mersenne Twister state (root ``config.random_seed``; cursor version
``random_state[0]``). The ecology path draws from no other source: identities
come from supplied factories, never ``uuid4``. Pure state; no market data.
"""

import ast
import pathlib
import random
from dataclasses import replace
from decimal import Decimal

import pytest

import liq.sim
from liq.sim.continuation_context import _allocate

from ._continuation_support import context, continuation, order, simulator

SRC = pathlib.Path(liq.sim.__path__[0])
DRAWS = {
    "random",
    "uniform",
    "choice",
    "choices",
    "gauss",
    "randint",
    "shuffle",
    "sample",
    "randrange",
    "getrandbits",
    "normalvariate",
}


def test_inventory_names_algorithm_root_derivation_and_cursor_version() -> None:
    api = continuation()
    sim = simulator()
    saved = api.SimulatorSession.begin(sim, context(api, sim)).snapshot()
    state = saved.native_checkpoint.random_state
    assert state == random.Random(sim.config.random_seed).getstate()
    assert state[0] == 3 and len(state[1]) == 625  # MT19937 cursor version and words
    assert saved.identity_counter == 0 and saved.identity_allocations == ()


def test_no_module_draws_from_the_saved_mersenne_stream() -> None:
    drawing = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in DRAWS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "random"
            ):
                drawing.append(f"{path.name}:{node.lineno}")
    assert drawing == []  # saved stream is stateless-by-consumer: nothing reads it


def test_continuation_never_falls_back_to_a_fresh_uuid4() -> None:
    source = (SRC / "continuation_step.py").read_text()
    assert "fill_id_factory=lambda" in source and "bracket_id_factory=lambda" in source
    assert "uuid4" not in source


def test_identity_stream_is_decided_by_its_saved_cursor_root_and_owner() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("rng-parent")
    session.submit(parent, origin_bar_index=0, sliced=True)
    first = session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    resumed = api.SimulatorSession.restore(saved, expected_context=declared)
    second = resumed.admit_slice(parent.client_order_id, quantity=Decimal(1))
    assert second.client_order_id == _allocate(declared, 1, "slice")
    assert second.client_order_id != first.client_order_id
    for other in (
        replace(declared, run_id="other-run"),
        replace(declared, owner_id="account-b"),
    ):
        assert _allocate(other, 1, "slice") != second.client_order_id


@pytest.mark.parametrize("counter", [0, 2, -1])
def test_corrupted_identity_cursor_is_refused_not_silently_resumed(counter: int) -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    session = api.SimulatorSession.begin(sim, declared)
    parent = order("rng-cursor")
    session.submit(parent, origin_bar_index=0, sliced=True)
    session.admit_slice(parent.client_order_id, quantity=Decimal(1))
    saved = session.snapshot()
    with pytest.raises(api.ContinuationError, match="counter|journal|identity"):
        api.SimulatorSession.restore(
            replace(saved, identity_counter=counter), expected_context=declared
        )


def test_mersenne_cursor_round_trips_and_malformed_state_is_refused() -> None:
    api = continuation()
    sim = simulator()
    declared = context(api, sim)
    saved = api.SimulatorSession.begin(sim, declared).snapshot()
    version, words, gauss = saved.native_checkpoint.random_state
    moved = replace(
        saved,
        native_checkpoint=replace(
            saved.native_checkpoint, random_state=(version, (*words[:-1], 1), gauss)
        ),
    )
    assert api.SimulatorSession.restore(moved, expected_context=declared).snapshot() == moved
    for bad in ((version, words[:-1], gauss), (99, words, gauss)):
        broken = replace(
            saved, native_checkpoint=replace(saved.native_checkpoint, random_state=bad)
        )
        with pytest.raises(api.ContinuationError, match="RNG|random|state"):
            api.SimulatorSession.restore(broken, expected_context=declared)
