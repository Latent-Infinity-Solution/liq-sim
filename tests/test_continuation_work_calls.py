import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import patch

import liq.sim.continuation as continuation


class Refused(ValueError):
    pass


class Quantity:
    def __init__(self, *args):
        pass

    def __sub__(self, other):
        return self

    def __radd__(self, other):
        return self

    def __gt__(self, other):
        return True

    def __le__(self, other):
        return True

    def is_finite(self):
        return True


class Order:
    def __init__(self):
        self.client_order_id = "technical-parent"
        self.symbol = "technical-symbol"
        self.time_in_force = NS(name="GTC")
        self.quantity = Quantity()
        self.copies = 0

    def model_copy(self, *, deep, update=None):
        self.copies += 1
        if update is None:
            return self
        copied = Order()
        vars(copied).update(vars(self), **update)
        return copied


@dataclass
class Parent:
    order: object
    origin_bar_index: int
    sliced: bool
    executed_quantity: object
    remaining_quantity: object
    children: tuple
    seen_fill_ids: tuple


@dataclass
class Saved:
    context: object
    outstanding: tuple = ()
    pending: tuple = ()
    became_eligible: tuple = ()
    identity_counter: int = 4


class CallTests(unittest.TestCase):
    def setUp(self):
        self.events, self.denied = ([], False)
        self.identity = object()
        self.context = NS(
            execution_profile=continuation.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
            instrument="technical-symbol",
        )
        self.session = continuation.SimulatorSession.__new__(continuation.SimulatorSession)
        vars(self.session).update(
            _work=None, _saved=Saved(self.context), _history=NS(reserved_ids=set(), allocations=[])
        )
        self.order = Order()

        def schema(order):
            self.events.append(("schema", order))

        def allocate(context, counter, purpose):
            self.events.append(("allocate", context, counter, purpose))
            return self.identity

        for name, value in (
            ("_request_schema", schema),
            ("_allocate", allocate),
            ("Decimal", Quantity),
        ):
            patcher = patch.object(continuation, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ns = {
            "submit": continuation.SimulatorSession.submit,
            "admit_slice": continuation.SimulatorSession.admit_slice,
        }

        @contextmanager
        def request(order):
            self.events.append(("request-enter", order))
            if self.denied:
                raise Refused("LIMIT")
            yield
            self.events.append("request-exit")

        @contextmanager
        def identity(context, counter, purpose):
            self.events.append(("identity-enter", context, counter, purpose))
            if self.denied:
                raise Refused("LIMIT")
            yield
            self.events.append("identity-exit")

        self.work = NS(request_schema=request, allocate_identity=identity)

    def test_submit_none_calls_original_schema_once_and_preserves_request(self):
        self.ns["submit"](self.session, self.order, origin_bar_index=2)
        self.assertEqual(self.events, [("schema", self.order)])
        self.assertIs(self.session._saved.outstanding[0].order, self.order)

    def test_submit_port_admits_same_actual_request_before_schema_and_installation(self):
        vars(self.session)["_work"] = self.work
        self.ns["submit"](self.session, self.order, origin_bar_index=2)
        self.assertEqual(
            self.events, [("request-enter", self.order), ("schema", self.order), "request-exit"]
        )
        self.assertIn(self.order.client_order_id, self.session._history.reserved_ids)

    def test_submit_denial_skips_schema_copy_and_state(self):
        vars(self.session)["_work"], self.denied = (self.work, True)
        original = self.session._saved
        with self.assertRaises(Refused):
            self.ns["submit"](self.session, self.order, origin_bar_index=2)
        self.assertIs(self.session._saved, original)
        self.assertEqual(self.order.copies, 0)
        self.assertFalse(
            any(event[0] == "schema" for event in self.events if isinstance(event, tuple))
        )

    def test_slice_admits_same_context_counter_purpose_before_allocation(self):
        vars(self.session)["_work"] = self.work
        parent = Parent(self.order, 2, True, Quantity(), Quantity(), (), ())
        vars(self.session._saved)["outstanding"] = (parent,)
        result = self.ns["admit_slice"](
            self.session, self.order.client_order_id, quantity=Quantity()
        )
        self.assertIs(result.client_order_id, self.identity)
        self.assertEqual(
            self.events,
            [
                ("identity-enter", self.context, 4, "slice"),
                ("allocate", self.context, 4, "slice"),
                "identity-exit",
            ],
        )
        self.assertEqual(self.session._saved.identity_counter, 5)
        self.assertIs(self.session._history.allocations[0].identity, self.identity)

    def test_slice_denial_keeps_counter_history_and_original_parent(self):
        vars(self.session)["_work"], self.denied = (self.work, True)
        parent = Parent(self.order, 2, True, Quantity(), Quantity(), (), ())
        vars(self.session._saved)["outstanding"] = (parent,)
        original = self.session._saved
        with self.assertRaises(Refused):
            self.ns["admit_slice"](self.session, self.order.client_order_id, quantity=Quantity())
        self.assertIs(self.session._saved, original)
        self.assertEqual(self.session._saved.identity_counter, 4)
        self.assertEqual(self.session._history.allocations, [])

    def test_actual_restore_default_and_explicit_port_preserve_constructor_keywords(self):
        calls = []

        class HeldSession(continuation.SimulatorSession):
            def __init__(self, saved, **kwargs):
                calls.append((saved, kwargs))

        snapshot, context, work = NS(context=object()), None, object()
        context = snapshot.context
        restore = HeldSession.restore
        restore(snapshot, expected_context=context)
        restore(snapshot, expected_context=context, work=work)
        self.assertEqual(calls, [(snapshot, {}), (snapshot, {"work": work})])

    def test_actual_restore_context_refusal_precedes_constructor(self):
        class HeldSession(continuation.SimulatorSession):
            def __init__(self, saved, **kwargs):
                raise AssertionError("Constructor entered with mismatched context")

        with self.assertRaises(continuation.ContinuationError):
            HeldSession.restore(NS(context=object()), expected_context=object(), work=object())
