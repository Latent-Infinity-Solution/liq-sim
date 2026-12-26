import unittest

from liq.sim.continuation_work import _work_scope


class ScopeTests(unittest.TestCase):
    def test_cleanup_only_failure_preserves_object_and_exact_exit_call(self):
        cleanup, seen = RuntimeError("technical-cleanup-only"), []

        class Manager:
            def __enter__(self):
                seen.append("enter")

            def __exit__(self, *args):
                seen.append(args)
                raise cleanup

        with self.assertRaises(RuntimeError) as caught:
            with _work_scope(Manager()):
                seen.append("body")
        self.assertIs(caught.exception, cleanup)
        self.assertEqual(seen, ["enter", "body", (None, None, None)])

    def setUp(self):
        self.scope = _work_scope

    def test_enter_denial_precedes_body(self):
        primary = RuntimeError("technical-entry")

        class Manager:
            def __enter__(self):
                raise primary

            def __exit__(self, *args):
                raise AssertionError("Exit after denied entry")

        with self.assertRaises(RuntimeError) as caught:
            with self.scope(Manager()):
                self.fail("Body after denied entry")
        self.assertIs(caught.exception, primary)

    def test_true_exit_cannot_suppress_validation(self):
        primary = KeyboardInterrupt("technical-body")
        seen = []

        class Manager:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                seen.append(args)
                return True

        with self.assertRaises(KeyboardInterrupt) as caught:
            with self.scope(Manager()):
                raise primary
        self.assertIs(caught.exception, primary)
        self.assertIs(seen[0][1], primary)

    def test_distinct_body_and_cleanup_are_preserved(self):
        primary, cleanup = (KeyboardInterrupt("technical-body"), RuntimeError("technical-cleanup"))

        class Manager:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                raise cleanup

        with self.assertRaises(BaseExceptionGroup) as caught:
            with self.scope(Manager()):
                raise primary
        self.assertEqual(caught.exception.exceptions, (primary, cleanup))

    def test_same_primary_rethrow_is_not_wrapped(self):
        primary = RuntimeError("technical")

        class Manager:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                raise primary

        with self.assertRaises(RuntimeError) as caught:
            with self.scope(Manager()):
                raise primary
        self.assertIs(caught.exception, primary)
