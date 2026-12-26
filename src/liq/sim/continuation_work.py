from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from liq.core import OrderRequest

    from liq.sim.continuation_context import ContinuationContext


class ContinuationWork(Protocol):
    def request_schema(self, order: OrderRequest) -> AbstractContextManager[None]: ...

    def allocate_identity(
        self, context: ContinuationContext, counter: int, purpose: str
    ) -> AbstractContextManager[None]: ...


@contextmanager
def _work_scope(manager: AbstractContextManager[None]) -> Generator[None]:
    manager.__enter__()
    try:
        yield
    except BaseException as primary:
        try:
            manager.__exit__(type(primary), primary, primary.__traceback__)
        except BaseException as cleanup:
            if cleanup is primary:
                raise
            raise BaseExceptionGroup("continuation work cleanup", (primary, cleanup)) from None
        raise
    else:
        manager.__exit__(None, None, None)
