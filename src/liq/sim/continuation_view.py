"""Bounded next-open projection of the actual native frontier, without effects."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal

from liq.sim.continuation_context import ContinuationError, ExecutionProfile, _require, _utc
from liq.sim.continuation_state import NativeAccountView, NativeOpenMark, SimulatorContinuation
from liq.sim.fx import convert_to_usd


def _current_view(
    saved: SimulatorContinuation, commissions: Decimal, mark: NativeOpenMark
) -> NativeAccountView:
    """Value only the actual next open, without advancing or settling the ledger."""
    context, cursor = saved.context, saved.cursor
    account = saved.native_checkpoint.account_state
    _require(isinstance(mark, NativeOpenMark), "Expected a native open mark")
    _require(
        context.execution_profile == ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        "Open view requires native ecology profile",
    )
    _require(account.account_currency == "USD", "Open view requires USD account currency")
    _require(
        not saved.halted and not cursor.source_exhausted,
        "Open view has halted/exhausted cursor",
    )
    _require(
        cursor.next_bar_timestamp is not None
        and _utc(mark.timestamp)
        and mark.timestamp == cursor.next_bar_timestamp,
        "Open mark differs from known next cursor time",
    )
    _require(
        isinstance(mark.symbol, str) and mark.symbol == context.instrument,
        "Open mark instrument mismatch",
    )
    _require(isinstance(mark.open, Decimal), "Open mark must be Decimal")
    _require(mark.open.is_finite() and mark.open > 0, "Open mark must be finite/positive")
    context.validate_rates(fx_rates=mark.fx_rates, swap_rates=None)
    _require(
        all(
            symbol == mark.symbol or position.net_quantity == 0
            for symbol, position in account.positions.items()
        ),
        "Missing actual mark for another held instrument",
    )
    try:
        unit_mark = convert_to_usd(mark.open, mark.symbol, mark.fx_rates)
    except (KeyError, ArithmeticError) as error:
        raise ContinuationError("Required open FX conversion is unavailable") from error
    _require(unit_mark.is_finite() and unit_mark > 0, "Open FX conversion must be finite/positive")
    portfolio = account.to_portfolio_state({mark.symbol: mark.open}, mark.timestamp, mark.fx_rates)
    return NativeAccountView(
        deepcopy(portfolio),
        deepcopy(cursor),
        unit_mark,
        commissions,
        len(saved.outstanding),
        len(account.settlement_queue),
    )
