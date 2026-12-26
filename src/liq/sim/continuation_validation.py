"""Validate complete native account, runtime and history state before installation."""

from __future__ import annotations

import math
import random
from datetime import datetime
from decimal import Decimal

from liq.sim.accounting import AccountState, PositionLot, PositionRecord, SettlementEntry
from liq.sim.checkpoint import CHECKPOINT_SCHEMA_VERSION
from liq.sim.continuation_context import (
    ContinuationContext,
    ContinuationError,
    ExecutionProfile,
    _fingerprint,
    _index,
    _profile_settings,
    _require,
    _utc,
)
from liq.sim.continuation_orders import _order_graph
from liq.sim.continuation_state import SimulatorContinuation


def _account_graph(saved: SimulatorContinuation) -> None:
    checkpoint = saved.native_checkpoint
    state = checkpoint.account_state
    _require(
        isinstance(state, AccountState) and isinstance(state.positions, dict),
        "Invalid account positions state",
    )
    _require(
        state.account_currency == checkpoint.provider_config.account_currency,
        "Account/config currency mismatch",
    )
    _require(
        state.day_trades_remaining is None or _index(state.day_trades_remaining),
        "Invalid account day-trade counter",
    )
    _require(isinstance(state.settlement_queue, list), "Invalid settlement queue")
    for entry in state.settlement_queue:
        _require(
            isinstance(entry, SettlementEntry)
            and isinstance(entry.amount, Decimal)
            and entry.amount.is_finite()
            and isinstance(entry.release_time, datetime)
            and _utc(entry.release_time),
            "Invalid or nonfinite settlement entry",
        )
        _require(
            saved.cursor.last_bar_timestamp is None
            or entry.release_time > saved.cursor.last_bar_timestamp,
            "Settlement queue retains an already matured entry",
        )
    for symbol, record in state.positions.items():
        _require(
            isinstance(symbol, str)
            and bool(symbol)
            and isinstance(record, PositionRecord)
            and isinstance(record.lots, list)
            and isinstance(record.realized_pnl, Decimal)
            and record.realized_pnl.is_finite(),
            "Invalid position record",
        )
        for lot in record.lots:
            _require(
                isinstance(lot, PositionLot)
                and isinstance(lot.quantity, Decimal)
                and lot.quantity.is_finite()
                and lot.quantity != 0
                and isinstance(lot.entry_price, Decimal)
                and lot.entry_price.is_finite()
                and lot.entry_price >= 0
                and isinstance(lot.entry_time, datetime)
                and _utc(lot.entry_time),
                "Invalid position lot state",
            )
    if saved.portfolio_states:
        portfolio = saved.portfolio_states[-1]
        _require(
            portfolio.cash == state.cash
            and portfolio.unsettled_cash == state.unsettled_cash
            and portfolio.day_trades_remaining == state.day_trades_remaining
            and set(portfolio.positions) == set(state.positions),
            "Account/position history mismatch",
        )
        for symbol, record in state.positions.items():
            observed = portfolio.positions[symbol]
            _require(
                observed.quantity == record.net_quantity
                and observed.realized_pnl == record.realized_pnl,
                "Native lots/position history mismatch",
            )
            if "_" not in symbol.replace("-", "_") or symbol.endswith("USD"):
                _require(
                    observed.average_price == record.avg_entry_price,
                    "Native position cost-basis history mismatch",
                )


def _validate(saved: SimulatorContinuation, expected: ContinuationContext) -> None:
    _require(
        type(saved.schema_version) is int and saved.schema_version == 1,
        "Unsupported continuation schema",
    )
    saved.context.__post_init__()
    saved.cursor.__post_init__()
    _require(saved.context == expected, "Continuation context mismatch")
    checkpoint = saved.native_checkpoint
    _require(
        type(checkpoint.schema_version) is int
        and checkpoint.schema_version == CHECKPOINT_SCHEMA_VERSION,
        "Unsupported native checkpoint schema",
    )
    _require(
        checkpoint.backtest_id == expected.run_id
        and checkpoint.config_hash == expected.config_hash,
        "Native checkpoint context mismatch",
    )
    _require(
        _fingerprint(
            checkpoint,
            expected.execution_profile,
            expected.instrument,
            expected.maximum_position_exposure,
        )
        == expected.simulator_fingerprint,
        "Simulator config fingerprint mismatch",
    )
    _require(
        _index(saved.identity_counter) and _index(checkpoint.trades_today),
        "Invalid identity/trade counter",
    )
    _require(type(saved.halted) is bool, "Invalid halt flag")
    _require(
        all(
            isinstance(v, Decimal) and v.is_finite()
            for v in (
                checkpoint.account_state.cash,
                checkpoint.account_state.unsettled_cash,
                checkpoint.peak_equity,
                checkpoint.daily_start_equity,
                checkpoint.starting_equity,
                saved.funding_charged,
            )
        ),
        "Nonfinite account/risk state",
    )
    _require(
        _utc(checkpoint.current_day) and _utc(checkpoint.account_state.last_swap_time),
        "Account clocks must be UTC",
    )
    _require(all(math.isfinite(v) for v in saved.slippage_samples), "Invalid raw slippage samples")
    _account_graph(saved)
    _profile_settings(checkpoint, expected)
    probe = random.Random(0)
    try:
        version, internal, _ = checkpoint.random_state
        if type(version) not in (int, float, bool) or any(
            type(word) not in (int, bool) for word in internal
        ):
            raise ValueError("Invalid session RNG scalar types")
        probe.setstate(checkpoint.random_state)
    except (TypeError, ValueError) as error:
        raise ContinuationError("Invalid session RNG state") from error
    _order_graph(saved, expected)
    _require(
        len(saved.equity_curve) == len(saved.portfolio_states),
        "Account/history position inconsistency",
    )
    final_index = len(saved.equity_curve) - 1
    for index, ((stamp, equity), portfolio) in enumerate(
        zip(saved.equity_curve, saved.portfolio_states, strict=True)
    ):
        legacy_halt = (
            index == final_index
            and saved.context.execution_profile == ExecutionProfile.FULL_NATIVE
            and saved.halted
            and equity == 0
            and portfolio.equity <= 0
        )
        _require(
            _utc(stamp)
            and stamp == portfolio.timestamp
            and equity.is_finite()
            and portfolio.equity.is_finite()
            and (equity == portfolio.equity or legacy_halt),
            "Account/equity history position inconsistency",
        )
    _require(
        all(a[0] <= b[0] for a, b in zip(saved.equity_curve, saved.equity_curve[1:], strict=False)),
        "Backward history timestamp",
    )
    if saved.equity_curve:
        _require(
            saved.equity_curve[-1][0] == saved.cursor.last_bar_timestamp,
            "History/cursor timestamp mismatch",
        )
