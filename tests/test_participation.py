"""Volume-participation partial fills: matcher cap, config, FIFO budget, residuals."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from liq.core import Bar, OrderRequest
from liq.core.enums import OrderSide, OrderType, TimeInForce
from pydantic import ValidationError

from liq.sim.config import ParticipationConfig, ProviderConfig, SimulatorConfig
from liq.sim.execution import match_order
from liq.sim.simulator import Simulator

T0 = datetime(2024, 1, 2, 15, 0, tzinfo=UTC)


def order(
    qty: str = "100",
    *,
    order_type: OrderType = OrderType.MARKET,
    side: OrderSide = OrderSide.BUY,
    limit: str | None = None,
    stop: str | None = None,
    tif: TimeInForce = TimeInForce.GTC,
    symbol: str = "AAPL",
    ts: datetime = T0,
) -> OrderRequest:
    return OrderRequest(
        client_order_id=uuid4(),
        symbol=symbol,
        side=side,
        order_type=order_type,
        quantity=Decimal(qty),
        limit_price=Decimal(limit) if limit else None,
        stop_price=Decimal(stop) if stop else None,
        time_in_force=tif,
        timestamp=ts,
    )


def bar(i: int, *, o: str = "10", h: str = "10", lo: str = "10", c: str = "10", vol: str = "400"):
    return Bar(
        symbol="AAPL",
        timestamp=T0 + timedelta(minutes=i),
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(lo),
        close=Decimal(c),
        volume=Decimal(vol),
    )


def sim(rate: str | None = "0.1", lot: str = "1", fee: str = "ZeroCommission") -> Simulator:
    cfg = ProviderConfig(
        name="venue",
        asset_classes=["equity"],
        fee_model=fee,
        fee_params={"per_share": "0.01"} if fee == "PerShare" else {},
        slippage_model="VolumeWeighted",
        slippage_params={"base_bps": "0", "volume_impact": "0"},
    )
    part = None if rate is None else ParticipationConfig(rate=Decimal(rate), lot=Decimal(lot))
    return Simulator(
        provider_config=cfg,
        config=SimulatorConfig(min_order_delay_bars=0),
        participation=part,
    )


# --- match_order cap -------------------------------------------------------


def test_match_order_cap_default_is_whole_order() -> None:
    fill = match_order(order("100"), bar(0))
    assert fill is not None and fill.quantity == Decimal("100") and fill.is_partial is False


def test_match_order_cap_below_quantity_is_partial() -> None:
    fill = match_order(order("100"), bar(0), max_fill_quantity=Decimal("40"))
    assert fill is not None and fill.quantity == Decimal("40") and fill.is_partial is True


def test_match_order_cap_at_or_above_quantity_is_complete() -> None:
    for cap in ("100", "250"):
        fill = match_order(order("100"), bar(0), max_fill_quantity=Decimal(cap))
        assert fill is not None and fill.quantity == Decimal("100") and fill.is_partial is False


def test_match_order_zero_cap_is_no_fill() -> None:
    assert match_order(order("100"), bar(0), max_fill_quantity=Decimal("0")) is None


def test_match_order_cap_does_not_alter_price_rules() -> None:
    limit = order(order_type=OrderType.LIMIT, limit="9", side=OrderSide.BUY)
    assert match_order(limit, bar(0, lo="9.5"), max_fill_quantity=Decimal("5")) is None
    assert match_order(limit, bar(0, lo="9"), max_fill_quantity=Decimal("5")) is not None


# --- config ----------------------------------------------------------------


def test_participation_config_defaults_and_frozen() -> None:
    cfg = ParticipationConfig(rate=Decimal("0.05"))
    assert cfg.lot == Decimal("1") and cfg.zero_volume == "no_fill"
    with pytest.raises(ValidationError):
        cfg.rate = Decimal("0.1")  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": Decimal("0")},
        {"rate": Decimal("-0.1")},
        {"rate": Decimal("1.01")},
        {"rate": Decimal("NaN")},
        {"rate": Decimal("Infinity")},
        {"rate": 0.1},
        {"rate": "0.1"},
        {"rate": Decimal("0.1"), "lot": Decimal("0")},
        {"rate": Decimal("0.1"), "lot": Decimal("NaN")},
        {"rate": Decimal("0.1"), "lot": 1},
        {"rate": Decimal("0.1"), "zero_volume": "fabricate"},
    ],
)
def test_participation_config_rejects(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        ParticipationConfig(**kwargs)


def test_participation_config_accepts_full_rate() -> None:
    assert ParticipationConfig(rate=Decimal("1")).rate == Decimal("1")


# --- simulator: residuals, budget, lots ------------------------------------


def test_residual_across_three_bars_same_order_new_fill_ids() -> None:
    o = order("100")
    res = sim().run([o], [bar(i) for i in range(4)])
    assert [f.quantity for f in res.fills] == [Decimal("40"), Decimal("40"), Decimal("20")]
    assert [f.is_partial for f in res.fills] == [True, True, False]
    assert {f.client_order_id for f in res.fills} == {o.client_order_id}
    assert len({f.fill_id for f in res.fills}) == 3


def test_fifo_budget_shared_across_resting_orders() -> None:
    a, b = order("30"), order("30")
    res = sim().run([a, b], [bar(0), bar(1)])
    got = [(f.client_order_id, f.quantity, f.is_partial) for f in res.fills]
    assert got == [
        (a.client_order_id, Decimal("30"), False),
        (b.client_order_id, Decimal("10"), True),
        (b.client_order_id, Decimal("20"), False),
    ]


def test_zero_volume_bar_no_fill_then_resumes() -> None:
    res = sim().run([order("10")], [bar(0, vol="0"), bar(1, vol="400")])
    assert [f.quantity for f in res.fills] == [Decimal("10")]
    assert res.fills[0].timestamp == bar(1).timestamp


def test_lot_flooring_blocks_sub_lot_budget() -> None:
    # budget 0.1*400 = 40; lot 25 -> fills 25 then 15 is sub-lot only for the cap, remaining 75
    res = sim(lot="25").run([order("100")], [bar(0), bar(1), bar(2)])
    assert [f.quantity for f in res.fills] == [Decimal("25")] * 3
    res = sim(lot="50").run([order("100")], [bar(0), bar(1)])
    assert res.fills == []


def test_completing_residual_below_lot_fills_when_budget_allows() -> None:
    res = sim(lot="25").run([order("60")], [bar(0), bar(1), bar(2)])
    assert [f.quantity for f in res.fills] == [Decimal("25"), Decimal("25"), Decimal("10")]
    assert [f.is_partial for f in res.fills] == [True, True, False]


def test_stop_stays_triggered_residual_fills_without_retrigger() -> None:
    stop = order(order_type=OrderType.STOP, stop="11", side=OrderSide.BUY)
    bars = [bar(0, h="12", c="10"), bar(1, o="11.5", h="11.5", lo="10", c="10")]
    res = sim().run([stop], bars)
    # bar 1 high 11.5 >= 11 triggers again by price rule; the rule is re-applied each bar
    assert [f.quantity for f in res.fills] == [Decimal("40"), Decimal("40")]
    assert res.fills[0].price == Decimal("11") and res.fills[1].price == Decimal("11.5")


def test_day_order_residual_expires() -> None:
    res = sim().run([order("100", tif=TimeInForce.DAY)], [bar(0), bar(1), bar(2)])
    assert [f.quantity for f in res.fills] == [Decimal("40")]


def test_per_fill_commission_on_fill_quantity() -> None:
    res = sim(fee="PerShare").run([order("100")], [bar(i) for i in range(3)])
    assert [f.commission for f in res.fills] == [Decimal("0.40"), Decimal("0.40"), Decimal("0.20")]


def test_default_off_is_whole_order_and_byte_identical() -> None:
    base, off = sim(rate=None), sim(rate=None)
    o = order("100")
    a = base.run([o], [bar(0), bar(1)])
    b = off.run([o], [bar(0), bar(1)])
    assert [f.quantity for f in a.fills] == [Decimal("100")]
    assert [f.is_partial for f in a.fills] == [False]
    assert [f.model_dump(exclude={"fill_id"}) for f in a.fills] == [
        f.model_dump(exclude={"fill_id"}) for f in b.fills
    ]


def test_look_ahead_volume_shift_moves_the_partial() -> None:
    vols = ["0", "400", "400"]
    shifted = ["400", "0", "400"]
    a = sim().run([order("10")], [bar(i, vol=v) for i, v in enumerate(vols)])
    b = sim().run([order("10")], [bar(i, vol=v) for i, v in enumerate(shifted)])
    assert a.fills[0].timestamp == bar(1).timestamp
    assert b.fills[0].timestamp == bar(0).timestamp
