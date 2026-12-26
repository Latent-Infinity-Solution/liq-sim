"""Shared pure-state continuation inputs; no market data."""

import hashlib
import importlib
import importlib.util
from datetime import UTC, datetime
from decimal import Decimal
from types import ModuleType
from uuid import NAMESPACE_URL, uuid5

from liq.core import OrderRequest
from liq.core.enums import OrderSide, OrderType, TimeInForce

from liq.sim.config import ProviderConfig
from liq.sim.simulator import Simulator


def continuation() -> ModuleType:
    assert importlib.util.find_spec("liq.sim.continuation") is not None, (
        "native continuation API is missing"
    )
    return importlib.import_module("liq.sim.continuation")


def simulator() -> Simulator:
    return Simulator(
        provider_config=ProviderConfig(
            name="coinbase",
            asset_classes=["crypto"],
            fee_model="ZeroCommission",
            slippage_model="VolumeWeighted",
        )
    )


def context(api: ModuleType, sim: Simulator, *, owner: str = "account-a"):
    return api.ContinuationContext.for_simulator(
        sim,
        run_id="continuation-contract",
        owner_id=owner,
        config_hash=hashlib.sha256(b"pure-state-config").hexdigest(),
        source_hash=hashlib.sha256(b"pure-state-no-market-source").hexdigest(),
        cost_scenario_id="identity-only-not-a-cost-run",
        dependency_versions=(("liq-sim", "contract-test"),),
    )


def order(identity: str, *, quantity: str = "3") -> OrderRequest:
    return OrderRequest(
        client_order_id=uuid5(NAMESPACE_URL, identity),
        external_client_order_id="external-identity-retained",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal(quantity),
        time_in_force=TimeInForce.GTC,
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
    )
