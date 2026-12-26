"""Explicit native configuration, input bindings and supported runtime policy."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from uuid import NAMESPACE_URL, UUID, uuid5

from liq.core import OrderRequest
from pydantic import ValidationError

from liq.sim.checkpoint import SimulationCheckpoint
from liq.sim.config import ParticipationConfig, ProviderConfig, SimulatorConfig
from liq.sim.config_serialization import _configuration_projection
from liq.sim.simulator import Simulator


class ContinuationError(ValueError):
    """A continuation or execution event cannot be installed faithfully."""


class ExecutionProfile(StrEnum):
    FULL_NATIVE = "full_native"
    NATIVE_FIFO_ECOLOGY_VENUE = "native_fifo_ecology_venue"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContinuationError(message)


def _index(value: int) -> bool:
    return type(value) is int and value >= 0


def _utc(value: datetime | None) -> bool:
    return value is None or (
        isinstance(value, datetime)
        and value.tzinfo is not None
        and value.utcoffset() == timedelta(0)
    )


def _json_metadata(value: object, ancestors: frozenset[int] = frozenset()) -> None:
    if value is None or type(value) in (str, bool):
        return
    if type(value) is int:
        _require(-(2**63) <= value < 2**64, "JSON metadata integer exceeds portable encoding")
        return
    if type(value) is float:
        _require(math.isfinite(value), "JSON metadata floats must be finite")
        return
    if not isinstance(value, dict | list):
        raise ContinuationError("Metadata must be a finite JSON value tree")
    _require(id(value) not in ancestors, "Cyclic JSON metadata is unsupported")
    children = value.values() if isinstance(value, dict) else value
    if isinstance(value, dict):
        _require(all(type(key) is str for key in value), "JSON metadata keys must be strings")
    try:
        for child in children:
            _json_metadata(child, ancestors | {id(value)})
    except RecursionError as error:
        raise ContinuationError("JSON metadata tree is too deep") from error


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _configuration_fingerprint(
    provider: ProviderConfig,
    config: SimulatorConfig,
    execution_profile: ExecutionProfile = ExecutionProfile.FULL_NATIVE,
    instrument: str | None = None,
    maximum_position_exposure: Decimal | None = None,
) -> str:
    _json_metadata(provider.fee_params)
    _json_metadata(provider.slippage_params)
    provider_payload = _configuration_projection(provider, warnings=False)
    config_payload = _configuration_projection(config, warnings=False)
    for model, payload in ((provider, provider_payload), (config, config_payload)):
        try:
            canonical = type(model).model_validate(
                model.model_dump(mode="python", warnings=False), strict=True
            )
        except ValidationError as error:
            raise ContinuationError("Invalid mutable configuration schema") from error
        _require(
            _digest(payload) == _digest(_configuration_projection(canonical)),
            "Noncanonical mutable configuration representation",
        )
        _json_metadata(payload)
    return _digest(
        [
            provider_payload,
            config_payload,
            execution_profile.value,
            instrument,
            str(maximum_position_exposure) if maximum_position_exposure is not None else None,
        ]
    )


def _fingerprint(
    simulator: Simulator | SimulationCheckpoint,
    execution_profile: ExecutionProfile = ExecutionProfile.FULL_NATIVE,
    instrument: str | None = None,
    maximum_position_exposure: Decimal | None = None,
) -> str:
    if isinstance(simulator, Simulator):
        provider, config = simulator.provider_config, simulator.config
    else:
        provider, config = simulator.provider_config, simulator.simulator_config
    return _configuration_fingerprint(
        provider, config, execution_profile, instrument, maximum_position_exposure
    )


def _request_schema(request: OrderRequest) -> None:
    _json_metadata(request.metadata)
    _require(
        isinstance(request.quantity, Decimal)
        and request.quantity.is_finite()
        and request.quantity > 0,
        "Invalid request quantity",
    )
    try:
        canonical = OrderRequest.model_validate(
            {name: getattr(request, name) for name in OrderRequest.model_fields}, strict=True
        )
    except ValidationError as error:
        raise ContinuationError("Invalid mutable request schema") from error
    payload = request.model_dump(mode="json", warnings=False)
    _json_metadata(payload)
    _require(
        _digest(payload) == _digest(canonical.model_dump(mode="json")),
        "Noncanonical request schema representation",
    )


PARTICIPATION_BINDING = "participation"


def _participation_binding(participation: ParticipationConfig) -> str:
    return json.dumps(
        {"lot": str(participation.lot), "rate": str(participation.rate)},
        sort_keys=True,
        separators=(",", ":"),
    )


def _parse_participation(value: str) -> ParticipationConfig:
    try:
        raw = json.loads(value)
        _require(isinstance(raw, dict) and set(raw) == {"lot", "rate"}, "bad keys")
        parsed = ParticipationConfig(rate=Decimal(raw["rate"]), lot=Decimal(raw["lot"]))
        _require(_participation_binding(parsed) == value, "noncanonical")
    except (ValueError, TypeError, ArithmeticError, ContinuationError) as error:
        raise ContinuationError("Invalid participation declaration") from error
    return parsed


@dataclass(frozen=True)
class ContinuationContext:
    run_id: str
    owner_id: str
    config_hash: str
    source_hash: str
    cost_scenario_id: str
    simulator_fingerprint: str
    dependency_versions: tuple[tuple[str, str], ...]
    input_bindings: tuple[tuple[str, str], ...]
    min_order_delay_bars: int
    execution_profile: ExecutionProfile = ExecutionProfile.FULL_NATIVE
    instrument: str | None = None
    maximum_position_exposure: Decimal | None = None

    def __post_init__(self) -> None:
        _require(
            all(
                isinstance(v, str) and v
                for v in (self.run_id, self.owner_id, self.cost_scenario_id)
            ),
            "Invalid context identity",
        )
        for value in (self.config_hash, self.source_hash, self.simulator_fingerprint):
            _require(
                isinstance(value, str)
                and len(value) == 64
                and all(c in "0123456789abcdef" for c in value),
                "Invalid context hash",
            )
        _require(_index(self.min_order_delay_bars), "Invalid delay index")
        _require(isinstance(self.execution_profile, ExecutionProfile), "Invalid execution profile")
        if self.execution_profile == ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE:
            _require(
                isinstance(self.instrument, str) and bool(self.instrument),
                "Native profile requires an instrument",
            )
            _require(
                isinstance(self.maximum_position_exposure, Decimal)
                and self.maximum_position_exposure.is_finite()
                and self.maximum_position_exposure > 0,
                "Native profile requires a positive venue limit",
            )
        else:
            _require(
                self.instrument is None and self.maximum_position_exposure is None,
                "Full native profile has undeclared venue overrides",
            )
        _ = self.participation
        for pairs in (self.dependency_versions, self.input_bindings):
            _require(
                isinstance(pairs, tuple)
                and all(
                    isinstance(p, tuple)
                    and len(p) == 2
                    and all(isinstance(v, str) and v for v in p)
                    for p in pairs
                ),
                "Invalid context binding",
            )
            keys = tuple(p[0] for p in pairs)
            _require(
                keys == tuple(sorted(set(keys))),
                "Context bindings must be sorted without duplicate keys",
            )

    @property
    def participation(self) -> ParticipationConfig | None:
        """Volume-participation declared in the identity; absent means whole-order fills only."""
        declared = dict(self.input_bindings).get(PARTICIPATION_BINDING)
        return None if declared is None else _parse_participation(declared)

    @classmethod
    def for_configuration(
        cls,
        provider_config: ProviderConfig,
        simulator_config: SimulatorConfig,
        *,
        run_id: str,
        owner_id: str,
        config_hash: str,
        source_hash: str,
        cost_scenario_id: str,
        dependency_versions: tuple[tuple[str, str], ...],
        input_bindings: tuple[tuple[str, str], ...] = (),
        min_order_delay_bars: int | None = None,
        execution_profile: ExecutionProfile = ExecutionProfile.FULL_NATIVE,
        instrument: str | None = None,
        maximum_position_exposure: Decimal | None = None,
        participation: ParticipationConfig | None = None,
    ) -> ContinuationContext:
        """Admit original model metadata before any simulator or runtime is constructed."""
        if participation is not None:
            input_bindings = tuple(
                sorted(
                    (
                        *input_bindings,
                        (PARTICIPATION_BINDING, _participation_binding(participation)),
                    )
                )
            )
        return cls(
            run_id,
            owner_id,
            config_hash,
            source_hash,
            cost_scenario_id,
            _configuration_fingerprint(
                provider_config,
                simulator_config,
                execution_profile,
                instrument,
                maximum_position_exposure,
            ),
            dependency_versions,
            input_bindings,
            simulator_config.min_order_delay_bars
            if min_order_delay_bars is None
            else min_order_delay_bars,
            execution_profile,
            instrument,
            maximum_position_exposure,
        )

    @classmethod
    def for_simulator(
        cls,
        simulator: Simulator,
        *,
        run_id: str,
        owner_id: str,
        config_hash: str,
        source_hash: str,
        cost_scenario_id: str,
        dependency_versions: tuple[tuple[str, str], ...],
        input_bindings: tuple[tuple[str, str], ...] = (),
        min_order_delay_bars: int | None = None,
        execution_profile: ExecutionProfile = ExecutionProfile.FULL_NATIVE,
        instrument: str | None = None,
        maximum_position_exposure: Decimal | None = None,
    ) -> ContinuationContext:
        return cls.for_configuration(
            simulator.provider_config,
            simulator.config,
            run_id=run_id,
            owner_id=owner_id,
            config_hash=config_hash,
            source_hash=source_hash,
            cost_scenario_id=cost_scenario_id,
            dependency_versions=dependency_versions,
            input_bindings=input_bindings,
            min_order_delay_bars=min_order_delay_bars,
            execution_profile=execution_profile,
            instrument=instrument,
            maximum_position_exposure=maximum_position_exposure,
            participation=simulator.participation,
        )

    def validate_rates(
        self, *, fx_rates: dict[str, Decimal] | None, swap_rates: dict[str, Decimal] | None
    ) -> None:
        bindings = dict(self.input_bindings)
        for name, rates in (("fx_rates", fx_rates), ("swap_rates", swap_rates)):
            _require(rates is None or isinstance(rates, dict), "Invalid rate mapping")
            supplied = rates or {}
            _require(
                all(
                    isinstance(k, str) and k and isinstance(v, Decimal) and v.is_finite()
                    for k, v in supplied.items()
                ),
                "Rate keys/values must be nonempty and finite Decimals",
            )
            measured = _digest({k: str(v) for k, v in supplied.items()})
            _require(
                (name in bindings and bindings[name] == measured)
                or (name not in bindings and not supplied),
                f"Rate binding hash mismatch: {name}",
            )


def _profile_settings(checkpoint: SimulationCheckpoint, context: ContinuationContext) -> None:
    if context.execution_profile == ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE:
        _require(
            not checkpoint.simulator_config.funding.enabled,
            "Native ecology profile forbids funding",
        )
        _require(not checkpoint.provider_config.pdt_enabled, "Native ecology profile forbids PDT")
        _require(
            checkpoint.provider_config.borrow_rate_annual == 0,
            "Native ecology profile forbids borrow financing",
        )
        _require(
            all(symbol == context.instrument for symbol in checkpoint.account_state.positions),
            "Native profile has a cross-instrument position",
        )


def _allocate(context: ContinuationContext, counter: int, purpose: str) -> UUID:
    return uuid5(
        NAMESPACE_URL,
        json.dumps([context.run_id, context.owner_id, counter, purpose], separators=(",", ":")),
    )
