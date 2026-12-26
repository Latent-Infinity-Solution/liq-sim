"""Exact native continuation encoding and raw typed-payload shape checks."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from decimal import Decimal
from typing import Any

import msgspec
from liq.core import PortfolioState, Position
from pydantic import BaseModel, ValidationError

from liq.sim.continuation_context import ContinuationError, _require
from liq.sim.continuation_state import SimulatorContinuation
from liq.sim.continuation_validation import _validate


def _check_shape(raw: Any, decoded: object) -> None:
    if is_dataclass(decoded) and not isinstance(decoded, type):
        names = {f.name for f in fields(decoded)}
        _require(isinstance(raw, dict) and set(raw) == names, "Unknown or missing record fields")
        for name in names:
            _check_shape(raw[name], getattr(decoded, name))
    elif isinstance(decoded, BaseModel):
        names = set(type(decoded).model_fields)
        _require(isinstance(raw, dict) and set(raw) == names, "Unknown or missing model fields")
        for name in names:
            _check_shape(raw[name], getattr(decoded, name))
    elif isinstance(decoded, Decimal):
        _require(
            isinstance(raw, str) and decoded.is_finite() and Decimal(raw) == decoded,
            "Decimal scalar encoding must be a finite exact string",
        )
    elif type(decoded) in (str, bool, int, float):
        _require(type(raw) is type(decoded) and raw == decoded, "Noncanonical scalar encoding")
    elif isinstance(decoded, dict):
        _require(isinstance(raw, dict) and set(raw) == set(decoded), "Mapping shape mismatch")
        for key, value in decoded.items():
            _check_shape(raw[key], value)
    elif isinstance(decoded, tuple | list):
        _require(
            isinstance(raw, list | tuple) and len(raw) == len(decoded), "Sequence shape mismatch"
        )
        for original, value in zip(raw, decoded, strict=True):
            _check_shape(original, value)


def _encode_model(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError("Unsupported continuation value")


def _decode_model(target: type, value: Any) -> object:
    if issubclass(target, BaseModel):
        _require(
            isinstance(value, dict) and set(value) == set(target.model_fields),
            "Invalid model fields",
        )
        if target is PortfolioState:
            _require(isinstance(value["positions"], dict), "Invalid portfolio positions model")
            value = dict(value)
            value["positions"] = {
                symbol: _decode_model(Position, position)
                for symbol, position in value["positions"].items()
            }
        try:
            decoded = target.model_validate(value)
        except ValidationError as error:
            raise ContinuationError("Invalid continuation model") from error
        if target is Position and value["avg_entry_price"] is None:
            # Native Position construction permits this optional alias to stay absent.
            decoded = decoded.model_copy(update={"avg_entry_price": None})
        return decoded
    raise TypeError("Unsupported continuation model")


def encode_continuation(saved: SimulatorContinuation) -> bytes:
    _validate(saved, saved.context)
    return msgspec.msgpack.encode(saved, enc_hook=_encode_model, order="deterministic")


def _parse_continuation(payload: bytes) -> tuple[Any, SimulatorContinuation]:
    """Return fixed parsed owners without performing the later output-producing validation."""
    data = msgspec.msgpack.decode(payload)
    _require(
        isinstance(data, dict) and set(data) == {f.name for f in fields(SimulatorContinuation)},
        "Missing or unknown session schema fields",
    )
    saved = msgspec.convert(data, type=SimulatorContinuation, dec_hook=_decode_model)
    _check_shape(data, saved)
    state = saved.native_checkpoint.random_state
    saved.native_checkpoint.random_state = (state[0], tuple(state[1]), state[2])
    return data, saved


def decode_continuation(payload: bytes) -> SimulatorContinuation:
    try:
        # Retain the original raw graph until complete validation has finished.
        _raw, saved = _parse_continuation(payload)
        _validate(saved, saved.context)
        return saved
    except (msgspec.DecodeError, TypeError, ValueError, IndexError) as error:
        raise ContinuationError("Invalid continuation schema or required state") from error
