"""Private fixed configuration serializers with fallible Decimal text leaves."""

from decimal import Decimal
from types import MethodType
from typing import assert_never

from pydantic import JsonValue
from pydantic_core import SchemaSerializer, core_schema

from liq.sim.config import ProviderConfig, SimulatorConfig


class _ConfigurationShapeRefused(ValueError):
    """The admitted fixed configuration serializer source shape changed."""


def _shape(condition: bool) -> None:
    if not condition:
        raise _ConfigurationShapeRefused("STATE")


def _decimal_text(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _configuration_schema(
    model: ProviderConfig | SimulatorConfig,
) -> core_schema.ModelSchema:
    cls = type(model)
    _shape(cls in (ProviderConfig, SimulatorConfig))
    root = cls.__pydantic_core_schema__
    match model:
        case ProviderConfig():
            names = (
                "initial_margin_rate",
                "maintenance_margin_rate",
                "borrow_rate_annual",
                "pdt_min_equity",
            )
            expected = {
                "type",
                "cls",
                "schema",
                "custom_init",
                "root_model",
                "config",
                "ref",
                "metadata",
            }
        case SimulatorConfig():
            _shape(
                type(root) is dict
                and set(root) == {"type", "function", "schema", "ref", "metadata"}
            )
            if root["type"] != "function-after":
                raise _ConfigurationShapeRefused("STATE")
            function = root["function"]
            _shape(
                set(function) == {"type", "function"}
                and function["type"] == "no-info"
                and function["function"] is vars(SimulatorConfig)["validate_checkpointing"]
            )
            root = root["schema"]
            names = ("initial_capital",)
            expected = {"type", "cls", "schema", "custom_init", "root_model", "config"}
        case unreachable:
            assert_never(unreachable)
    _shape(type(root) is dict and set(root) == expected)
    if root["type"] != "model":
        raise _ConfigurationShapeRefused("STATE")
    _shape(root["cls"] is cls and root["custom_init"] is False and root["root_model"] is False)
    fields = root["schema"]
    _shape(
        type(fields) is dict and set(fields) == {"type", "model_name", "fields", "computed_fields"}
    )
    if fields["type"] != "model-fields":
        raise _ConfigurationShapeRefused("STATE")
    _shape(
        fields["model_name"] == cls.__name__
        and fields["computed_fields"] == []
        and type(fields["fields"]) is dict
        and tuple(fields["fields"]) == tuple(cls.model_fields)
    )
    selected = fields["fields"].copy()
    for name in names:
        field = selected[name]
        _shape(
            type(field) is dict
            and set(field) == {"type", "schema", "metadata"}
            and field["type"] == "model-field"
        )
        schema = field["schema"]
        _shape(type(schema) is dict and set(schema) == {"type", "schema", "default"})
        if schema["type"] != "default":
            raise _ConfigurationShapeRefused("STATE")
        _shape(schema["default"] is cls.model_fields[name].default)
        leaf = schema["schema"]
        nullable = name == "borrow_rate_annual"
        if name in ("initial_margin_rate", "maintenance_margin_rate"):
            _shape(set(leaf) == {"type", "function", "schema"})
            if leaf["type"] != "function-after":
                raise _ConfigurationShapeRefused("STATE")
            function = leaf["function"]
            _shape(set(function) == {"type", "function"} and function["type"] == "no-info")
            callback = function["function"]
            _shape(
                type(callback) is MethodType
                and callback.__self__ is ProviderConfig
                and callback.__func__ is vars(ProviderConfig)["validate_margin_rate"].__func__
            )
            leaf = leaf["schema"]
        elif nullable:
            _shape(set(leaf) == {"type", "schema"})
            if leaf["type"] != "nullable":
                raise _ConfigurationShapeRefused("STATE")
            leaf = leaf["schema"]
        _shape(type(leaf) is dict and set(leaf) == {"type"} and leaf["type"] == "decimal")
        copied = schema.copy()
        result = core_schema.str_schema()
        copied["serialization"] = core_schema.plain_serializer_function_ser_schema(
            _decimal_text,
            when_used="json",
            return_schema=core_schema.nullable_schema(result) if nullable else result,
        )
        selected[name] = {**field, "schema": copied}
    return {**root, "schema": {**fields, "fields": selected}}


def _configuration_serializer(model: ProviderConfig | SimulatorConfig) -> SchemaSerializer:
    constructor, args = model.__pydantic_serializer__.__reduce__()
    if (
        constructor is not SchemaSerializer
        or len(args) != 2
        or args[0] is not type(model).__pydantic_core_schema__
    ):
        raise _ConfigurationShapeRefused("STATE")
    return SchemaSerializer(_configuration_schema(model), config=args[1])


def _configuration_json(model: ProviderConfig | SimulatorConfig) -> str:
    return _configuration_serializer(model).to_json(model).decode()


def _configuration_projection(
    model: ProviderConfig | SimulatorConfig, *, warnings: bool = True
) -> JsonValue:
    return _configuration_serializer(model).to_python(model, mode="json", warnings=warnings)
