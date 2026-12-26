"""Owned configuration fingerprint and fixed-schema source markers."""

import copy
from types import SimpleNamespace
from typing import Literal, TypeAlias, assert_never, get_args

import pytest

Mutation: TypeAlias = Literal[
    "valid",
    "outer_kind",
    "outer_serialization",
    "model_cls",
    "custom_init",
    "root_model",
    "fields_kind",
    "field_order",
    "field_kind",
    "default_kind",
    "default_identity",
    "selected_serialization",
    "leaf_kind",
    "leaf_serialization",
    "validator",
    "nullable",
]
MUTATIONS = get_args(Mutation)


@pytest.fixture
def fingerprint_spy(monkeypatch):
    from liq.sim import continuation_context as context

    events = []

    class Model:
        def __init__(self, label):
            self.label = label
            self.fee_params, self.slippage_params = {}, {}

        def model_dump(self, *, mode, warnings=True):
            events.append(("legacy" if mode == "json" else "python", self, warnings))
            return {"label": self.label}

        @classmethod
        def model_validate(cls, value, *, strict):
            events.append(("validate", value, strict))
            return canonical[value["label"]]

    provider, simulator = Model("provider"), Model("simulator")
    canonical = {"provider": Model("provider"), "simulator": Model("simulator")}

    def projection(model, *, warnings=True):
        events.append(("projection", model, warnings))
        return {"label": model.label}

    def digest(value):
        events.append(("digest", value))
        return "owned-digest"

    monkeypatch.setattr(context, "_configuration_projection", projection, raising=False)
    monkeypatch.setattr(context, "_digest", digest)
    return SimpleNamespace(
        context=context,
        events=events,
        provider=provider,
        simulator=simulator,
        canonical=canonical,
    )


def source_case(monkeypatch, name, mutation: Mutation):
    from liq.sim import config_serialization as shared

    original = getattr(shared, name)
    public = (
        original.__pydantic_core_schema__,
        original.__pydantic_serializer__,
        original.model_config,
    )
    schema = copy.deepcopy(public[0])
    model_node = schema["schema"] if name == "SimulatorConfig" else schema
    fields = model_node["schema"]["fields"]
    names = (
        ("initial_capital",)
        if name == "SimulatorConfig"
        else (
            "initial_margin_rate",
            "maintenance_margin_rate",
            "borrow_rate_annual",
            "pdt_min_equity",
        )
    )
    built, formatted = [], []

    class Fresh:
        def __init__(self, selected, *, config):
            built.append(selected)

    class Reducer:
        def __reduce__(self):
            return Fresh, (schema, None)

    class Fixed:
        __pydantic_core_schema__ = schema
        __pydantic_serializer__ = Reducer()
        model_fields = original.model_fields
        validate_margin_rate = vars(original).get("validate_margin_rate")
        validate_checkpointing = vars(original).get("validate_checkpointing")

    model_node["cls"] = Fixed
    model_node["schema"]["model_name"] = Fixed.__name__
    if name == "ProviderConfig":
        for field in names[:2]:
            fields[field]["schema"]["schema"]["function"]["function"] = Fixed.validate_margin_rate
    default = fields[names[0]]["schema"]
    leaf = default["schema"]
    deepest = leaf["schema"] if name == "ProviderConfig" else leaf
    match mutation:
        case "valid":
            pass
        case "outer_kind":
            schema["type"] = "function-before"
        case "outer_serialization":
            schema["serialization"] = {"type": "any"}
        case "model_cls":
            model_node["cls"] = object
        case "custom_init":
            model_node["custom_init"] = True
        case "root_model":
            model_node["root_model"] = True
        case "fields_kind":
            model_node["schema"]["type"] = "typed-dict"
        case "field_order":
            model_node["schema"]["fields"] = dict(reversed(list(fields.items())))
        case "field_kind":
            fields[names[0]]["type"] = "typed-dict-field"
        case "default_kind":
            default["type"] = "nullable"
        case "default_identity":
            default["default"] = object()
        case "selected_serialization":
            default["serialization"] = {"type": "any"}
        case "leaf_kind":
            deepest["type"] = "int"
        case "leaf_serialization":
            deepest["serialization"] = {"type": "any"}
        case "validator":
            node = schema if name == "SimulatorConfig" else leaf
            node["function"]["function"] = lambda value: value
        case "nullable":
            node = (
                fields["borrow_rate_annual"]["schema"]["schema"]
                if name == "ProviderConfig"
                else leaf
            )
            node["type"] = "list"
        case unexpected:
            assert_never(unexpected)
    monkeypatch.setattr(shared, name, Fixed)
    monkeypatch.setattr(shared, "SchemaSerializer", Fresh)
    monkeypatch.setattr(shared, "_decimal_text", lambda value: formatted.append(value))
    return SimpleNamespace(
        shared=shared,
        model=Fixed(),
        built=built,
        formatted=formatted,
        original=original,
        public=public,
    )
