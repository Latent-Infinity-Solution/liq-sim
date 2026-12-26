"""Private fixed config serde and actual configuration fingerprint connections."""

import sys

import pytest

from . import config_serialization_cases as cases

fingerprint_spy = cases.fingerprint_spy


@pytest.mark.parametrize("name", ["ProviderConfig", "SimulatorConfig"])
@pytest.mark.parametrize("mutation", cases.MUTATIONS)
def test_unexpected_private_source_shape_refuses_before_construction_or_formatting(
    monkeypatch, name, mutation
):
    c = cases.source_case(monkeypatch, name, mutation)
    if mutation == "valid":
        c.shared._configuration_serializer(c.model)
        assert len(c.built) == 1 and c.built[0]["type"] == "model"
    else:
        with pytest.raises(c.shared._ConfigurationShapeRefused, match="STATE"):
            c.shared._configuration_serializer(c.model)
        assert not c.built
    assert not c.formatted
    assert c.original.__pydantic_core_schema__ is c.public[0]
    assert (
        c.original.__pydantic_serializer__ is c.public[1] and c.original.model_config is c.public[2]
    )


@pytest.mark.parametrize(
    "field",
    [
        "initial_margin_rate",
        "maintenance_margin_rate",
        "borrow_rate_annual",
        "pdt_min_equity",
        "initial_capital",
    ],
)
@pytest.mark.parametrize(
    "consumer,occurrence", [("json", 1), ("fingerprint", 1), ("fingerprint", 2)]
)
def test_effective_decimal_overrides(field, consumer, occurrence, monkeypatch):
    from pydantic_core import PydanticSerializationError

    from liq.sim import continuation_context as context
    from liq.sim.config import ProviderConfig, SimulatorConfig

    provider = ProviderConfig(
        name="metadata", asset_classes=["metadata"], fee_model="metadata", slippage_model="metadata"
    )
    simulator = SimulatorConfig()
    model = simulator if field == "initial_capital" else provider
    target = getattr(model, field)
    primary, calls, returned = MemoryError("owned decimal callback"), [], []
    cause, prior = LookupError("owned cause"), ArithmeticError("owned context")
    try:
        raise prior
    except ArithmeticError:
        try:
            raise primary from cause
        except MemoryError:
            tail = primary.__traceback__
    shared = sys.modules.get("liq.sim.config_serialization")
    original = getattr(shared, "_decimal_text", lambda value: None if value is None else str(value))

    def callback(value):
        if value is target:
            calls.append(value)
            if len(calls) == occurrence:
                raise primary
        return original(value)

    if shared is not None:
        monkeypatch.setattr(shared, "_decimal_text", callback)
    with pytest.raises((MemoryError, PydanticSerializationError)) as caught:
        if consumer == "fingerprint":
            returned.append(context._configuration_fingerprint(provider, simulator))
        elif shared is not None:
            returned.append(shared._configuration_json(model))
        else:
            returned.append(model.model_dump_json())
    pending: list[BaseException] = [caught.value]
    seen = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        pending.extend(x for x in (error.__cause__, error.__context__) if x is not None)
    if consumer == "json":
        assert type(caught.value) is PydanticSerializationError
    else:
        assert id(primary) in seen
    assert calls == [target] * occurrence and not returned
    assert primary.__cause__ is cause and primary.__context__ is prior
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail


def test_fingerprint_routes_original_and_canonical_json_with_original_flags(fingerprint_spy):
    s = fingerprint_spy
    assert s.context._configuration_fingerprint(s.provider, s.simulator) == "owned-digest"
    projections = [event[1:] for event in s.events if event[0] == "projection"]
    assert projections == [
        (s.provider, False),
        (s.simulator, False),
        (s.canonical["provider"], True),
        (s.canonical["simulator"], True),
    ]
    assert [event[0] for event in s.events] == [
        "projection",
        "projection",
        "python",
        "validate",
        "digest",
        "projection",
        "digest",
        "python",
        "validate",
        "digest",
        "projection",
        "digest",
        "digest",
    ]
    assert all(event[2] is False for event in s.events if event[0] == "python")
    assert all(event[2] is True for event in s.events if event[0] == "validate")


def test_fingerprint_metadata_refuses_before_projection_or_canonical_construction(fingerprint_spy):
    s = fingerprint_spy
    s.provider.fee_params = ()
    with pytest.raises(s.context.ContinuationError):
        s.context._configuration_fingerprint(s.provider, s.simulator)
    assert not s.events


def test_private_serializer_builder_is_connected_to_both_fixed_output_wrappers(monkeypatch):
    from liq.sim import config_serialization as shared

    events, model, payload = [], object.__new__(shared.ProviderConfig), object()

    class Encoded:
        def decode(self):
            events.append(("decode",))
            return "owned-json"

    class Serializer:
        def to_json(self, supplied):
            assert supplied is model
            events.append(("json",))
            return Encoded()

        def to_python(self, supplied, *, mode, warnings):
            assert supplied is model
            events.append(("python", mode, warnings))
            return payload

    def builder(supplied):
        assert supplied is model
        events.append(("build",))
        return Serializer()

    monkeypatch.setattr(shared, "_configuration_serializer", builder)
    assert shared._configuration_json(model) == "owned-json"
    assert shared._configuration_projection(model, warnings=False) is payload
    assert shared._configuration_projection(model) is payload
    assert events == [
        ("build",),
        ("json",),
        ("decode",),
        ("build",),
        ("python", "json", False),
        ("build",),
        ("python", "json", True),
    ]


@pytest.mark.parametrize("name", ["ProviderConfig", "SimulatorConfig"])
def test_private_fixed_schema_copy_scope_and_effective_model_root(name, monkeypatch):
    from liq.sim import config_serialization as shared
    from liq.sim import continuation_context as context

    cls = getattr(shared, name)
    options = {
        "name": "metadata",
        "asset_classes": ["metadata"],
        "fee_model": "metadata",
        "slippage_model": "metadata",
    }
    model = cls(**options) if name == "ProviderConfig" else cls()
    schemas = {mode: cls.model_json_schema(mode=mode) for mode in ("validation", "serialization")}
    python = model.model_dump(mode="python")
    direct, projection = model.model_dump_json(), model.model_dump(mode="json")
    original, serializer, config = (
        cls.__pydantic_core_schema__,
        cls.__pydantic_serializer__,
        cls.model_config,
    )
    source = original["schema"] if name == "SimulatorConfig" else original
    fresh = shared._configuration_serializer(model)
    root = fresh.__reduce__()[1][0]
    assert type(root) is dict
    assert root["type"] == "model" and root is not source
    assert root["cls"] is cls and root["config"] is source["config"]
    fields, old = root["schema"]["fields"], source["schema"]["fields"]
    assert root["schema"] is not source["schema"] and fields is not old
    assert list(fields) == list(old)
    selected = (
        ("initial_capital",)
        if name == "SimulatorConfig"
        else (
            "initial_margin_rate",
            "maintenance_margin_rate",
            "borrow_rate_annual",
            "pdt_min_equity",
        )
    )
    for field, node in fields.items():
        if field not in selected:
            assert node is old[field]
        else:
            assert node is not old[field] and node["schema"] is not old[field]["schema"]
            assert node["schema"]["schema"] is old[field]["schema"]["schema"]
            assert node["schema"]["default"] is old[field]["schema"]["default"]
            assert python[field] is getattr(model, field)
            override = node["schema"]["serialization"]
            assert override["function"] is shared._decimal_text and override["when_used"] == "json"
            assert override["return_schema"] == (
                {"type": "nullable", "schema": {"type": "str"}}
                if field == "borrow_rate_annual"
                else {"type": "str"}
            )
    assert (
        cls.__pydantic_core_schema__ is original
        and cls.__pydantic_serializer__ is serializer
        and cls.model_config is config
    )
    assert shared._configuration_json(model) == direct
    assert shared._configuration_projection(model) == projection
    assert {mode: cls.model_json_schema(mode=mode) for mode in schemas} == schemas
    provider = (
        model
        if name == "ProviderConfig"
        else shared.ProviderConfig(
            name="metadata",
            asset_classes=["metadata"],
            fee_model="metadata",
            slippage_model="metadata",
        )
    )
    simulator = model if name == "SimulatorConfig" else shared.SimulatorConfig()
    private = context._configuration_projection
    monkeypatch.setattr(
        context,
        "_configuration_projection",
        lambda value, warnings=True: value.model_dump(mode="json", warnings=warnings),
    )
    expected = context._configuration_fingerprint(provider, simulator)
    monkeypatch.setattr(context, "_configuration_projection", private)
    assert context._configuration_fingerprint(provider, simulator) == expected
