"""Remaining fixed-schema refusals for the private configuration serializer."""

import pytest

from . import config_serialization_cases as cases


def test_margin_rate_leaf_that_is_not_a_function_wrapper_is_refused(monkeypatch) -> None:
    c = cases.source_case(monkeypatch, "ProviderConfig", "valid")
    fields = c.model.__pydantic_core_schema__["schema"]["fields"]
    fields["initial_margin_rate"]["schema"]["schema"]["type"] = "function-before"
    with pytest.raises(c.shared._ConfigurationShapeRefused, match="STATE"):
        c.shared._configuration_serializer(c.model)
    assert not c.built


@pytest.mark.parametrize("name", ["ProviderConfig", "SimulatorConfig"])
@pytest.mark.parametrize("defect", ["constructor", "arity", "schema_identity"])
def test_serializer_reduction_that_is_not_the_pydantic_original_is_refused(
    monkeypatch, name, defect
) -> None:
    c = cases.source_case(monkeypatch, name, "valid")
    schema = c.model.__pydantic_core_schema__

    class Reducer:
        def __reduce__(self):
            if defect == "constructor":
                return object, (schema, None)
            if defect == "arity":
                return c.shared.SchemaSerializer, (schema,)
            return c.shared.SchemaSerializer, (dict(schema), None)

    type(c.model).__pydantic_serializer__ = Reducer()
    with pytest.raises(c.shared._ConfigurationShapeRefused, match="STATE"):
        c.shared._configuration_serializer(c.model)
    assert not c.built
