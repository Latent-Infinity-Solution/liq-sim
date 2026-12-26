"""Neutral model-error translation; no financial values or native positive unit."""

import msgspec
import pytest
from pydantic import BaseModel, ValidationError

from liq.sim.continuation_codec import _decode_model
from liq.sim.continuation_context import ContinuationError


@pytest.mark.parametrize("watch_display", [False, True])
def test_custom_model_refusal_keeps_original_without_rendering_input(
    monkeypatch: pytest.MonkeyPatch, watch_display: bool
) -> None:
    class Labels(BaseModel):
        label: str

    rendered: list[str] = []

    class WatchedValidationError(ValidationError):
        def __str__(self) -> str:
            rendered.append("rendered")
            return "ORIGINAL_NEUTRAL_DIAGNOSTIC"

    original_validate = Labels.model_validate
    originals: list[ValidationError] = []
    original_input = {"label": None}

    def observed(_cls: type[Labels], value: object) -> Labels:
        assert value is original_input
        try:
            return original_validate(value)
        except ValidationError as error:
            error = (
                WatchedValidationError.from_exception_data(
                    "Labels", [{"type": "string_type", "loc": ("label",), "input": None}]
                )
                if watch_display
                else error
            )
            originals.append(error)
            raise error

    monkeypatch.setattr(Labels, "model_validate", classmethod(observed))
    with pytest.raises(msgspec.ValidationError) as caught:
        msgspec.convert(original_input, type=Labels, dec_hook=_decode_model)

    assert rendered == [], "The original model diagnostic was rendered inside native conversion"
    cause = caught.value.__cause__
    assert type(cause) is ContinuationError
    assert str(cause) == "Invalid continuation model"
    assert len(originals) == 1 and cause.__cause__ is originals[0]
    assert originals[0].__traceback__ is not None
    assert str(caught.value) == "Invalid continuation model"
    assert rendered == []


def test_custom_model_unexpected_failure_remains_the_original_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Labels(BaseModel):
        label: str

    original = RuntimeError("neutral unexpected failure")

    def fail(_cls: type[Labels], _value: object) -> Labels:
        raise original

    monkeypatch.setattr(Labels, "model_validate", classmethod(fail))
    with pytest.raises(RuntimeError) as caught:
        msgspec.convert({"label": "neutral"}, type=Labels, dec_hook=_decode_model)
    assert caught.value is original


def test_custom_neutral_model_success_keeps_the_existing_value_route() -> None:
    class Labels(BaseModel):
        label: str

    decoded = msgspec.convert({"label": "neutral"}, type=Labels, dec_hook=_decode_model)
    assert type(decoded) is Labels
    assert decoded.label == "neutral"
