from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

ParamValue = float | bool | str
ParamKind = Literal["float", "int", "bool", "choice"]


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    kind: ParamKind
    default: ParamValue
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[str, ...] | None = None
    help: str | None = None


def resolve_params(
    specs: Sequence[ParamSpec],
    raw: Mapping[str, ParamValue],
) -> dict[str, ParamValue]:
    """Fill defaults and validate raw values; raise ValueError on bad input."""
    unknown = sorted(set(raw) - {spec.key for spec in specs})
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(unknown)}")
    return {
        spec.key: _resolve_one(spec, raw.get(spec.key, spec.default)) for spec in specs
    }


def _resolve_one(spec: ParamSpec, value: ParamValue) -> ParamValue:
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{spec.key}: expected a boolean")
        return value
    if spec.kind == "choice":
        if value not in (spec.options or ()):
            raise ValueError(f"{spec.key}: expected one of {spec.options}")
        return value
    return _resolve_number(spec, value)


def _resolve_number(spec: ParamSpec, value: ParamValue) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{spec.key}: expected a number")
    if spec.kind == "int" and value != int(value):
        raise ValueError(f"{spec.key}: expected an integer")
    number = int(value) if spec.kind == "int" else float(value)
    if spec.min is not None and number < spec.min:
        raise ValueError(f"{spec.key}: {number} is below the minimum {spec.min}")
    if spec.max is not None and number > spec.max:
        raise ValueError(f"{spec.key}: {number} is above the maximum {spec.max}")
    return number
