"""Lightweight shared base for strict user-input configuration models.

Booleans and numbers never stand in for each other
--------------------------------------------------
Pydantic's lax mode reads ``True`` as ``1`` in a ``float`` or ``int`` field
and ``1``, ``0``, ``"true"`` or ``"off"`` as a boolean in a ``bool`` field.
YAML 1.1 makes the first one easy to hit by accident: an unquoted ``yes``,
``on`` or ``true`` is a boolean, so ``duration_seconds: yes`` used to run a
one-second observation.  Every model built on :class:`StrictFrozenModel`
therefore validates under two rules, applied once to its whole core schema
so that no field declaration has to repeat them:

* a ``float`` or ``int`` position -- at any depth, inside lists, tuples,
  dicts and unions -- refuses a boolean (Python ``bool`` or ``numpy.bool_``)
  with Pydantic's ``float_type`` / ``int_type`` error at the field's
  location and a message naming the boolean;
* a ``bool`` position accepts only a boolean, never a number or a string.

Nothing else about the number positions changes: an integer is still
accepted where a float is asked for, and a field that accepted a numeric
string (``"2.5"``, ``"1e8"``) before still does.  Fields declared with
``strict=True`` already refused both booleans and strings and keep doing so.
"""

from __future__ import annotations

from typing import Any, Final, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, TypeAdapter
from pydantic_core import PydanticCustomError, SchemaValidator, core_schema
from typing_extensions import override

__all__ = [
    "NumbersRefuseBooleans",
    "StrictFrozenModel",
    "number_strict_adapter",
    "refuse_booleans_in_numbers",
]

#: Metadata key marking a number guard this module inserted, so a schema
#: walked twice (an embedded model reused by an outer one) is not wrapped twice.
_GUARD_KEY: Final = "radiosim_bool_not_number_guard"

_NUMBER_TYPES: Final = frozenset({"float", "int"})

#: Schema keys whose values are not validation schemas to walk.
_OPAQUE_KEYS: Final = frozenset({"metadata", "cls", "function", "serialization"})


#: The refusals use Pydantic's own ``float_type`` / ``int_type`` error types
#: -- the code a strict field already reports for a boolean -- so every
#: consumer that re-raises or groups errors by type
#: (``ValidationError.from_exception_data`` accepts only known types) handles
#: them unchanged; the message names the boolean.


def _is_boolean(value: object) -> bool:
    """Python ``bool`` or ``numpy.bool_`` (which lax and strict floats accept)."""
    return isinstance(value, (bool, np.bool_))


def _boolean_text(value: object) -> dict[str, str]:
    return {"value": "true" if bool(value) else "false"}


def _refuse_boolean_float(value: Any) -> Any:
    if _is_boolean(value):
        raise PydanticCustomError(
            "float_type",
            "Input should be a number, not a boolean ({value}); "
            "a YAML true/false/yes/no/on/off is a boolean",
            _boolean_text(value),
        )
    return value


def _refuse_boolean_int(value: Any) -> Any:
    if _is_boolean(value):
        raise PydanticCustomError(
            "int_type",
            "Input should be an integer, not a boolean ({value}); "
            "a YAML true/false/yes/no/on/off is a boolean",
            _boolean_text(value),
        )
    return value


_REFUSERS: Final = {"float": _refuse_boolean_float, "int": _refuse_boolean_int}


def _guarded(number_schema: dict[str, Any]) -> dict[str, Any]:
    guard = core_schema.no_info_before_validator_function(
        _REFUSERS[number_schema["type"]], core_schema.any_schema()
    )
    guard["schema"] = number_schema  # pyright: ignore[reportGeneralTypeIssues]
    guard["metadata"] = {_GUARD_KEY: True}
    return guard  # pyright: ignore[reportReturnType]


def _rewrite(node: Any, owner: type | None) -> Any:
    """Return ``node`` with every number position guarded and every bool strict.

    The walk stops at a ``model`` schema of any class but ``owner``: a nested
    :class:`StrictFrozenModel` rewrote its own schema when it was built, and
    a model of any other base keeps its own rules.  Serialization schemas are
    left alone.
    """
    if isinstance(node, list):
        return [_rewrite(item, owner) for item in cast(list[Any], node)]
    if isinstance(node, tuple):
        return tuple(_rewrite(item, owner) for item in cast(tuple[Any, ...], node))
    if not isinstance(node, dict):
        return node
    schema = cast(dict[str, Any], node)
    kind = schema.get("type")
    if kind == "model" and schema.get("cls") is not owner:
        return schema
    metadata = schema.get("metadata")
    if isinstance(metadata, dict) and cast(dict[str, Any], metadata).get(_GUARD_KEY):
        return schema
    if kind in _NUMBER_TYPES:
        return _guarded(dict(schema))
    if kind == "bool":
        return {**schema, "strict": True}
    rewritten: dict[str, Any] = {
        key: (value if key in _OPAQUE_KEYS else _rewrite(value, owner))
        for key, value in schema.items()
        if not (kind == "union" and key == "choices")
    }
    if kind == "union":
        choices = cast(list[Any], schema["choices"])
        rewritten["choices"] = [_labelled_choice(choice, owner) for choice in choices]
    return rewritten


def _labelled_choice(choice: Any, owner: type | None) -> Any:
    """Rewrite one union choice under the label it had before.

    A union error's location names the choice that failed by its validator's
    name, so a guarded ``constrained-float`` choice would otherwise report as
    ``function-before[refuse_boolean(), constrained-float]``.  A choice that
    already carries a label keeps it; a choice the rewrite did not change, or
    whose name cannot be taken without the outer definitions, stays as it is.
    """
    if isinstance(choice, tuple):
        schema, label = cast(tuple[Any, str], choice)
        return (_rewrite(schema, owner), label)
    rewritten = _rewrite(choice, owner)
    if rewritten == choice:
        return rewritten
    try:
        label = SchemaValidator(choice).title
    except Exception:  # a definition-ref needs the outer definitions
        return rewritten
    return (rewritten, label)


def refuse_booleans_in_numbers(
    schema: core_schema.CoreSchema, owner: type | None = None
) -> core_schema.CoreSchema:
    """Apply the two rules of this module to one core schema.

    ``owner`` is the model whose own schema this is; any other model met in
    the walk is left as it is.
    """
    return _rewrite(schema, owner)


class NumbersRefuseBooleans:
    """``Annotated`` marker applying the same rules to a bare type.

    For values validated outside a model, such as a sky loader's option
    checked against the loader's own parameter annotation:
    ``TypeAdapter(Annotated[float | None, NumbersRefuseBooleans()])``.
    """

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return refuse_booleans_in_numbers(handler(source))


def number_strict_adapter(annotation: Any) -> TypeAdapter[Any]:
    """A ``TypeAdapter`` for ``annotation`` under the rules of this module."""
    from typing import Annotated

    return TypeAdapter(Annotated[annotation, NumbersRefuseBooleans()])


class StrictFrozenModel(BaseModel, frozen=True):
    """Shared base for every concrete user-input model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @override
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /
    ) -> core_schema.CoreSchema:
        return refuse_booleans_in_numbers(handler(source), owner=source)
