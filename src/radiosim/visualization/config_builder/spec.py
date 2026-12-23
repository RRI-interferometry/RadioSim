"""Compile the config models into the builder page's form spec.

The spec is generated from the models every time the page is built, never
from a copy kept by hand:

* ``RadioSimConfig.model_json_schema()`` gives every section, every model
  (``$defs``), discriminated unions, allowed values, bounds, ``required``
  lists and defaults;
* ``sky_model.sources`` entries are dispatched by
  :func:`radiosim.io.config.parse_sky_source_config`, which the JSON schema
  cannot show (it shows only the base ``SkySourceConfig``).  The spec replaces
  that node by a union over ``kind``: the built-in discriminated union, plus
  one variant for every other registered loader name or alias, whose
  ``options`` come from the loader's ``config_fields`` and parameter
  annotations;
* field help comes from the model classes' docstrings and comments
  (:mod:`.docs`), and required-choice guidance from the models' own refusal
  messages, obtained by validating an empty entry of each model;
* scalar resolution comes from :mod:`radiosim.io.yaml_loader`'s resolver
  table, so a value written in the page is read back by ``load_config``
  exactly as the page shows it.

Every schema node is given a widget kind here.  A node shape with no widget
raises :class:`BuilderSchemaError`, so the page cannot be generated while not
knowing a field; :func:`uncovered_fields` lists every model field (walked from
the Python classes, not from the JSON schema) the spec does not render.
"""

from __future__ import annotations

import copy
import inspect
import re
import typing
from collections.abc import Iterator, Mapping
from functools import cache
from typing import Any, cast, get_args

from pydantic import BaseModel, TypeAdapter, ValidationError

from radiosim.visualization.config_builder.docs import class_docs, readings

#: Version tag of the spec layout the page's JavaScript reads.
SPEC_FORMAT = "radiosim.config-builder.spec.v1"

#: Prefix of the inventory entries of a registered loader's ``options``.
OPTIONS_OWNER_PREFIX = "options:"

_NUMBER_BOUNDS = {
    "minimum": "min",
    "ge": "min",
    "maximum": "max",
    "le": "max",
    "exclusiveMinimum": "xmin",
    "gt": "xmin",
    "exclusiveMaximum": "xmax",
    "lt": "xmax",
}
_IGNORED_KEYS = frozenset({"title", "description", "default", "examples"})
_GENERIC_MISSING = "Field required"


class BuilderSchemaError(RuntimeError):
    """A config schema node the builder has no widget for."""


# ---------------------------------------------------------------------------
# Python model graph (independent of the JSON schema)
# ---------------------------------------------------------------------------


def _models_in(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
        return
    for argument in get_args(annotation):
        yield from _models_in(argument)


def _root_models() -> tuple[type[BaseModel], ...]:
    from radiosim.io.config import (
        _SKY_SOURCE_CONFIG_UNION,  # pyright: ignore[reportPrivateUsage]
        CustomRegisteredSourceConfig,
        RadioSimConfig,
    )

    return (
        RadioSimConfig,
        *_models_in(_SKY_SOURCE_CONFIG_UNION),
        CustomRegisteredSourceConfig,
    )


@cache
def reachable_models() -> dict[str, type[BaseModel]]:
    """Every model class a document can reach, by class name.

    The walk follows ``model_fields`` annotations from ``RadioSimConfig`` and
    the sky-source classes, so it sees a field whether or not the JSON schema
    shows it.
    """
    found: dict[str, type[BaseModel]] = {}
    pending = list(_root_models())
    while pending:
        model = pending.pop()
        name = model.__name__
        if name in found:
            if found[name] is not model:
                raise BuilderSchemaError(
                    f"two config models share the name {name!r}: "
                    f"{found[name].__module__} and {model.__module__}"
                )
            continue
        found[name] = model
        for info in model.model_fields.values():
            pending.extend(_models_in(info.annotation))
    return found


def _field_name(model: type[BaseModel], name: str) -> str:
    info = model.model_fields[name]
    return info.alias or name


def model_field_inventory(
    models: Mapping[str, type[BaseModel]] | None = None,
) -> set[tuple[str, str]]:
    """``(model, field)`` for every field of every reachable model, plus
    ``("options:<kind>", option)`` for every option of every registered loader
    kind that a document reaches through ``options``.

    ``models`` replaces the table of :func:`reachable_models` (by class name).
    """
    table = reachable_models() if models is None else models
    inventory = {
        (name, _field_name(model, field))
        for name, model in table.items()
        for field in model.model_fields
    }
    for kind, definition in _custom_source_kinds().items():
        for option in definition.config_fields.values():
            inventory.add((OPTIONS_OWNER_PREFIX + kind, option))
    return inventory


# ---------------------------------------------------------------------------
# Registered loader kinds outside the built-in union
# ---------------------------------------------------------------------------


def _custom_source_kinds() -> dict[str, Any]:
    from radiosim.core.sky.registry import loader_registry
    from radiosim.io.config import (
        _BUILTIN_SKY_SOURCE_KINDS,  # pyright: ignore[reportPrivateUsage]
    )

    names = [*loader_registry.names(), *loader_registry.aliases()]
    return {
        name: loader_registry.definition(name)
        for name in sorted(set(names))
        if name not in _BUILTIN_SKY_SOURCE_KINDS
    }


def _option_refusals(kind: str, options: list[str]) -> dict[str, str]:
    """Option name -> the refusal a source of ``kind`` with no options gives.

    Each message comes from the rule ``parse_sky_source_config`` applies
    (catalogue conventions, the VizieR host, the diffuse output frame and
    conventions); a message is filed under the first option it names.
    """
    from radiosim.core.sky.loaders.diffuse import diffuse_convention_issues
    from radiosim.core.sky.loaders.vizier.conventions import (
        catalogue_entry_for_kind,
        missing_catalogue_options,
    )
    from radiosim.io.config import (
        _diffuse_model,  # pyright: ignore[reportPrivateUsage]
        _require_diffuse_output_frame,  # pyright: ignore[reportPrivateUsage]
    )
    from radiosim.utils.vizier_host import validate_vizier_host

    messages: list[str] = []
    entry = catalogue_entry_for_kind(kind, {})
    if entry is not None:
        messages.extend(missing_catalogue_options(entry, {}))
    if "vizier_host" in options:
        try:
            _ = validate_vizier_host(None, where="options.vizier_host")
        except ValueError as error:
            messages.append(str(error))
    try:
        _require_diffuse_output_frame(kind, {}, field_name="options")
    except ValueError as error:
        messages.append(str(error))
    model = _diffuse_model(kind, {})
    if model is not None:
        messages.extend(
            diffuse_convention_issues(
                model,
                include_cmb=False,
                haslam_spectral_index=None,
                cmb_brightness=None,
            )
        )
    found: dict[str, str] = {}
    for message in messages:
        positions = [
            (match.start(), option)
            for option in options
            if (match := re.search(rf"\b{re.escape(option)}\b", message))
        ]
        if not positions:
            raise BuilderSchemaError(
                f"refusal for source kind {kind!r} names none of its options: "
                f"{message!r}"
            )
        _, option = min(positions)
        found[option] = f"{found[option]} {message}" if option in found else message
    return found


def _loader_option_docs(loader: Any) -> dict[str, str]:
    from radiosim.visualization.config_builder.docs import (
        _numpydoc_fields,  # pyright: ignore[reportPrivateUsage]
    )

    doc = inspect.getdoc(loader) or ""
    return _numpydoc_fields(doc)


# ---------------------------------------------------------------------------
# JSON schema -> form spec
# ---------------------------------------------------------------------------


def _ref_name(ref: str) -> str:
    prefix = "#/$defs/"
    if not ref.startswith(prefix):
        raise BuilderSchemaError(f"unsupported $ref {ref!r}")
    return ref[len(prefix) :]


def _merge_defs(target: dict[str, Any], extra: Mapping[str, Any], where: str) -> None:
    for name, schema in extra.items():
        if name in target and target[name] != schema:
            raise BuilderSchemaError(
                f"{where}: $defs entry {name!r} differs from the config schema's"
            )
        target[name] = schema


def _empty_probe(model: type[BaseModel], schema: Mapping[str, Any]) -> dict[str, Any]:
    """The smallest input that reaches ``model``'s own required-field rules."""
    probe: dict[str, Any] = {}
    for name, prop in schema.get("properties", {}).items():
        if "const" in prop:
            probe[name] = prop["const"]
    return probe


def _refusal_messages(
    model: type[BaseModel], schema: Mapping[str, Any]
) -> tuple[dict[str, str], str]:
    """``field -> custom missing message`` and the model-level refusal, if any,
    of validating an entry that sets nothing but its tags."""
    try:
        _ = model.model_validate(_empty_probe(model, schema))
    except ValidationError as error:
        fields: dict[str, str] = {}
        note = ""
        for detail in error.errors():
            location = detail["loc"]
            message = str(detail["msg"])
            if len(location) == 1 and detail["type"] == "missing":
                if message != _GENERIC_MISSING:
                    fields[str(location[0])] = message
            elif not location and not note:
                note = message.removeprefix("Value error, ")
        return fields, note
    except (TypeError, ValueError) as error:
        return {}, str(error)
    return {}, ""


class _Compiler:
    def __init__(self, defs: Mapping[str, Any]) -> None:
        self.schema_defs = dict(defs)
        self.classes = reachable_models()
        self.out_defs: dict[str, Any] = {}

    # -- definitions -------------------------------------------------------

    def ref(self, name: str) -> dict[str, Any]:
        if name not in self.out_defs:
            if name not in self.schema_defs:
                raise BuilderSchemaError(f"$ref to unknown definition {name!r}")
            self.out_defs[name] = {}  # placeholder against recursion
            schema = self.schema_defs[name]
            if schema.get("type") == "object" and "properties" in schema:
                compiled = self.object_node(schema, cls_name=name, path=name)
            else:
                compiled = self.node(schema, path=name)
                description = schema.get("description")
                if description:
                    compiled["summary"] = str(description)
                    if compiled["w"] == "choice":
                        found = readings(str(description))
                        if found:
                            compiled["readings"] = found
            self.out_defs[name] = compiled
        return {"w": "ref", "ref": name}

    def object_node(
        self,
        schema: Mapping[str, Any],
        *,
        cls_name: str | None,
        path: str,
        field_docs: Mapping[str, str] | None = None,
        refusals: Mapping[str, str] | None = None,
        defaults: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if schema.get("type") != "object" or "properties" not in schema:
            raise BuilderSchemaError(f"{path}: expected an object with properties")
        model = self.classes.get(cls_name) if cls_name else None
        summary = ""
        note = ""
        docs: dict[str, str] = dict(field_docs or {})
        refusal_map: dict[str, str] = dict(refusals or {})
        if model is not None:
            own = class_docs(model)
            summary = own.summary
            docs = {**own.fields, **docs}
            probe_fields, note = _refusal_messages(model, schema)
            refusal_map = {**probe_fields, **refusal_map}
        required = set(schema.get("required", ()))
        props: list[dict[str, Any]] = []
        for name, prop_schema in schema["properties"].items():
            doc = docs.get(name, "")
            entry: dict[str, Any] = {
                "name": name,
                "node": self.node(prop_schema, path=f"{path}.{name}"),
                "required": name in required,
                "title": prop_schema.get("title", name),
                "doc": doc,
            }
            if "default" in prop_schema:
                entry["default"] = prop_schema["default"]
            elif defaults is not None and name in defaults:
                entry["default"] = defaults[name]
            values = self.choice_values(entry["node"])
            found = readings(doc, values) if values else {}
            refusal_text = refusal_map.get(name, "")
            if values and refusal_text:
                for value, line in readings(refusal_text, values).items():
                    _ = found.setdefault(value, line)
            # A sentence that names several readings describes none of them
            # alone; the field's own help already shows it.
            shared = {
                line for line in found.values() if list(found.values()).count(line) > 1
            }
            found = {value: line for value, line in found.items() if line not in shared}
            if found:
                entry["readings"] = found
            if name in refusal_map:
                entry["refusal"] = refusal_map[name]
            props.append(entry)
        node: dict[str, Any] = {"w": "object", "props": props}
        if cls_name:
            node["cls"] = cls_name
        if summary:
            node["summary"] = summary
        if note:
            node["note"] = note
        return node

    def choice_values(self, node: Mapping[str, Any]) -> list[object]:
        """The literal values a field's widget offers (choices and constants
        among its variants), for attaching one line of help to each."""
        kind = node.get("w")
        if kind == "ref":
            target = self.out_defs.get(str(node["ref"]), {})
            return self.choice_values(target) if target.get("w") == "choice" else []
        if kind == "optional":
            return self.choice_values(node["inner"])
        if kind == "choice":
            return list(node["values"])
        if kind == "union" and "discriminator" not in node:
            values: list[object] = []
            for variant in node["variants"]:
                inner = variant["node"]
                if inner.get("w") == "const":
                    values.append(inner["value"])
                else:
                    values.extend(self.choice_values(inner))
            return values
        return []

    # -- nodes -------------------------------------------------------------

    def node(self, schema: Mapping[str, Any], *, path: str) -> dict[str, Any]:
        if "$ref" in schema:
            return self.ref(_ref_name(schema["$ref"]))
        if "discriminator" in schema:
            return self.discriminated(schema, path=path)
        if "oneOf" in schema or "anyOf" in schema:
            return self.union(schema, path=path)
        if "const" in schema:
            return {"w": "const", "value": schema["const"]}
        if "enum" in schema:
            return {"w": "choice", "values": list(schema["enum"])}
        kind = schema.get("type")
        keys = set(schema) - _IGNORED_KEYS
        if not keys:
            return {"w": "raw"}
        if kind == "null":
            return {"w": "null"}
        if kind == "boolean":
            return {"w": "boolean"}
        if kind in ("number", "integer"):
            node: dict[str, Any] = {"w": kind}
            for key, label in _NUMBER_BOUNDS.items():
                if key in schema:
                    node[label] = schema[key]
            unknown = keys - {"type", *_NUMBER_BOUNDS}
            if unknown:
                raise BuilderSchemaError(f"{path}: number keys {sorted(unknown)}")
            return node
        if kind == "string":
            node = {"w": "text"}
            for key in ("minLength", "maxLength", "pattern", "format"):
                if key in schema:
                    node[key] = schema[key]
            unknown = keys - {"type", "minLength", "maxLength", "pattern", "format"}
            if unknown:
                raise BuilderSchemaError(f"{path}: string keys {sorted(unknown)}")
            return node
        if kind == "array":
            return self.array(schema, path=path)
        if kind == "object":
            if "properties" in schema:
                return self.object_node(schema, cls_name=None, path=path)
            value = schema.get("additionalProperties", True)
            if value is True:
                return {"w": "raw"}
            return {"w": "map", "value": self.node(value, path=f"{path}.*")}
        raise BuilderSchemaError(f"{path}: no widget for schema {dict(schema)!r}")

    def array(self, schema: Mapping[str, Any], *, path: str) -> dict[str, Any]:
        bounds = {
            label: schema[key]
            for key, label in (("minItems", "minItems"), ("maxItems", "maxItems"))
            if key in schema
        }
        if "prefixItems" in schema:
            items = [
                self.node(item, path=f"{path}[{index}]")
                for index, item in enumerate(schema["prefixItems"])
            ]
            if schema.get("items") not in (None, False):
                raise BuilderSchemaError(f"{path}: open tuple")
            return {"w": "tuple", "items": items}
        if "items" in schema:
            return {
                "w": "list",
                "item": self.node(schema["items"], path=f"{path}[]"),
                **bounds,
            }
        return {"w": "list", "item": {"w": "raw"}, **bounds}

    def discriminated(self, schema: Mapping[str, Any], *, path: str) -> dict[str, Any]:
        discriminator = schema["discriminator"]
        prop = discriminator["propertyName"]
        variants = [
            {
                "tag": tag,
                "label": tag,
                "node": self.ref(_ref_name(ref)),
            }
            for tag, ref in discriminator["mapping"].items()
        ]
        return {"w": "union", "discriminator": prop, "variants": variants}

    def union(self, schema: Mapping[str, Any], *, path: str) -> dict[str, Any]:
        options = list(schema.get("oneOf", schema.get("anyOf", [])))
        nullable = any(option == {"type": "null"} for option in options)
        concrete = [option for option in options if option != {"type": "null"}]
        if not concrete:
            return {"w": "null"}
        inner_nodes = [
            self.node(option, path=f"{path}|{index}")
            for index, option in enumerate(concrete)
        ]
        if len(inner_nodes) == 1:
            inner = inner_nodes[0]
        else:
            inner = {
                "w": "union",
                "variants": [
                    {"label": self.label(option, node), "node": node}
                    for option, node in zip(concrete, inner_nodes, strict=True)
                ],
            }
        if not nullable:
            return inner
        if "default" in schema and schema["default"] is None:
            return {"w": "optional", "inner": inner}
        variants: list[dict[str, Any]]
        if inner["w"] == "union" and "discriminator" not in inner:
            variants = cast(list[dict[str, Any]], list(inner["variants"]))
        else:
            variants = [{"label": self.label(concrete[0], inner), "node": inner}]
        variants.append({"label": "null", "node": {"w": "null"}})
        return {"w": "union", "variants": variants}

    def label(self, schema: Mapping[str, Any], node: Mapping[str, Any]) -> str:
        if node["w"] == "ref":
            return str(node["ref"])
        if node["w"] == "const":
            return (
                repr(node["value"])
                if not isinstance(node["value"], str)
                else str(node["value"])
            )
        if node["w"] == "list":
            item = node["item"]
            return f"list of {self.label({}, item)}"
        if node["w"] == "tuple":
            return f"{len(node['items'])} values"
        if node["w"] == "union" and "discriminator" in node:
            return str(schema.get("title", "one of several kinds"))
        names = {
            "number": "number",
            "integer": "integer",
            "text": "text",
            "boolean": "true/false",
            "choice": "choice",
            "map": "mapping",
            "object": "block",
            "raw": "any value",
            "union": "one of several",
        }
        return names.get(str(node["w"]), str(node["w"]))

    # -- sky sources -------------------------------------------------------

    def custom_source_variant(self, kind: str, definition: Any) -> dict[str, Any]:
        from radiosim.io.config import CustomRegisteredSourceConfig
        from radiosim.io.model_base import number_strict_adapter

        base_name = CustomRegisteredSourceConfig.__name__
        _ = self.ref(base_name)
        base = copy.deepcopy(self.out_defs[base_name])
        options = list(dict.fromkeys(definition.config_fields.values()))
        source_to_loader = {
            source: loader for loader, source in definition.config_fields.items()
        }
        try:
            hints = typing.get_type_hints(definition.loader)
        except (NameError, TypeError):
            hints = {}
        signature = inspect.signature(definition.loader)
        loader_docs = _loader_option_docs(definition.loader)
        option_props: dict[str, Any] = {}
        defaults: dict[str, Any] = {}
        docs: dict[str, str] = {}
        for option in options:
            loader_name = source_to_loader[option]
            parameter = signature.parameters.get(loader_name)
            annotation = hints.get(
                loader_name,
                parameter.annotation
                if parameter is not None
                else inspect.Parameter.empty,
            )
            if isinstance(annotation, str):
                annotation = _evaluate_annotation(definition.loader, annotation)
            option_schema: dict[str, Any] = {}
            if annotation not in (inspect.Parameter.empty, Any) and not isinstance(
                annotation, str
            ):
                try:
                    option_schema = number_strict_adapter(annotation).json_schema()
                except Exception:  # an annotation with no JSON schema: raw value
                    option_schema = {}
            extra_defs = option_schema.pop("$defs", {})
            _merge_defs(self.schema_defs, extra_defs, f"options of {kind}")
            if (
                parameter is not None
                and parameter.default is None
                and "anyOf" in option_schema
            ):
                # The adapter's schema has no default; the loader's own None
                # makes the option an absent-or-set field.
                option_schema["default"] = None
            option_props[option] = option_schema
            if (
                parameter is not None
                and parameter.default is not inspect.Parameter.empty
                and _json_scalar(parameter.default)
            ):
                defaults[option] = parameter.default
            docs[option] = loader_docs.get(loader_name, "")
        refusals = _option_refusals(kind, options)
        options_node = self.object_node(
            {
                "type": "object",
                "properties": option_props,
                "required": sorted(refusals),
            },
            cls_name=None,
            path=f"sources[{kind}].options",
            field_docs=docs,
            refusals=refusals,
            defaults=defaults,
        )
        options_node["owner"] = OPTIONS_OWNER_PREFIX + kind
        loader_summary = (inspect.getdoc(definition.loader) or "").split("\n\n")[0]
        if loader_summary:
            options_node["summary"] = loader_summary
        for prop in base["props"]:
            if prop["name"] == "kind":
                prop["node"] = {"w": "const", "value": kind}
                prop["required"] = True
            elif prop["name"] == "options":
                prop["node"] = options_node
                prop["required"] = bool(refusals)
        base["cls"] = base_name
        base["variant_of"] = definition.name
        return base

    def sources_node(self, union_schema: Mapping[str, Any]) -> dict[str, Any]:
        builtin = self.discriminated(union_schema, path="sky_model.sources[]")
        variants = list(builtin["variants"])
        for kind, definition in _custom_source_kinds().items():
            label = kind if kind == definition.name else f"{kind} ({definition.name})"
            variants.append(
                {
                    "tag": kind,
                    "label": label,
                    "node": self.custom_source_variant(kind, definition),
                }
            )
        return {"w": "union", "discriminator": "kind", "variants": variants}


def _evaluate_annotation(loader: Any, annotation: str) -> Any:
    """One parameter's string annotation, evaluated in the loader's module.

    ``typing.get_type_hints`` gives up on a whole loader when any one of its
    annotations names a type its module imports only for type checking; the
    option annotations themselves are plain (``int | None``), so each is
    evaluated alone.  An annotation that still cannot be evaluated stays a
    string and the option is offered as a free YAML value.
    """
    namespace = dict(getattr(inspect.unwrap(loader), "__globals__", {}))
    try:
        return eval(annotation, namespace)  # noqa: S307 - project source annotations
    except Exception:  # an annotation naming a type-checking-only import
        return annotation


def _json_scalar(value: object) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _yaml_rules() -> dict[str, Any]:
    """The resolver table of RadioSim's YAML loader, in a form JavaScript reads.

    ``yaml_implicit_resolvers`` maps a first character (``None`` for any) to
    ``(tag, regexp)`` pairs tried in order.  The patterns are written in
    Python's verbose mode; JavaScript has none, so whitespace is removed (none
    of them escapes a space).
    """
    from radiosim.io.yaml_loader import RadioSimYamlLoader

    table: dict[str, list[list[str]]] = {}
    for first, resolvers in RadioSimYamlLoader.yaml_implicit_resolvers.items():
        rows: list[list[str]] = []
        for tag, regexp in resolvers:
            if regexp is None:
                continue
            pattern = regexp.pattern
            if regexp.flags & re.X:
                if "\\ " in pattern:
                    raise BuilderSchemaError(f"resolver {tag} escapes a space")
                pattern = re.sub(r"\s+", "", pattern)
            rows.append([tag.rsplit(":", 1)[-1], pattern])
        table["" if first is None else first] = rows
    return {"resolvers": table}


def _combined_schema() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from radiosim.io.config import (
        _SKY_SOURCE_CONFIG_UNION,  # pyright: ignore[reportPrivateUsage]
        CustomRegisteredSourceConfig,
        RadioSimConfig,
    )

    root = RadioSimConfig.model_json_schema()
    defs: dict[str, Any] = dict(root.pop("$defs", {}))
    union = TypeAdapter(_SKY_SOURCE_CONFIG_UNION).json_schema()
    _merge_defs(defs, union.pop("$defs", {}), "sky source union")
    custom = CustomRegisteredSourceConfig.model_json_schema()
    _merge_defs(defs, custom.pop("$defs", {}), "custom sky source")
    defs[CustomRegisteredSourceConfig.__name__] = custom
    defs[RadioSimConfig.__name__] = root
    return root, defs, union


@cache
def _build_spec_cached() -> dict[str, Any]:
    from radiosim.__about__ import __version__

    _root, defs, union = _combined_schema()
    compiler = _Compiler(defs)
    root_ref = compiler.ref("RadioSimConfig")
    sources = compiler.sources_node(union)
    sky = compiler.out_defs["SkyModelConfig"]
    for prop in sky["props"]:
        if prop["name"] == "sources":
            if prop["node"].get("w") != "list":
                raise BuilderSchemaError("sky_model.sources is no longer a list")
            prop["node"]["item"] = sources
    # Compile every reachable model, so a model only the Python walk reaches
    # is still compiled (and reported as uncovered if its schema hides it).
    for name in reachable_models():
        if name in compiler.schema_defs:
            _ = compiler.ref(name)
    return {
        "format": SPEC_FORMAT,
        "radiosim_version": __version__,
        "root": root_ref,
        "defs": compiler.out_defs,
        "yaml": _yaml_rules(),
    }


def build_spec() -> dict[str, Any]:
    """Return a fresh copy of the form spec compiled from the config models."""
    return copy.deepcopy(_build_spec_cached())


def _walk_nodes(node: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        mapping = cast(Mapping[str, Any], node)
        if "w" in mapping:
            yield mapping
        for value in mapping.values():
            yield from _walk_nodes(value)
    elif isinstance(node, list):
        for item in cast(list[Any], node):
            yield from _walk_nodes(item)


def spec_field_inventory(spec: Mapping[str, Any]) -> set[tuple[str, str]]:
    """``(owner, field)`` for every field the spec renders."""
    found: set[tuple[str, str]] = set()
    for node in _walk_nodes(spec["defs"]):
        if node.get("w") != "object":
            continue
        owner = node.get("owner") or node.get("cls")
        if not owner:
            continue
        for prop in node["props"]:
            found.add((str(owner), str(prop["name"])))
    return found


def widget_kinds(spec: Mapping[str, Any]) -> set[str]:
    """Every widget kind the spec uses (the page's JavaScript renders each)."""
    return {str(node["w"]) for node in _walk_nodes(spec)}


def uncovered_fields(
    spec: Mapping[str, Any] | None = None,
    *,
    models: Mapping[str, type[BaseModel]] | None = None,
) -> list[tuple[str, str]]:
    """Model fields (from the Python classes) that the spec does not render.

    ``models`` replaces the table of model classes walked from the config
    root; the tests use it to add a field the spec was not built with.
    """
    rendered = spec_field_inventory(build_spec() if spec is None else spec)
    return sorted(model_field_inventory(models) - rendered)


__all__ = [
    "OPTIONS_OWNER_PREFIX",
    "SPEC_FORMAT",
    "BuilderSchemaError",
    "build_spec",
    "model_field_inventory",
    "reachable_models",
    "spec_field_inventory",
    "uncovered_fields",
    "widget_kinds",
]
