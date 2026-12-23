"""Field help taken from the config models' own source text.

The JSON schema of :class:`radiosim.io.config.RadioSimConfig` carries no
field descriptions: the models document their fields in class docstrings
(numpydoc ``Parameters`` / ``Attributes`` sections), in ``#:`` comments above
a field, or in a string literal right after it.  This module reads those three
places, so the builder page shows the project's own words and never a copy
kept by hand.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import textwrap
from dataclasses import dataclass, field
from typing import cast

_SECTION_NAMES = frozenset({"parameters", "attributes", "fields", "other parameters"})
_ANY_SECTION = re.compile(r"^([A-Z][A-Za-z ]+)\n-{3,}\s*$", re.M)
#: ``name`` or ``name : type`` at the left margin of a numpydoc section.
_ENTRY_HEAD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*.*)?$")
#: A bullet that names one reading: ``* ``value`` -- text`` (also ``-`` bullets
#: and ``:`` or an em dash as the separator).
_READING = re.compile(r"^\s*[*-]\s+``([^`]+)``\s*(?:--|:|\u2014|\u2013)\s*(.+)$")


@dataclass(frozen=True)
class ClassDocs:
    """The help text one model class gives for itself and its fields."""

    summary: str = ""
    fields: dict[str, str] = field(default_factory=dict[str, str])


def _clean(text: str) -> str:
    return textwrap.dedent(text).strip()


def _summary(doc: str) -> str:
    match = _ANY_SECTION.search(doc)
    head = doc[: match.start()] if match else doc
    return head.strip()


def _numpydoc_fields(doc: str) -> dict[str, str]:
    """``name -> text`` from every Parameters-like section of ``doc``."""
    found: dict[str, str] = {}
    headers = list(_ANY_SECTION.finditer(doc))
    for index, header in enumerate(headers):
        if header.group(1).strip().lower() not in _SECTION_NAMES:
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(doc)
        body = doc[header.end() : end].strip("\n")
        current: str | None = None
        lines: list[str] = []
        for line in body.splitlines():
            head = _ENTRY_HEAD.match(line) if line and not line[0].isspace() else None
            if head:
                if current is not None:
                    found[current] = _clean("\n".join(lines))
                current, lines = head.group(1), []
            elif current is not None:
                lines.append(line)
        if current is not None:
            found[current] = _clean("\n".join(lines))
    return {name: text for name, text in found.items() if text}


def _source_fields(cls: type) -> dict[str, str]:
    """``#:`` comments and attribute docstrings of the fields ``cls`` declares."""
    try:
        source = textwrap.dedent(inspect.getsource(cls))
    except (OSError, TypeError):
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    if not tree.body or not isinstance(tree.body[0], ast.ClassDef):
        return {}
    lines = source.splitlines()
    body = tree.body[0].body
    found: dict[str, str] = {}
    for index, node in enumerate(body):
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        name = node.target.id
        comment: list[str] = []
        row = node.lineno - 2
        while row >= 0 and lines[row].strip().startswith("#:"):
            comment.insert(0, lines[row].strip()[2:].strip())
            row -= 1
        text = " ".join(comment).strip()
        following = body[index + 1] if index + 1 < len(body) else None
        if (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            literal = _clean(following.value.value)
            text = f"{text}\n\n{literal}".strip() if text else literal
        if text:
            found[name] = text
    return found


#: A bullet or paragraph of a module docstring that opens with a field name.
_MODULE_ENTRY = re.compile(r"^(\s*)(?:[*-]\s+)?``([A-Za-z_][A-Za-z0-9_]*)``\s+(.+)$")


def _module_fields(module_name: str) -> dict[str, str]:
    """``name -> text`` from the bullets and paragraphs of a module docstring
    that open with the field's name (``* ``seed`` keys the generator.``)."""
    module = sys.modules.get(module_name)
    doc = inspect.getdoc(module) if module is not None else None
    if not doc:
        return {}
    found: dict[str, str] = {}
    lines = doc.splitlines()
    index = 0
    while index < len(lines):
        match = _MODULE_ENTRY.match(lines[index])
        if not match:
            index += 1
            continue
        indent = len(match.group(1))
        bullet = lines[index].lstrip().startswith(("*", "-"))
        parts = [f"``{match.group(2)}`` {match.group(3).strip()}"]
        index += 1
        while index < len(lines):
            line = lines[index]
            if not line.strip() or (bullet and _MODULE_ENTRY.match(line)):
                break
            if bullet and len(line) - len(line.lstrip()) <= indent:
                break
            parts.append(line.strip())
            index += 1
        _ = found.setdefault(match.group(2), " ".join(parts))
    return found


def class_docs(cls: type) -> ClassDocs:
    """Help text for ``cls`` and every field it or a base class documents.

    A class's own text wins over a base class's for the same field, and the
    numpydoc entry wins over a comment of the same class.  A field the classes
    leave undocumented takes the entry of its module's docstring that opens
    with the field's name, if there is one.
    """
    fields: dict[str, str] = {}
    model_fields = cast(dict[str, object], getattr(cls, "model_fields", {}))
    for klass in cls.__mro__:
        if klass is object or klass.__module__.startswith("pydantic"):
            continue
        for name, text in _module_fields(klass.__module__).items():
            if name in model_fields:
                _ = fields.setdefault(name, text)
    for klass in reversed(cls.__mro__):
        if klass is object or klass.__module__.startswith("pydantic"):
            continue
        own_doc = klass.__dict__.get("__doc__")
        doc = inspect.cleandoc(own_doc) if isinstance(own_doc, str) else ""
        fields.update(_source_fields(klass))
        fields.update(_numpydoc_fields(doc))
    own = cls.__dict__.get("__doc__")
    summary = _summary(inspect.cleandoc(own)) if isinstance(own, str) else ""
    return ClassDocs(summary=summary, fields=fields)


def readings(text: str, values: list[object] | None = None) -> dict[str, str]:
    """``value -> one line`` from the bullets of ``text`` that name a reading.

    A bullet's continuation lines are joined to it; the first sentence is
    kept, so each reading gets one line.
    """
    found: dict[str, str] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = _READING.match(lines[index])
        if not match:
            index += 1
            continue
        value, first = match.group(1), match.group(2).strip()
        indent = len(lines[index]) - len(lines[index].lstrip())
        parts = [first]
        index += 1
        while index < len(lines):
            line = lines[index]
            stripped = line.strip()
            if not stripped or _READING.match(line):
                break
            if len(line) - len(line.lstrip()) <= indent:
                break
            parts.append(stripped)
            index += 1
        _ = found.setdefault(value, _first_sentence(" ".join(parts)))
    for value in values or ():
        key = str(value)
        if key not in found:
            sentence = _sentence_naming(text, key)
            if sentence:
                found[key] = sentence
    return found


def _sentence_naming(text: str, value: str) -> str:
    """The first sentence of ``text`` that names ````value````."""
    flat = " ".join(text.split())
    for sentence in re.split(r"(?<=[.;:])\s+(?=[A-Z(`*'])", flat):
        if f"``{value}``" in sentence or f"'{value}'" in sentence:
            return sentence.strip().lstrip("* ").strip()
    return ""


def _first_sentence(text: str) -> str:
    match = re.search(r"(?<=[.;])\s+(?=[A-Z(`])", text)
    return text[: match.start()].strip() if match else text.strip()


__all__ = ["ClassDocs", "class_docs", "readings"]
