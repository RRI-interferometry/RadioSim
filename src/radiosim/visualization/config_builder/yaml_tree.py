"""A YAML document as the tagged tree the builder page reads.

``radiosim config-builder --load FILE`` parses the document with RadioSim's
own loader (:class:`radiosim.io.yaml_loader.RadioSimYamlLoader`) and embeds it
in the page in this form, so any YAML that ``load_config`` reads can be opened
in the builder, including the anchors, tags and block scalars the page's own
reader refuses.  The tests use the same function to check that the page's
reader gives the same tree as the loader.

The tree keeps each scalar's resolved tag and its text as written (after
unquoting), never a converted value, so an integer such as a 64-bit seed or a
float such as ``1.0e+8`` is written back exactly.
"""

from __future__ import annotations

from typing import Any, cast

import yaml

from radiosim.io.yaml_loader import RadioSimYamlLoader

_CORE_PREFIX = "tag:yaml.org,2002:"
_SCALAR_TAGS = frozenset({"str", "int", "float", "bool", "null", "timestamp"})


class YamlTreeError(ValueError):
    """A YAML document the builder cannot represent."""


def _scalar_tag(node: yaml.ScalarNode) -> str:
    if not node.tag.startswith(_CORE_PREFIX):
        raise YamlTreeError(
            f"line {node.start_mark.line + 1}: the tag {node.tag!r} is not a YAML "
            "core tag; RadioSim's loader does not construct it either"
        )
    tag = node.tag[len(_CORE_PREFIX) :]
    if tag not in _SCALAR_TAGS:
        raise YamlTreeError(
            f"line {node.start_mark.line + 1}: a scalar tagged {tag!r} is not a "
            "configuration value"
        )
    return tag


def _tree(node: yaml.Node) -> dict[str, Any]:
    if isinstance(node, yaml.ScalarNode):
        return {"t": "scalar", "tag": _scalar_tag(node), "text": str(node.value)}
    if isinstance(node, yaml.SequenceNode):
        return {"t": "seq", "items": [_tree(item) for item in node.value]}
    if isinstance(node, yaml.MappingNode):
        pairs: list[list[dict[str, Any]]] = []
        for key, value in node.value:
            if key.tag == _CORE_PREFIX + "merge":
                raise YamlTreeError(
                    f"line {key.start_mark.line + 1}: merge keys (<<) are not "
                    "kept by the builder; write the merged keys out"
                )
            key_tree = _tree(key)
            if key_tree["t"] != "scalar":
                raise YamlTreeError(
                    f"line {key.start_mark.line + 1}: a mapping key must be a scalar"
                )
            value_tree = _tree(value)
            for pair in pairs:
                # The loader keeps the last value of a repeated key, in the
                # place of the first.
                if pair[0] == key_tree:
                    pair[1] = value_tree
                    break
            else:
                pairs.append([key_tree, value_tree])
        return {"t": "map", "pairs": pairs}
    raise YamlTreeError(f"unsupported YAML node {type(node).__name__}")


def document_tree(text: str) -> dict[str, Any]:
    """The tagged tree of one YAML document, read by RadioSim's loader.

    An empty document is a null scalar, as the loader reads it.
    """
    node = cast(
        "yaml.Node | None",
        yaml.compose(text, Loader=RadioSimYamlLoader),  # pyright: ignore[reportUnknownMemberType]
    )
    if node is None:
        return {"t": "scalar", "tag": "null", "text": ""}
    return _tree(node)


def tree_json(tree: dict[str, Any]) -> Any:
    """The tree in the compact form the page's ``treeJson`` returns."""
    if tree["t"] == "map":
        return {"map": [[tree_json(k), tree_json(v)] for k, v in tree["pairs"]]}
    if tree["t"] == "seq":
        return {"seq": [tree_json(item) for item in tree["items"]]}
    return {"tag": tree["tag"], "text": tree["text"]}


__all__ = ["YamlTreeError", "document_tree", "tree_json"]
