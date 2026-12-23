/*
 * RadioSim config builder: document model, YAML reading and writing, and the
 * structure check.  No DOM here: the page's ui.js renders on top of it, and
 * the Python tests run this file under node to check the round trip.
 *
 * The form spec it reads is compiled from the config models by
 * radiosim.visualization.config_builder.spec; scalars resolve through the
 * resolver table of radiosim.io.yaml_loader that the spec carries.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------
  // Scalars
  // ------------------------------------------------------------------

  function makeResolver(rules) {
    const table = {};
    for (const [first, rows] of Object.entries(rules.resolvers)) {
      table[first] = rows.map(([tag, pattern]) => [tag, new RegExp(pattern)]);
    }
    return function resolve(text) {
      // PyYAML: the empty string looks up resolvers under '', any other text
      // under its first character; resolvers stored under None ('' here
      // after the spec's conversion) are not consulted for a non-empty text
      // by RadioSim's table, which has none.
      const rows = text === "" ? table[""] || [] : table[text[0]] || [];
      for (const [tag, regexp] of rows) {
        if (regexp.test(text)) return tag;
      }
      return "str";
    };
  }

  function scalar(tag, text, quoted) {
    return { t: "scalar", tag: tag, text: text, quoted: !!quoted };
  }

  /** The JSON value of a tagged scalar, or undefined for a timestamp. */
  function scalarValue(node) {
    const text = node.text;
    switch (node.tag) {
      case "str":
        return text;
      case "null":
        return null;
      case "bool":
        return /^(yes|true|on)$/i.test(text);
      case "int":
        return Number(intText(text));
      case "float":
        return floatValue(text);
      default:
        return undefined;
    }
  }

  /** Decimal text of a YAML int (sign, 0b, 0x and underscores handled). */
  function intText(text) {
    let body = text.replace(/_/g, "");
    let sign = "";
    if (body[0] === "-" || body[0] === "+") {
      sign = body[0] === "-" ? "-" : "";
      body = body.slice(1);
    }
    let value;
    if (body.startsWith("0b")) value = BigInt("0b" + body.slice(2));
    else if (body.startsWith("0x")) value = BigInt("0x" + body.slice(2));
    else value = BigInt(body);
    if (value === 0n) return "0";
    return sign + value.toString();
  }

  function floatValue(text) {
    const body = text.replace(/_/g, "").toLowerCase();
    if (body.endsWith(".inf")) return body[0] === "-" ? -Infinity : Infinity;
    if (body === ".nan") return NaN;
    return Number(body);
  }

  // What Pydantic's lax mode turns into a number when a YAML value is text
  // (measured against number_strict_adapter(float) and (int)): surrounding
  // spaces, underscores between digits, inf/infinity/nan for floats.
  const FLOAT_TEXT = /^[-+]?(?:(?:\d(?:_?\d)*)(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)(?:[eE][-+]?\d+)?$|^[-+]?(?:inf|infinity|nan)$/i;
  const INT_TEXT = /^[-+]?\d(?:_?\d)*$/;

  function numericText(text, integer) {
    const body = text.trim();
    return integer ? INT_TEXT.test(body) : FLOAT_TEXT.test(body);
  }

  function textNumber(text) {
    const body = text.trim().replace(/_/g, "").toLowerCase();
    if (/inf/.test(body)) return body[0] === "-" ? -Infinity : Infinity;
    if (/nan/.test(body)) return NaN;
    return Number(body);
  }

  function numericValue(node) {
    if (node.tag === "int") return Number(intText(node.text));
    if (node.tag === "float") return floatValue(node.text);
    return undefined;
  }

  // ------------------------------------------------------------------
  // YAML subset reader
  // ------------------------------------------------------------------

  class YamlSubsetError extends Error {
    constructor(message, line) {
      super(line ? `line ${line}: ${message}` : message);
      this.line = line;
    }
  }

  const UNSUPPORTED_HINT =
    " The page reads plain YAML only; run `radiosim config-builder --load FILE` " +
    "to load this document through RadioSim's own YAML loader.";

  function stripComment(line) {
    let quote = null;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (quote) {
        if (quote === "'" && c === "'" && line[i + 1] === "'") {
          i++;
        } else if (quote === '"' && c === "\\") {
          i++;
        } else if (c === quote) {
          quote = null;
        }
      } else if (c === "#" && (i === 0 || /\s/.test(line[i - 1]))) {
        return line.slice(0, i);
      } else if ((c === "'" || c === '"') && (i === 0 || /[\s\[{,:-]/.test(line[i - 1]))) {
        quote = c;
      }
    }
    return line;
  }

  function parseYaml(text, rules) {
    const resolve = makeResolver(rules);
    const raw = text.replace(/\r\n?/g, "\n").split("\n");
    const lines = [];
    let started = false;
    for (let i = 0; i < raw.length; i++) {
      const original = raw[i];
      const body = stripComment(original).replace(/\s+$/, "");
      if (!body.trim()) continue;
      if (/^\t/.test(body) || /^ *\t/.test(body)) {
        throw new YamlSubsetError("tab in indentation", i + 1);
      }
      if (body === "---") {
        if (started || lines.length) {
          throw new YamlSubsetError("more than one YAML document." + UNSUPPORTED_HINT, i + 1);
        }
        started = true;
        continue;
      }
      if (body === "...") break;
      if (/^%/.test(body)) {
        throw new YamlSubsetError("YAML directives are not read." + UNSUPPORTED_HINT, i + 1);
      }
      const indent = body.length - body.trimStart().length;
      lines.push({ indent: indent, text: body.trimStart(), line: i + 1 });
    }
    const state = { lines: lines, pos: 0, resolve: resolve };
    if (!lines.length) return scalar("null", "", false);
    const value = parseBlock(state, lines[0].indent);
    if (state.pos < lines.length) {
      const extra = lines[state.pos];
      throw new YamlSubsetError("unexpected indentation or content", extra.line);
    }
    return value;
  }

  function isSeqLine(text) {
    return text === "-" || text.startsWith("- ");
  }

  /** Index of the ': ' (or final ':') that ends a mapping key, or -1. */
  function keyEnd(text) {
    let i = 0;
    if (text[0] === '"' || text[0] === "'") {
      const end = quotedEnd(text, 0);
      if (end < 0) return -1;
      i = end + 1;
      while (text[i] === " ") i++;
      return text[i] === ":" && (i + 1 === text.length || text[i + 1] === " ") ? i : -1;
    }
    if (/^[\[{]/.test(text)) return -1;
    for (; i < text.length; i++) {
      if (text[i] === ":" && (i + 1 === text.length || text[i + 1] === " ")) return i;
    }
    return -1;
  }

  function quotedEnd(text, start) {
    const q = text[start];
    for (let i = start + 1; i < text.length; i++) {
      if (q === "'" && text[i] === "'") {
        if (text[i + 1] === "'") {
          i++;
          continue;
        }
        return i;
      }
      if (q === '"') {
        if (text[i] === "\\") {
          i++;
          continue;
        }
        if (text[i] === '"') return i;
      }
    }
    return -1;
  }

  function parseBlock(state, indent) {
    const first = state.lines[state.pos];
    if (isSeqLine(first.text)) return parseSeq(state, first.indent);
    if (keyEnd(first.text) >= 0) return parseMap(state, first.indent);
    state.pos++;
    return parseInline(state, first.text, first);
  }

  function parseSeq(state, indent) {
    const items = [];
    while (state.pos < state.lines.length) {
      const line = state.lines[state.pos];
      if (line.indent < indent) break;
      if (line.indent > indent) throw new YamlSubsetError("unexpected indentation", line.line);
      if (!isSeqLine(line.text)) break;
      const rest = line.text === "-" ? "" : line.text.slice(2).replace(/^ +/, "");
      const restColumn = line.indent + (line.text.length - rest.length);
      if (!rest) {
        state.pos++;
        const next = state.lines[state.pos];
        if (next && next.indent > indent) items.push(parseBlock(state, next.indent));
        else items.push(scalar("null", "", false));
        continue;
      }
      if (isSeqLine(rest) || keyEnd(rest) >= 0) {
        // Compact nested node: re-read this line from the column of `rest`.
        state.lines[state.pos] = { indent: restColumn, text: rest, line: line.line };
        items.push(parseBlock(state, restColumn));
        continue;
      }
      state.pos++;
      items.push(parseInline(state, rest, line));
    }
    return { t: "seq", items: items };
  }

  function parseMap(state, indent) {
    const pairs = [];
    while (state.pos < state.lines.length) {
      const line = state.lines[state.pos];
      if (line.indent < indent) break;
      if (line.indent > indent) throw new YamlSubsetError("unexpected indentation", line.line);
      const end = keyEnd(line.text);
      if (end < 0) {
        if (isSeqLine(line.text)) break;
        throw new YamlSubsetError("expected 'key: value'", line.line);
      }
      const keyText = line.text.slice(0, end).replace(/\s+$/, "");
      const key = parseFlowScalarWhole(state, keyText, line);
      if (key.tag === "merge") {
        throw new YamlSubsetError("merge keys (<<) are not read." + UNSUPPORTED_HINT, line.line);
      }
      const rest = line.text.slice(end + 1).replace(/^ +/, "");
      state.pos++;
      let value;
      if (!rest) {
        const next = state.lines[state.pos];
        if (next && (next.indent > indent || (next.indent === indent && isSeqLine(next.text)))) {
          value = parseBlock(state, next.indent);
        } else {
          value = scalar("null", "", false);
        }
      } else {
        value = parseInline(state, rest, line);
      }
      const existing = pairs.findIndex(
        ([k]) => k.tag === key.tag && k.text === key.text
      );
      if (existing >= 0) pairs[existing][1] = value;
      else pairs.push([key, value]);
    }
    return { t: "map", pairs: pairs };
  }

  /** A value written on the rest of a line: flow collection or scalar. */
  function parseInline(state, text, line) {
    const c = text[0];
    if (c === "|" || c === ">") {
      throw new YamlSubsetError("block scalars (| and >) are not read." + UNSUPPORTED_HINT, line.line);
    }
    if (c === "&" || c === "*" || c === "!") {
      throw new YamlSubsetError("anchors, aliases and tags are not read." + UNSUPPORTED_HINT, line.line);
    }
    if (c === "[" || c === "{") {
      let source = text;
      // A flow collection may continue on the following lines.
      while (!flowBalanced(source)) {
        const next = state.lines[state.pos];
        if (!next) throw new YamlSubsetError("unclosed flow collection", line.line);
        source += " " + next.text;
        state.pos++;
      }
      const reader = { s: source, i: 0, line: line.line, resolve: state.resolve };
      const value = readFlow(reader);
      skipSpaces(reader);
      if (reader.i !== source.length) {
        throw new YamlSubsetError("unexpected text after a flow collection", line.line);
      }
      return value;
    }
    const next = state.lines[state.pos];
    if (next && next.indent > line.indent && !(c === '"' || c === "'")) {
      throw new YamlSubsetError(
        "a plain value continued on the next line is not read; write it on one line or quote it." +
          UNSUPPORTED_HINT,
        next.line
      );
    }
    return parseFlowScalarWhole(state, text, line);
  }

  function flowBalanced(text) {
    let depth = 0;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === '"' || c === "'") {
        const end = quotedEnd(text, i);
        if (end < 0) return false;
        i = end;
      } else if (c === "[" || c === "{") depth++;
      else if (c === "]" || c === "}") depth--;
    }
    return depth <= 0;
  }

  function parseFlowScalarWhole(state, text, line) {
    const reader = { s: text, i: 0, line: line.line, resolve: state.resolve, block: true };
    const value = readScalar(reader);
    skipSpaces(reader);
    if (reader.i !== text.length) {
      throw new YamlSubsetError(`could not read value ${JSON.stringify(text)}`, line.line);
    }
    return value;
  }

  function skipSpaces(r) {
    while (r.i < r.s.length && r.s[r.i] === " ") r.i++;
  }

  function readFlow(r) {
    skipSpaces(r);
    const c = r.s[r.i];
    if (c === "[") {
      r.i++;
      const items = [];
      skipSpaces(r);
      if (r.s[r.i] === "]") {
        r.i++;
        return { t: "seq", items: items };
      }
      for (;;) {
        items.push(readFlow(r));
        skipSpaces(r);
        if (r.s[r.i] === ",") {
          r.i++;
          skipSpaces(r);
          if (r.s[r.i] === "]") {
            r.i++;
            return { t: "seq", items: items };
          }
          continue;
        }
        if (r.s[r.i] === "]") {
          r.i++;
          return { t: "seq", items: items };
        }
        throw new YamlSubsetError("expected ',' or ']' in a flow sequence", r.line);
      }
    }
    if (c === "{") {
      r.i++;
      const pairs = [];
      skipSpaces(r);
      if (r.s[r.i] === "}") {
        r.i++;
        return { t: "map", pairs: pairs };
      }
      for (;;) {
        const key = readScalar(r, true);
        skipSpaces(r);
        let value = scalar("null", "", false);
        if (r.s[r.i] === ":") {
          r.i++;
          skipSpaces(r);
          if (r.s[r.i] !== "," && r.s[r.i] !== "}") value = readFlow(r);
        }
        pairs.push([key, value]);
        skipSpaces(r);
        if (r.s[r.i] === ",") {
          r.i++;
          skipSpaces(r);
          if (r.s[r.i] === "}") {
            r.i++;
            return { t: "map", pairs: pairs };
          }
          continue;
        }
        if (r.s[r.i] === "}") {
          r.i++;
          return { t: "map", pairs: pairs };
        }
        throw new YamlSubsetError("expected ',' or '}' in a flow mapping", r.line);
      }
    }
    return readScalar(r);
  }

  const DOUBLE_ESCAPES = {
    "0": "\0", a: "\x07", b: "\b", t: "\t", "\t": "\t", n: "\n", v: "\x0b",
    f: "\f", r: "\r", e: "\x1b", " ": " ", '"': '"', "/": "/", "\\": "\\",
    N: "\x85", _: "\xa0", L: "\u2028", P: "\u2029",
  };

  function readScalar(r, isKey) {
    skipSpaces(r);
    const c = r.s[r.i];
    if (c === "'" || c === '"') {
      const end = quotedEnd(r.s, r.i);
      if (end < 0) throw new YamlSubsetError("unclosed quoted value", r.line);
      const body = r.s.slice(r.i + 1, end);
      r.i = end + 1;
      if (c === "'") return scalar("str", body.replace(/''/g, "'"), true);
      let out = "";
      for (let i = 0; i < body.length; i++) {
        const ch = body[i];
        if (ch !== "\\") {
          out += ch;
          continue;
        }
        const e = body[++i];
        if (e in DOUBLE_ESCAPES) out += DOUBLE_ESCAPES[e];
        else if (e === "x" || e === "u" || e === "U") {
          const width = { x: 2, u: 4, U: 8 }[e];
          const hex = body.slice(i + 1, i + 1 + width);
          if (!/^[0-9a-fA-F]+$/.test(hex) || hex.length !== width) {
            throw new YamlSubsetError("bad escape in a quoted value", r.line);
          }
          out += String.fromCodePoint(parseInt(hex, 16));
          i += width;
        } else throw new YamlSubsetError("bad escape in a quoted value", r.line);
      }
      return scalar("str", out, true);
    }
    if (c === "&" || c === "*" || c === "!") {
      throw new YamlSubsetError("anchors, aliases and tags are not read." + UNSUPPORTED_HINT, r.line);
    }
    const start = r.i;
    while (r.i < r.s.length) {
      const ch = r.s[r.i];
      if (!r.block && (ch === "," || ch === "]" || ch === "}")) break;
      if (ch === ":" && (r.i + 1 === r.s.length || r.s[r.i + 1] === " " ||
          (!r.block && /[,\]}]/.test(r.s[r.i + 1])))) {
        if (isKey || !r.block) break;
      }
      r.i++;
    }
    const text = r.s.slice(start, r.i).replace(/\s+$/, "");
    if (!r.block && text === "" && !isKey) return scalar("null", "", false);
    return scalar(r.resolve(text), text, false);
  }

  /** The tree as plain tagged JSON, the form the Python tests compare. */
  function treeJson(node) {
    if (node.t === "map") return { map: node.pairs.map(([k, v]) => [treeJson(k), treeJson(v)]) };
    if (node.t === "seq") return { seq: node.items.map(treeJson) };
    return { tag: node.tag, text: node.text };
  }

  // ------------------------------------------------------------------
  // Spec helpers
  // ------------------------------------------------------------------

  function deref(spec, node) {
    while (node && node.w === "ref") node = spec.defs[node.ref];
    return node;
  }

  function mapGet(value, name) {
    if (!value || value.t !== "map") return undefined;
    for (const [k, v] of value.pairs) {
      if (k.tag === "str" && k.text === name) return v;
    }
    return undefined;
  }

  function sameLiteral(literal, node) {
    if (!node || node.t !== "scalar") return false;
    const value = scalarValue(node);
    if (value === undefined) return false;
    if (typeof literal === "number" || typeof value === "number") {
      return typeof literal === "number" && typeof value === "number" &&
        literal === value && (typeof literal !== "boolean");
    }
    return literal === value;
  }

  function literalScalar(value) {
    if (value === null) return scalar("null", "null", false);
    if (typeof value === "boolean") return scalar("bool", value ? "true" : "false", false);
    if (typeof value === "number") {
      if (Number.isInteger(value) && !Object.is(value, -0)) return scalar("int", String(value), false);
      let text = String(value);
      if (!/[.]/.test(text)) text = text.includes("e") ? text.replace("e", ".0e") : text + ".0";
      return scalar("float", text, false);
    }
    return scalar("str", String(value), false);
  }

  // ------------------------------------------------------------------
  // Binding a YAML tree into the builder's state
  // ------------------------------------------------------------------
  //
  // State kinds:
  //   {k:"object", props:{name: state}, extra:[[keyTree, valueTree]]}
  //   {k:"scalar", node: scalarTree}           text, number, integer, boolean,
  //                                            choice and const leaves
  //   {k:"list", items:[state]}, {k:"tuple", items:[state|null]}
  //   {k:"map", entries:[{key: scalarTree, value: state}]}
  //   {k:"union", variant: index|null, inner: state|null}
  //   {k:"null"}
  //   {k:"raw", tree: yamlTree|null, text: string, unbound: bool, error: string}
  // An optional node's state is null when absent.

  function rawState(tree, unbound) {
    return { k: "raw", tree: tree, text: tree ? emitTree(tree, 0).trimEnd() : "", unbound: !!unbound, error: "" };
  }

  function bind(spec, node, tree, trial) {
    const result = bindNode(spec, node, tree, !!trial);
    return result;
  }

  function bindNode(spec, node, tree, trial) {
    node = deref(spec, node);
    const fail = () => (trial ? null : rawState(tree, true));
    switch (node.w) {
      case "object": {
        if (!tree || tree.t !== "map") return fail();
        const state = { k: "object", props: {}, extra: [] };
        const byName = {};
        for (const prop of node.props) byName[prop.name] = prop;
        for (const [key, value] of tree.pairs) {
          const prop = key.tag === "str" ? byName[key.text] : undefined;
          if (!prop) {
            if (trial) return null;
            state.extra.push([key, value]);
            continue;
          }
          const bound = bindNode(spec, prop.node, value, trial);
          if (bound === null && trial) {
            // An optional prop written as null is absent.
            if (deref(spec, prop.node).w === "optional" && isNull(value)) continue;
            return null;
          }
          if (bound !== null) state.props[prop.name] = bound;
        }
        if (trial) {
          for (const prop of node.props) {
            if (prop.required && !(prop.name in state.props) && deref(spec, prop.node).w !== "const") {
              return null;
            }
          }
        }
        return state;
      }
      case "optional":
        if (isNull(tree)) return trial ? null : null;
        return bindNode(spec, node.inner, tree, trial);
      case "union": {
        if (node.discriminator) {
          const tag = mapGet(tree, node.discriminator);
          const index = node.variants.findIndex((v) => sameLiteral(v.tag, tag));
          if (index < 0) return fail();
          const inner = bindNode(spec, node.variants[index].node, tree, trial);
          if (inner === null) return null;
          return { k: "union", variant: index, inner: inner };
        }
        for (let index = 0; index < node.variants.length; index++) {
          const inner = bindNode(spec, node.variants[index].node, tree, true);
          if (inner !== null) {
            const settled = trial ? inner : bindNode(spec, node.variants[index].node, tree, false);
            return { k: "union", variant: index, inner: settled };
          }
        }
        return fail();
      }
      case "null":
        return isNull(tree) ? { k: "null" } : fail();
      case "const":
        return sameLiteral(node.value, tree) ? { k: "scalar", node: tree } : fail();
      case "choice":
        return node.values.some((v) => sameLiteral(v, tree)) ? { k: "scalar", node: tree } : fail();
      case "text":
        return tree && tree.t === "scalar" && tree.tag === "str" ? { k: "scalar", node: tree } : fail();
      case "number":
        return tree && tree.t === "scalar" &&
          (tree.tag === "int" || tree.tag === "float" || (tree.tag === "str" && numericText(tree.text, false)))
          ? { k: "scalar", node: tree }
          : fail();
      case "integer":
        return tree && tree.t === "scalar" &&
          (tree.tag === "int" ||
            (tree.tag === "float" && Number.isInteger(floatValue(tree.text))) ||
            (tree.tag === "str" && numericText(tree.text, true)))
          ? { k: "scalar", node: tree }
          : fail();
      case "boolean":
        return tree && tree.t === "scalar" && tree.tag === "bool" ? { k: "scalar", node: tree } : fail();
      case "list": {
        if (!tree || tree.t !== "seq") return fail();
        const items = [];
        for (const item of tree.items) {
          const bound = bindNode(spec, node.item, item, trial);
          if (bound === null && trial) {
            if (deref(spec, node.item).w === "optional" && isNull(item)) {
              items.push(null);
              continue;
            }
            return null;
          }
          items.push(bound);
        }
        return { k: "list", items: items };
      }
      case "tuple": {
        if (!tree || tree.t !== "seq" || tree.items.length !== node.items.length) return fail();
        const items = [];
        for (let i = 0; i < node.items.length; i++) {
          const bound = bindNode(spec, node.items[i], tree.items[i], trial);
          if (bound === null && trial) return null;
          items.push(bound);
        }
        return { k: "tuple", items: items };
      }
      case "map": {
        if (!tree || tree.t !== "map") return fail();
        const entries = [];
        for (const [key, value] of tree.pairs) {
          const bound = bindNode(spec, node.value, value, trial);
          if (bound === null && trial) return null;
          entries.push({ key: key, value: bound });
        }
        return { k: "map", entries: entries };
      }
      case "raw":
        return rawState(tree, false);
      default:
        throw new Error("no binding for widget " + node.w);
    }
  }

  function isNull(tree) {
    return tree && tree.t === "scalar" && tree.tag === "null";
  }

  /** Bind a whole document; the root is always an object state. */
  function bindDocument(spec, tree) {
    if (isNull(tree)) tree = { t: "map", pairs: [] };
    const state = bindNode(spec, spec.root, tree, false);
    return state;
  }

  /** Paths of every value kept as written because it fits no field. */
  function unboundPaths(spec, node, state, path, out) {
    out = out || [];
    path = path || "";
    if (state === null || state === undefined) return out;
    node = deref(spec, node);
    if (state.k === "raw") {
      if (state.unbound) out.push(path || "(document)");
      return out;
    }
    switch (node.w) {
      case "object":
        for (const [key] of state.extra) out.push(join(path, key.text));
        for (const prop of node.props) {
          if (prop.name in state.props) unboundPaths(spec, prop.node, state.props[prop.name], join(path, prop.name), out);
        }
        break;
      case "optional":
        unboundPaths(spec, node.inner, state, path, out);
        break;
      case "union":
        if (state.variant !== null) unboundPaths(spec, node.variants[state.variant].node, state.inner, path, out);
        break;
      case "list":
        state.items.forEach((item, i) => unboundPaths(spec, node.item, item, `${path}[${i}]`, out));
        break;
      case "tuple":
        if (!state) return;
        state.items.forEach((item, i) => unboundPaths(spec, node.items[i], item, `${path}[${i}]`, out));
        break;
      case "map":
        state.entries.forEach((e) => unboundPaths(spec, node.value, e.value, join(path, e.key.text), out));
        break;
      default:
        break;
    }
    return out;
  }

  function join(path, name) {
    return path ? `${path}.${name}` : String(name);
  }

  // ------------------------------------------------------------------
  // State -> YAML tree -> text
  // ------------------------------------------------------------------

  function toTree(spec, node, state) {
    node = deref(spec, node);
    if (node.w === "const") return literalScalar(node.value);
    if (state === null || state === undefined) return scalar("null", "null", false);
    if (state.k === "raw") return state.tree || scalar("null", "null", false);
    switch (node.w) {
      case "object": {
        const pairs = [];
        for (const prop of node.props) {
          const target = deref(spec, prop.node);
          const value = state.props[prop.name];
          const unchosen =
            value &&
            ((value.k === "union" && value.variant === null) ||
              (value.k === "raw" && value.tree === null));
          if (prop.name in state.props && value !== null && !unchosen) {
            pairs.push([scalar("str", prop.name, false), toTree(spec, prop.node, state.props[prop.name])]);
          } else if (target.w === "const") {
            pairs.push([scalar("str", prop.name, false), literalScalar(target.value)]);
          }
        }
        for (const [key, value] of state.extra) pairs.push([key, value]);
        return { t: "map", pairs: pairs };
      }
      case "optional":
        return toTree(spec, node.inner, state);
      case "union":
        if (state.variant === null) return scalar("null", "null", false);
        return toTree(spec, node.variants[state.variant].node, state.inner);
      case "null":
        return scalar("null", "null", false);
      case "list":
        return { t: "seq", items: state.items.map((item) => toTree(spec, node.item, item)) };
      case "tuple":
        return { t: "seq", items: state.items.map((item, i) => toTree(spec, node.items[i], item)) };
      case "map":
        return {
          t: "map",
          pairs: state.entries.map((e) => [e.key, toTree(spec, node.value, e.value)]),
        };
      default:
        return state.node;
    }
  }

  const PLAIN_UNSAFE_START = /^[-?:,\[\]{}#&*!|>'"%@`\s]/;

  function plainSafe(text, resolve, flow) {
    if (text === "") return false;
    if (PLAIN_UNSAFE_START.test(text) || /\s$/.test(text)) return false;
    if (/[\x00-\x1f\x7f\u0085\u2028\u2029]/.test(text)) return false;
    if (/: |:$| #/.test(text)) return false;
    if (/[,\[\]{}]/.test(text) && flow !== false) return false;
    return resolve(text) === "str";
  }

  function scalarText(node, resolve) {
    if (node.tag === "str") {
      return plainSafe(node.text, resolve) ? node.text : JSON.stringify(node.text);
    }
    if (node.tag === "null") return node.text === "" ? "null" : node.text;
    return node.text;
  }

  let activeResolve = null;

  function isScalarTree(tree) {
    return tree.t === "scalar";
  }

  function emitTree(tree, indent) {
    const resolve = activeResolve || ((t) => "str");
    const pad = " ".repeat(indent);
    if (tree.t === "scalar") return scalarText(tree, resolve) + "\n";
    if (tree.t === "seq") {
      if (!tree.items.length) return "[]\n";
      if (tree.items.every(isScalarTree) || tree.items.every((i) => i.t === "seq" && i.items.every(isScalarTree))) {
        return flowText(tree, resolve) + "\n";
      }
      let out = "";
      for (const item of tree.items) {
        const body = emitTree(item, indent + 2);
        if (item.t === "scalar" || isFlowable(item)) out += `${pad}- ${body}`;
        else out += `${pad}- ${body.slice(indent + 2)}`;
      }
      return out;
    }
    if (!tree.pairs.length) return "{}\n";
    let out = "";
    for (const [key, value] of tree.pairs) {
      const keyText = scalarText(key, resolve);
      if (value.t === "scalar" || isFlowable(value)) {
        out += `${pad}${keyText}: ${emitTree(value, indent + 2)}`;
      } else {
        out += `${pad}${keyText}:\n${emitTree(value, indent + 2)}`;
      }
    }
    return out;
  }

  function isFlowable(tree) {
    if (tree.t === "seq") {
      return !tree.items.length || tree.items.every(isScalarTree) ||
        tree.items.every((i) => i.t === "seq" && i.items.every(isScalarTree));
    }
    return tree.t === "map" && !tree.pairs.length;
  }

  function flowText(tree, resolve) {
    if (tree.t === "scalar") return scalarText(tree, resolve);
    if (tree.t === "seq") return "[" + tree.items.map((i) => flowText(i, resolve)).join(", ") + "]";
    return "{" + tree.pairs.map(([k, v]) => `${scalarText(k, resolve)}: ${flowText(v, resolve)}`).join(", ") + "}";
  }

  function emitDocument(spec, state) {
    activeResolve = makeResolver(spec.yaml);
    try {
      const tree = toTree(spec, spec.root, state);
      if (tree.t !== "map" || !tree.pairs.length) return "{}\n";
      // A blank line between top-level sections, for reading.
      const parts = tree.pairs.map(([k, v]) => emitTree({ t: "map", pairs: [[k, v]] }, 0));
      return parts.join("\n");
    } finally {
      activeResolve = null;
    }
  }

  function emitYamlTree(spec, tree) {
    activeResolve = makeResolver(spec.yaml);
    try {
      return emitTree(tree, 0);
    } finally {
      activeResolve = null;
    }
  }

  // ------------------------------------------------------------------
  // Structure check (NOT the authoritative check: see the page text)
  // ------------------------------------------------------------------

  function check(spec, state) {
    const resolve = makeResolver(spec.yaml);
    const problems = [];
    checkNode(spec, spec.root, state, "", problems, resolve);
    return problems;
  }

  function problem(out, path, message) {
    out.push({ path: path || "(document)", message: message, level: "problem" });
  }

  function note(out, path, message) {
    out.push({ path: path || "(document)", message: message, level: "note" });
  }

  function checkNode(spec, node, state, path, out, resolve) {
    node = deref(spec, node);
    if (state && state.k === "raw") {
      if (state.error) problem(out, path, state.error);
      else if (state.unbound) problem(out, path, "kept as written: this value fits no field here");
      return;
    }
    switch (node.w) {
      case "object": {
        if (!state) return;
        for (const [key] of state.extra) problem(out, join(path, key.text), "not a field of this block");
        for (const prop of node.props) {
          const child = state.props[prop.name];
          const target = deref(spec, prop.node);
          const childPath = join(path, prop.name);
          const emptyRaw = child && child.k === "raw" && child.tree === null && !child.error;
          const unchosen = child && child.k === "union" && child.variant === null;
          if (child === undefined || child === null || emptyRaw || (unchosen && !prop.required)) {
            if (prop.required && target.w !== "const") {
              problem(out, childPath, prop.refusal ? `required: ${prop.refusal}` : "required, no default");
            }
            continue;
          }
          checkNode(spec, prop.node, child, childPath, out, resolve);
        }
        return;
      }
      case "optional":
        if (state) checkNode(spec, node.inner, state, path, out, resolve);
        return;
      case "union":
        if (!state || state.variant === null) {
          problem(out, path, "choose one of the kinds");
          return;
        }
        checkNode(spec, node.variants[state.variant].node, state.inner, path, out, resolve);
        return;
      case "list":
        if (!state) return;
        if (node.minItems !== undefined && state.items.length < node.minItems) {
          problem(out, path, `needs at least ${node.minItems} item(s)`);
        }
        if (node.maxItems !== undefined && state.items.length > node.maxItems) {
          problem(out, path, `takes at most ${node.maxItems} item(s)`);
        }
        state.items.forEach((item, i) => checkNode(spec, node.item, item, `${path}[${i}]`, out, resolve));
        return;
      case "tuple":
        if (!state) return;
        state.items.forEach((item, i) => {
          if (item === null || item === undefined) problem(out, `${path}[${i}]`, "missing value");
          else checkNode(spec, node.items[i], item, `${path}[${i}]`, out, resolve);
        });
        return;
      case "map": {
        if (!state) return;
        const seen = new Set();
        state.entries.forEach((e) => {
          const key = `${e.key.tag}:${e.key.text}`;
          if (seen.has(key)) problem(out, join(path, e.key.text), "duplicate key");
          seen.add(key);
          if (e.key.text === "") problem(out, path, "empty key");
          checkNode(spec, node.value, e.value, join(path, e.key.text), out, resolve);
        });
        return;
      }
      case "const":
      case "null":
        return;
      case "choice":
      case "boolean":
        if (!state) problem(out, path, "choose a value");
        return;
      case "text": {
        if (!state) {
          problem(out, path, "enter a value");
          return;
        }
        const text = state.node.text;
        if (node.minLength !== undefined && text.length < node.minLength) problem(out, path, "must not be empty");
        return;
      }
      case "number":
      case "integer": {
        if (!state) {
          problem(out, path, "enter a number");
          return;
        }
        const scalarNode = state.node;
        // A value the user typed is resolved as the loader will read it.
        const tag = scalarNode.tag === "str" && scalarNode.quoted ? "str" : resolve(scalarNode.text);
        let value;
        if (tag === "int" || tag === "float") {
          value = numericValue({ tag: tag, text: scalarNode.text });
          if (node.w === "integer" && !Number.isInteger(value)) {
            problem(out, path, `${JSON.stringify(scalarNode.text)} is not an integer`);
            return;
          }
        } else if (numericText(scalarNode.text, node.w === "integer")) {
          value = textNumber(scalarNode.text);
          note(
            out,
            path,
            `${JSON.stringify(scalarNode.text)} is read as text by RadioSim's YAML loader ` +
              "(it reads an exponent only with a decimal point and a signed exponent, e.g. 1.0e+9). " +
              "Most number fields convert such text, some refuse it; write it as a YAML number to be sure"
          );
        } else {
          problem(
            out,
            path,
            `${JSON.stringify(scalarNode.text)} is not ${node.w === "integer" ? "an integer" : "a number"}`
          );
          return;
        }
        if (node.min !== undefined && !(value >= node.min)) problem(out, path, `must be at least ${node.min}`);
        if (node.max !== undefined && !(value <= node.max)) problem(out, path, `must be at most ${node.max}`);
        if (node.xmin !== undefined && !(value > node.xmin)) problem(out, path, `must be greater than ${node.xmin}`);
        if (node.xmax !== undefined && !(value < node.xmax)) problem(out, path, `must be less than ${node.xmax}`);
        return;
      }
      default:
        return;
    }
  }

  // ------------------------------------------------------------------
  // Fresh states for the form
  // ------------------------------------------------------------------

  /** A new state for a node the user adds: required parts present, every
   * choice left unchosen, nothing defaulted. */
  function fresh(spec, node) {
    node = deref(spec, node);
    switch (node.w) {
      case "object": {
        const state = { k: "object", props: {}, extra: [] };
        for (const prop of node.props) {
          const target = deref(spec, prop.node);
          if (prop.required && (target.w === "object" || target.w === "list" || target.w === "map" || target.w === "tuple")) {
            state.props[prop.name] = fresh(spec, prop.node);
          } else if (prop.required && target.w === "union") {
            state.props[prop.name] = { k: "union", variant: null, inner: null };
          }
        }
        return state;
      }
      case "optional":
        return fresh(spec, node.inner);
      case "union":
        return { k: "union", variant: null, inner: null };
      case "list":
        return { k: "list", items: [] };
      case "tuple":
        return { k: "tuple", items: node.items.map(() => null) };
      case "map":
        return { k: "map", entries: [] };
      case "null":
        return { k: "null" };
      case "raw":
        return { k: "raw", tree: null, text: "", unbound: false, error: "" };
      default:
        return null;
    }
  }

  /** Re-read a raw field's YAML text into its tree. */
  function setRawText(spec, state, text) {
    state.text = text;
    state.unbound = false;
    if (!text.trim()) {
      state.tree = null;
      state.error = "empty value";
      return;
    }
    try {
      state.tree = parseYaml(text, spec.yaml);
      state.error = "";
    } catch (error) {
      state.tree = null;
      state.error = String(error.message || error);
    }
  }

  const api = {
    YamlSubsetError: YamlSubsetError,
    makeResolver: makeResolver,
    parseYaml: parseYaml,
    treeJson: treeJson,
    scalar: scalar,
    scalarValue: scalarValue,
    literalScalar: literalScalar,
    deref: deref,
    bind: bind,
    bindDocument: bindDocument,
    unboundPaths: unboundPaths,
    toTree: toTree,
    emitDocument: emitDocument,
    emitYamlTree: emitYamlTree,
    check: check,
    fresh: fresh,
    setRawText: setRawText,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RadioSimBuilderCore = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
