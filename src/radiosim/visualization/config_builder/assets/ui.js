/*
 * RadioSim config builder: the form.  Renders the spec compiled from the
 * config models, keeps the document state of core.js, and shows the YAML and
 * the structure check live.  No network, no storage, no tracking.
 */
(function () {
  "use strict";

  const core = window.RadioSimBuilderCore;
  const spec = JSON.parse(document.getElementById("builder-spec").textContent);
  const embedded = JSON.parse(document.getElementById("builder-document").textContent);
  const resolve = core.makeResolver(spec.yaml);

  let state = null;
  let pending = null;
  let idCounter = 0;

  // ------------------------------------------------------------------
  // Small DOM helpers
  // ------------------------------------------------------------------

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function nextId(prefix) {
    idCounter += 1;
    return `${prefix}-${idCounter}`;
  }

  function pathId(path) {
    return "f-" + (path || "root").replace(/[^A-Za-z0-9_-]/g, "_");
  }

  /** Docstring text to HTML-safe nodes: ``code`` and :role:`x` become code. */
  function docNodes(text) {
    const fragment = document.createDocumentFragment();
    const paragraphs = text.split(/\n\s*\n/);
    for (const paragraph of paragraphs) {
      const p = el("p");
      const flat = paragraph.replace(/\s+/g, " ").trim();
      const pattern = /``([^`]+)``|:[a-z]+:`~?([^`]+)`/g;
      let last = 0;
      let match;
      while ((match = pattern.exec(flat))) {
        if (match.index > last) p.append(flat.slice(last, match.index));
        p.append(el("code", { text: match[1] || match[2] }));
        last = pattern.lastIndex;
      }
      if (last < flat.length) p.append(flat.slice(last));
      fragment.append(p);
    }
    return fragment;
  }

  function inlineDoc(text) {
    const span = el("span");
    const node = docNodes(text);
    for (const p of Array.from(node.childNodes)) span.append(...Array.from(p.childNodes));
    return span;
  }

  function literalText(value) {
    if (value === null) return "null";
    if (typeof value === "string") return value;
    return JSON.stringify(value);
  }

  function changed() {
    if (pending) clearTimeout(pending);
    pending = setTimeout(refreshOutput, 120);
  }

  // ------------------------------------------------------------------
  // Field help
  // ------------------------------------------------------------------

  function helpBlock(prop, describedIds) {
    const parts = [];
    if (prop.doc) {
      const id = nextId("doc");
      describedIds.push(id);
      const doc = prop.doc;
      const first = doc.split(/\n\s*\n/)[0];
      const box = el("div", { class: "help", id: id }, docNodes(first));
      if (first.length < doc.length) {
        box.append(el("details", {}, el("summary", { text: "More" }), docNodes(doc.slice(first.length).trim())));
      }
      parts.push(box);
    }
    if (prop.refusal) {
      const id = nextId("refusal");
      describedIds.push(id);
      parts.push(
        el("p", { class: "refusal", id: id }, el("strong", { text: "If left out: " }), inlineDoc(prop.refusal))
      );
    }
    return parts;
  }

  function badges(prop, node) {
    const out = el("span", { class: "badges" });
    const target = core.deref(spec, node);
    if (prop.required && target.w !== "const") {
      out.append(el("span", { class: "badge required", text: "required" }));
    }
    if (!prop.required && "default" in prop && prop.default !== null) {
      out.append(el("span", { class: "badge", text: `default: ${literalText(prop.default)}` }));
    } else if (!prop.required && target.w !== "const") {
      out.append(el("span", { class: "badge", text: "optional" }));
    }
    return out;
  }

  // ------------------------------------------------------------------
  // Rendering
  // ------------------------------------------------------------------
  //
  // render(node, get, set, path, ctx) returns an element.  get() reads the
  // current state of this position, set(s) replaces it.  ctx carries the
  // field's label id, readings and described-by ids for leaf controls.

  function render(node, get, set, path, ctx) {
    const target = core.deref(spec, node);
    switch (target.w) {
      case "object":
        return renderObject(target, get, set, path, ctx);
      case "optional":
        return render(target.inner, get, set, path, ctx);
      case "union":
        return renderUnion(target, get, set, path, ctx);
      case "list":
        return renderList(target, get, set, path, ctx);
      case "tuple":
        return renderTuple(target, get, set, path, ctx);
      case "map":
        return renderMap(target, get, set, path, ctx);
      case "raw":
        return renderRaw(target, get, set, path, ctx);
      case "const":
        return el("span", { class: "fixed", id: ctx.controlId }, el("code", { text: literalText(target.value) }), " (fixed)");
      case "null":
        return el("span", { class: "fixed", id: ctx.controlId }, el("code", { text: "null" }));
      case "choice":
        return renderChoice(target, get, set, path, ctx);
      case "boolean":
        return renderBoolean(target, get, set, path, ctx);
      default:
        return renderScalarInput(target, get, set, path, ctx);
    }
  }

  function renderScalarInput(node, get, set, path, ctx) {
    const current = get();
    const input = el("input", {
      type: "text",
      id: ctx.controlId,
      value: current && current.node ? current.node.text : "",
      inputmode: node.w === "text" ? null : "decimal",
      spellcheck: node.w === "text" ? null : "false",
      placeholder: ctx.placeholder,
      "aria-describedby": ctx.describedBy || null,
      "aria-required": ctx.required ? "true" : null,
      "aria-labelledby": ctx.labelledBy || null,
      class: node.w === "text" ? "text" : "number",
    });
    input.addEventListener("input", () => {
      const text = input.value;
      if (text === "") set(undefined);
      else if (node.w === "text") set({ k: "scalar", node: core.scalar("str", text, true) });
      else set({ k: "scalar", node: core.scalar(resolve(text.trim()), text.trim(), false) });
      changed();
    });
    return input;
  }

  function renderBoolean(node, get, set, path, ctx) {
    const current = get();
    const value = current && current.node ? core.scalarValue(current.node) : undefined;
    const select = el(
      "select",
      {
        id: ctx.controlId,
        "aria-describedby": ctx.describedBy || null,
        "aria-labelledby": ctx.labelledBy || null,
      },
      el("option", { value: "", text: ctx.placeholder ? `(not set: ${ctx.placeholder})` : "(not set)" }),
      el("option", { value: "true", text: "true", selected: value === true }),
      el("option", { value: "false", text: "false", selected: value === false })
    );
    select.addEventListener("change", () => {
      if (select.value === "") set(undefined);
      else set({ k: "scalar", node: core.literalScalar(select.value === "true") });
      changed();
    });
    return select;
  }

  function renderChoice(node, get, set, path, ctx) {
    const current = get();
    const readings = Object.assign({}, node.readings || {}, ctx.readings || {});
    const chosen = current && current.node ? core.scalarValue(current.node) : undefined;
    const useRadios = node.values.length <= 6 || Object.keys(readings).length > 0;
    if (!useRadios) {
      const select = el(
        "select",
        {
          id: ctx.controlId,
          "aria-describedby": ctx.describedBy || null,
          "aria-labelledby": ctx.labelledBy || null,
        },
        el("option", { value: "", text: ctx.required ? "(choose: required)" : "(not set)" })
      );
      node.values.forEach((value, index) => {
        select.append(el("option", { value: String(index), text: literalText(value), selected: chosen === value }));
      });
      select.addEventListener("change", () => {
        if (select.value === "") set(undefined);
        else set({ k: "scalar", node: core.literalScalar(node.values[Number(select.value)]) });
        changed();
      });
      return select;
    }
    const name = nextId("choice");
    const group = el("div", {
      class: "choices",
      role: "radiogroup",
      id: ctx.controlId,
      "aria-labelledby": ctx.labelledBy || null,
      "aria-describedby": ctx.describedBy || null,
      "aria-required": ctx.required ? "true" : null,
      tabindex: "-1",
    });
    const host = el("div", { class: "choice-host" }, group);
    node.values.forEach((value) => {
      const id = nextId("opt");
      const radio = el("input", { type: "radio", name: name, id: id, checked: chosen === value });
      radio.addEventListener("change", () => {
        if (radio.checked) {
          set({ k: "scalar", node: core.literalScalar(value) });
          clear.hidden = false;
          changed();
        }
      });
      const label = el("label", { for: id }, el("code", { text: literalText(value) }));
      const reading = readings[literalText(value)];
      if (reading) label.append(" \u2014 ", inlineDoc(reading));
      group.append(el("div", { class: "choice" }, radio, label));
    });
    const clear = el("button", {
      type: "button",
      class: "link",
      text: "Clear choice",
      hidden: chosen === undefined,
      onclick: () => {
        for (const radio of group.querySelectorAll("input")) radio.checked = false;
        set(undefined);
        clear.hidden = true;
        changed();
      },
    });
    host.append(clear);
    return host;
  }

  function renderObject(node, get, set, path, ctx) {
    const box = el("div", { class: "object", id: ctx.controlId });
    if (node.summary && !ctx.hideSummary) {
      const first = node.summary.split(/\n\s*\n/)[0];
      box.append(el("div", { class: "summary" }, docNodes(first)));
    }
    if (node.note) {
      box.append(el("p", { class: "refusal" }, el("strong", { text: "An empty block is refused: " }), inlineDoc(node.note)));
    }
    const current = get();
    for (const prop of node.props) {
      const target = core.deref(spec, prop.node);
      if (ctx.discriminator && prop.name === ctx.discriminator) continue;
      if (target.w === "const") continue;
      box.append(renderProp(prop, current, path));
    }
    if (current && current.extra && current.extra.length) {
      const extra = el("div", { class: "unbound" });
      extra.append(el("p", { text: "These keys are not fields of this block. They are kept as written:" }));
      const pre = el("pre", { text: core.emitYamlTree(spec, { t: "map", pairs: current.extra }) });
      extra.append(
        pre,
        el("button", {
          type: "button",
          text: "Remove these keys",
          onclick: () => {
            current.extra = [];
            extra.remove();
            changed();
          },
        })
      );
      box.append(extra);
    }
    return box;
  }

  function isBlock(node) {
    const target = core.deref(spec, node);
    if (target.w === "optional") return isBlock(target.inner);
    return ["object", "list", "map", "union", "tuple", "raw"].includes(target.w);
  }

  function renderProp(prop, objState, parentPath, opts) {
    const path = parentPath ? `${parentPath}.${prop.name}` : prop.name;
    const target = core.deref(spec, prop.node);
    const optional = target.w === "optional";
    const block = isBlock(prop.node) && !(target.w === "union" && !target.discriminator && allLeaves(target));
    const wrapper = el("div", { class: block ? "field block" : "field", "data-path": path });
    const labelId = nextId("label");
    const controlId = pathId(path);
    const describedIds = [];
    const get = () => objState.props[prop.name];
    const set = (value) => {
      if (value === undefined) delete objState.props[prop.name];
      else objState.props[prop.name] = value;
    };
    const heading = el(
      block ? "h4" : "label",
      block ? { id: labelId, class: "field-name" } : { id: labelId, for: controlId, class: "field-name" },
      el("code", { text: prop.name })
    );
    wrapper.append(el("div", { class: "field-head" }, heading, badges(prop, prop.node)));
    const help = helpBlock(prop, describedIds);
    const body = el("div", { class: "field-body" });
    const placeholder = "default" in prop && prop.default !== null ? literalText(prop.default) : null;
    const ctx = {
      controlId: controlId,
      labelledBy: labelId,
      describedBy: describedIds.join(" "),
      readings: prop.readings,
      required: prop.required,
      placeholder: placeholder,
      hideSummary: !!(opts && opts.hideSummary),
    };

    const needsAdd = block && (optional || !prop.required);
    function fill() {
      body.replaceChildren();
      const present = get() !== undefined && get() !== null;
      if (needsAdd && !present) {
        const note = prop.required
          ? "Not written yet."
          : "default" in prop
            ? "Not in the document: the model's default applies."
            : "Not in the document.";
        body.append(
          el("p", { class: "absent", text: note }),
          el("button", {
            type: "button",
            text: `Add ${prop.name}`,
            onclick: () => {
              set(core.fresh(spec, prop.node));
              fill();
              changed();
              const first = body.querySelector("input, select, textarea, button");
              if (first) first.focus();
            },
          })
        );
        return;
      }
      if (needsAdd && present) {
        body.append(
          el("button", {
            type: "button",
            class: "remove",
            text: `Remove ${prop.name}`,
            "aria-label": `Remove ${path}`,
            onclick: () => {
              set(undefined);
              fill();
              changed();
            },
          })
        );
      }
      if (block && prop.required && !present) set(core.fresh(spec, prop.node));
      body.append(render(prop.node, get, set, path, ctx));
    }
    fill();
    wrapper.append(...help, body);
    return wrapper;
  }

  function allLeaves(union) {
    return union.variants.every((v) => !isBlock(v.node));
  }

  function renderUnion(node, get, set, path, ctx) {
    const host = el("div", { class: "union" });
    const current = get();
    const selectId = ctx.controlId;
    const select = el(
      "select",
      {
        id: selectId,
        "aria-labelledby": ctx.labelledBy || null,
        "aria-describedby": ctx.describedBy || null,
      },
      el("option", {
        value: "",
        text: node.discriminator ? `(choose ${node.discriminator})` : "(choose a form)",
      })
    );
    node.variants.forEach((variant, index) => {
      select.append(
        el("option", { value: String(index), text: variant.label, selected: current && current.variant === index })
      );
    });
    const label = node.discriminator
      ? el("label", { for: selectId, class: "variant-label" }, el("code", { text: node.discriminator }), " ")
      : el("label", { for: selectId, class: "variant-label", text: "Form: " });
    const inner = el("div", { class: "variant" });
    function fillInner() {
      inner.replaceChildren();
      const s = get();
      if (!s || s.variant === null || s.variant === undefined) return;
      const variant = node.variants[s.variant];
      const innerCtx = {
        controlId: `${ctx.controlId}-v`,
        labelledBy: ctx.labelledBy,
        describedBy: ctx.describedBy,
        readings: ctx.readings,
        required: true,
        discriminator: node.discriminator,
        placeholder: null,
      };
      inner.append(
        render(
          variant.node,
          () => get().inner,
          (value) => {
            get().inner = value === undefined ? null : value;
          },
          path,
          innerCtx
        )
      );
    }
    select.addEventListener("change", () => {
      if (select.value === "") {
        set(ctx.required ? { k: "union", variant: null, inner: null } : undefined);
      } else {
        const index = Number(select.value);
        set({ k: "union", variant: index, inner: core.fresh(spec, node.variants[index].node) });
      }
      fillInner();
      changed();
    });
    host.append(el("div", { class: "variant-pick" }, label, select));
    fillInner();
    host.append(inner);
    return host;
  }

  function renderList(node, get, set, path, ctx) {
    const host = el("div", { class: "list", id: ctx.controlId });
    function fill() {
      host.replaceChildren();
      let current = get();
      if (!current) {
        current = { k: "list", items: [] };
        set(current);
      }
      const ol = el("ol", { class: "items" });
      current.items.forEach((item, index) => {
        const itemPath = `${path}[${index}]`;
        const li = el("li", { class: "item" });
        const itemCtx = {
          controlId: pathId(itemPath),
          labelledBy: null,
          describedBy: null,
          readings: ctx.readings,
          required: true,
          placeholder: null,
        };
        const head = el("div", { class: "item-head" }, el("span", { class: "item-name", text: `Item ${index + 1}` }));
        head.append(
          el("button", {
            type: "button",
            class: "remove",
            text: "Remove",
            "aria-label": `Remove item ${index + 1} of ${path}`,
            onclick: () => {
              current.items.splice(index, 1);
              fill();
              changed();
            },
          })
        );
        li.append(
          head,
          render(
            node.item,
            () => current.items[index],
            (value) => {
              current.items[index] = value === undefined ? null : value;
            },
            itemPath,
            itemCtx
          )
        );
        ol.append(li);
      });
      host.append(ol);
      const limits = [];
      if (node.minItems !== undefined) limits.push(`at least ${node.minItems}`);
      if (node.maxItems !== undefined) limits.push(`at most ${node.maxItems}`);
      if (limits.length) host.append(el("p", { class: "hint", text: `Takes ${limits.join(" and ")} item(s).` }));
      host.append(
        el("button", {
          type: "button",
          text: "Add item",
          "aria-label": `Add an item to ${path}`,
          onclick: () => {
            current.items.push(core.fresh(spec, node.item));
            fill();
            changed();
          },
        })
      );
    }
    fill();
    return host;
  }

  function renderTuple(node, get, set, path, ctx) {
    let current = get();
    if (!current) {
      current = core.fresh(spec, node);
      set(current);
    }
    const host = el("div", { class: "tuple", id: ctx.controlId, role: "group", "aria-labelledby": ctx.labelledBy || null });
    node.items.forEach((itemNode, index) => {
      const id = nextId("tuple");
      host.append(
        el("label", { for: id, class: "tuple-label", text: `${index + 1}` }),
        render(
          itemNode,
          () => current.items[index],
          (value) => {
            current.items[index] = value === undefined ? null : value;
          },
          `${path}[${index}]`,
          { controlId: id, required: true, placeholder: null }
        )
      );
    });
    return host;
  }

  function renderMap(node, get, set, path, ctx) {
    const host = el("div", { class: "map", id: ctx.controlId });
    function fill() {
      host.replaceChildren();
      let current = get();
      if (!current) {
        current = { k: "map", entries: [] };
        set(current);
      }
      const list = el("ul", { class: "items" });
      current.entries.forEach((entry, index) => {
        const keyId = nextId("key");
        const keyInput = el("input", { type: "text", id: keyId, value: entry.key.text, class: "key" });
        keyInput.addEventListener("input", () => {
          const text = keyInput.value;
          entry.key = core.scalar(resolve(text) === "int" ? "int" : "str", text, false);
          changed();
        });
        const li = el(
          "li",
          { class: "item" },
          el(
            "div",
            { class: "item-head" },
            el("label", { for: keyId, text: "Key " }),
            keyInput,
            el("button", {
              type: "button",
              class: "remove",
              text: "Remove",
              "aria-label": `Remove entry ${entry.key.text || index + 1} of ${path}`,
              onclick: () => {
                current.entries.splice(index, 1);
                fill();
                changed();
              },
            })
          ),
          render(
            node.value,
            () => entry.value,
            (value) => {
              entry.value = value === undefined ? null : value;
            },
            `${path}.${entry.key.text}`,
            { controlId: nextId("value"), required: true, placeholder: null }
          )
        );
        list.append(li);
      });
      host.append(
        list,
        el("button", {
          type: "button",
          text: "Add entry",
          "aria-label": `Add an entry to ${path}`,
          onclick: () => {
            current.entries.push({ key: core.scalar("str", "", false), value: core.fresh(spec, node.value) });
            fill();
            changed();
          },
        })
      );
    }
    fill();
    return host;
  }

  function renderRaw(node, get, set, path, ctx) {
    let current = get();
    if (!current) {
      current = core.fresh(spec, node);
      set(current);
    }
    const host = el("div", { class: current.unbound ? "raw unbound" : "raw" });
    if (current.unbound) {
      host.append(
        el("p", {
          text: "This value fits no field here, so it is kept exactly as written. Edit it as YAML, or remove it.",
        })
      );
    } else {
      host.append(el("p", { class: "hint", text: "Free YAML value: the schema gives no form for it." }));
    }
    const errorId = nextId("rawerr");
    const area = el("textarea", {
      id: ctx.controlId,
      rows: Math.min(12, Math.max(2, current.text.split("\n").length + 1)),
      spellcheck: "false",
      "aria-labelledby": ctx.labelledBy || null,
      "aria-describedby": [ctx.describedBy, errorId].filter(Boolean).join(" "),
    });
    area.value = current.text;
    const error = el("p", { class: "error", id: errorId, role: "status" });
    area.addEventListener("input", () => {
      core.setRawText(spec, current, area.value);
      error.textContent = current.error;
      changed();
    });
    host.append(area, error);
    return host;
  }

  // ------------------------------------------------------------------
  // Page
  // ------------------------------------------------------------------

  function renderForm() {
    const form = document.getElementById("form");
    form.replaceChildren();
    idCounter = 0;
    const rootNode = core.deref(spec, spec.root);
    for (const prop of rootNode.props) {
      const section = el("section", { class: "section", "aria-labelledby": `sec-${prop.name}` });
      const target = core.deref(spec, prop.node);
      const summaryNode = core.deref(spec, target.w === "optional" ? target.inner : target);
      section.append(
        el(
          "h2",
          { id: `sec-${prop.name}` },
          el("code", { text: prop.name }),
          prop.required ? el("span", { class: "badge required", text: "required" }) : null
        )
      );
      if (summaryNode && summaryNode.summary) {
        const first = summaryNode.summary.split(/\n\s*\n/)[0];
        section.append(el("div", { class: "summary" }, docNodes(first)));
      }
      const field = renderProp(prop, state, "", { hideSummary: true });
      field.querySelector(".field-head").remove();
      section.append(field);
      form.append(section);
    }
  }

  function fileName() {
    const value = document.getElementById("filename").value.trim();
    return value || "config.yaml";
  }

  function refreshOutput() {
    pending = null;
    const yaml = core.emitDocument(spec, state);
    document.getElementById("yaml").textContent = yaml;
    document.getElementById("validate-command").textContent = `radiosim validate ${fileName()}`;
    const found = core.check(spec, state);
    const problems = found.filter((item) => item.level === "problem");
    const notes = found.filter((item) => item.level === "note");
    const list = document.getElementById("problems");
    list.replaceChildren();
    const noteList = document.getElementById("notes");
    noteList.replaceChildren();
    for (const item of notes) noteList.append(el("li", {}, checkLink(item), ": ", item.message));
    document.getElementById("notes-title").hidden = !notes.length;
    const summary = document.getElementById("check-summary");
    if (problems.length) {
      summary.textContent = `${problems.length} structural problem${problems.length === 1 ? "" : "s"} found.`;
      for (const item of problems) list.append(el("li", {}, checkLink(item), ": ", item.message));
    } else {
      summary.textContent =
        "No structural problems found. This is not a validation: cross-field rules, files and " +
        "loader options are checked only by radiosim validate.";
    }
  }

  function checkLink(item) {
    const link = el("a", { href: "#" + pathId(item.path === "(document)" ? "" : item.path), text: item.path });
    link.addEventListener("click", (event) => {
      const target = document.getElementById(link.getAttribute("href").slice(1));
      if (!target) return;
      event.preventDefault();
      let parent = target.parentElement;
      while (parent) {
        if (parent.tagName === "DETAILS") parent.open = true;
        parent = parent.parentElement;
      }
      target.scrollIntoView({ block: "center" });
      const focusable = target.matches("input, select, textarea, [tabindex]")
        ? target
        : target.querySelector("input, select, textarea, button");
      if (focusable) focusable.focus();
    });
    return link;
  }

  function status(message) {
    document.getElementById("status").textContent = message;
  }

  function loadText(text, label) {
    let tree;
    try {
      tree = core.parseYaml(text, spec.yaml);
    } catch (error) {
      status(`Could not read ${label}: ${error.message}`);
      return;
    }
    loadTree(tree, label);
  }

  function loadTree(tree, label) {
    if (tree.t !== "map" && !(tree.t === "scalar" && tree.tag === "null")) {
      status(`Could not load ${label}: the document must be a mapping of sections.`);
      return;
    }
    state = core.bindDocument(spec, tree);
    renderForm();
    refreshOutput();
    const unbound = core.unboundPaths(spec, spec.root, state);
    status(
      `Loaded ${label}. Comments are not kept.` +
        (unbound.length
          ? ` ${unbound.length} value(s) fit no field and are kept as written: ${unbound.join(", ")}.`
          : "")
    );
  }

  function download() {
    const blob = new Blob([core.emitDocument(spec, state)], { type: "application/yaml" });
    const url = URL.createObjectURL(blob);
    const link = el("a", { href: url, download: fileName() });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status(`Saved ${fileName()}. Check it with: radiosim validate ${fileName()}`);
  }

  function copy() {
    const text = core.emitDocument(spec, state);
    const done = () => status("YAML copied.");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done));
    } else fallbackCopy(text, done);
  }

  function fallbackCopy(text, done) {
    const area = el("textarea", { class: "offscreen", "aria-hidden": "true" });
    area.value = text;
    document.body.append(area);
    area.select();
    try {
      document.execCommand("copy");
      done();
    } catch (error) {
      status("Copy failed: select the YAML and copy it by hand.");
    }
    area.remove();
  }

  function start() {
    document.getElementById("version").textContent = spec.radiosim_version;
    document.getElementById("download").addEventListener("click", download);
    document.getElementById("copy").addEventListener("click", copy);
    document.getElementById("filename").addEventListener("input", changed);
    document.getElementById("file").addEventListener("change", (event) => {
      const file = event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => loadText(String(reader.result), file.name);
      reader.onerror = () => status(`Could not read ${file.name}.`);
      reader.readAsText(file);
      event.target.value = "";
    });
    document.getElementById("paste-load").addEventListener("click", () => {
      loadText(document.getElementById("paste").value, "the pasted YAML");
    });
    document.getElementById("reset").addEventListener("click", () => {
      if (!window.confirm("Start an empty document? The current one is discarded.")) return;
      state = core.fresh(spec, spec.root);
      renderForm();
      refreshOutput();
      status("Started an empty document.");
    });
    if (embedded) {
      loadTree(embedded.tree, embedded.label);
    } else {
      state = core.fresh(spec, spec.root);
      renderForm();
      refreshOutput();
    }
  }

  start();
})();
