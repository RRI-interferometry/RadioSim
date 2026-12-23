Config Builder
==============

``radiosim config-builder`` writes a page that helps you write a RadioSim YAML
document. The page is one HTML file: open it from disk in any current web
browser. It needs no server and no network, and it sends nothing anywhere.

.. code-block:: bash

   radiosim config-builder --output builder.html --open
   radiosim config-builder --output builder.html --load configs/config.yaml

``--output`` names the file (default ``radiosim-config-builder.html`` in the
current folder). ``--load`` opens an existing document in the page. ``--open``
opens the written page in your default browser.

Where the form comes from
-------------------------

RadioSim builds the form from its own configuration models each time it
writes the page, so the page always matches the RadioSim version that wrote
it. It is not a copy kept by hand:

- sections, blocks, fields, allowed values, bounds, required fields and
  defaults come from the JSON schema of ``RadioSimConfig``;
- each entry of ``sky_model.sources`` offers every registered loader ``kind``.
  The built-in kinds take their own fields. Every other loader name and alias
  takes its ``options``, typed from the loader's own parameters, and its
  required conventions are marked with the refusal text the loader gives
  when they are missing;
- the help under a field is the model's own documentation: its class
  docstring, the comment above the field, or the entry for it in its module's
  docstring. Where that text describes each allowed value, every value gets
  its own line. A required choice also shows the message ``radiosim validate``
  prints when the choice is missing;
- numbers are spelled and read by the scalar rules of RadioSim's YAML loader.

A test fails when a model gains a field that the generated form does not
show.

Using the page
--------------

The left side holds one part per top-level section, in the order the models
declare them (``instrument``, ``beams``, ``baseline_selection``, ``receptors``,
``jones``, ``noise``, ``sky_model``, ``obs_time``, ``obs_frequency``,
``visibility``, ``execution``, ``workflow``). Sections and blocks that a
document may leave out have an *Add* button. A block that is not added is not
written, and the model's default applies. A Jones term is a block you add
under ``jones``. To turn a term off, use its *Remove* button. There is no
``enabled: false``.

Fields marked *required* have no default. A required choice starts with
nothing selected: the page never picks a reading for you. Fields with a model
default show that default and are written only when you set them. To unset a
choice, use *Clear choice*.

The right side shows the YAML document as you edit it. *Download* saves it
under the file name above it, and *Copy* puts it on the clipboard. Relative
paths in a document are read from the folder the document is saved in, so
save it where its paths make sense.

Loading a document
------------------

Use *Open a YAML file* or *Paste YAML* to edit an existing document. The page
reads plain YAML (block and flow mappings and sequences, quoted and plain
scalars, comments). It refuses anchors, aliases, tags, block scalars, merge
keys and plain values continued over several lines, and says so. For such a
document, use ``radiosim config-builder --load FILE``: the command reads the
file with RadioSim's own YAML loader and opens the result in the page.

Comments are not kept. A value that fits no field (an unknown key, or a value
of the wrong kind) is kept exactly as written, shown as YAML text you can
edit or remove, and listed by the structure check.

What the page checks, and what it does not
------------------------------------------

The *Structure check* lists:

- required fields and required choices that are missing;
- values outside a field's allowed values or numeric bounds;
- text in a number field that is no number at all;
- lists that are too short or too long;
- keys and values that fit no field.

Under *Notes* it lists numbers that RadioSim's YAML loader reads as text.
The loader reads an exponent only with a decimal point and a signed
exponent: ``1e9`` and ``1.0e9`` are text, ``1.0e+9`` is a number. Most
number fields convert such text (``obs_time.duration_seconds: 1e9`` is read
as one billion seconds), but some fields refuse it, and the page cannot tell
which. Write ``1.0e+9`` to be sure.

It does not check rules between fields (for example, that
``visibility.pixel_sum_accuracy`` is required with a HEALPix sky), loader
options beyond their types, whether files exist, or anything resolved when
the document is loaded. An empty problem list does not mean the document is
valid. Always check the saved file with:

.. code-block:: bash

   radiosim validate config.yaml

``radiosim validate`` is the check RadioSim itself runs.
