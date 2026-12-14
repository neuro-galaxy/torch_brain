Creating a Brainsets Plugin
===========================

A plugin is a regular Python package that ships its own brainset pipelines (and,
optionally, ``Dataset`` classes). Once installed, its pipelines show up in
``brainsets list`` and run through ``brainsets prepare`` like built-in ones, without
needing to be merged into ``torch_brain``.

Plugin brainsets are always addressed as ``<namespace>:<brainset_id>``:

.. code-block:: console

    $ pip install git+https://github.com/me/my_plugin
    $ brainsets prepare my_ns:my_brainset

Bare names (and ``torch_brain:<brainset_id>``) always refer to built-in brainsets.
Processed data is written to the usual ``<processed_dir>/<brainset_id>/`` folder.

A complete reference plugin is
`openneuro_brainsets <https://github.com/milosobral/openneuro_brainsets>`__.


Package layout
--------------

Each pipeline is a folder containing a ``pipeline.py`` (see
:doc:`create_pipeline`). Put them in one sub-package of your plugin:

.. code-block:: text

    my_plugin/
    ├── pyproject.toml
    └── my_plugin/
        ├── __init__.py          # keep torch-free
        ├── datasets.py          # optional Dataset classes
        └── pipelines/
            ├── __init__.py
            ├── my_brainset/
            │   └── pipeline.py
            └── other_brainset/
                ├── pipeline.py
                └── session_ids.txt

Folders starting with ``.`` or ``_`` and folders without a ``pipeline.py`` are
ignored.


Registering the plugin
----------------------

Declare a single entry point in the ``brainsets.pipelines`` group. The entry point
name is your namespace and its value is the package holding your pipelines:

.. code-block:: toml

    [project.entry-points."brainsets.pipelines"]
    my_ns = "my_plugin.pipelines"

    [tool.setuptools.package-data]
    "my_plugin" = ["**/*"]

* The namespace must match ``^[a-z0-9_]+$`` and cannot be ``torch_brain``.
* The value must be a package (``my_plugin.pipelines``), not an object
  (``my_plugin.pipelines:something``).
* ``package-data = ["**/*"]`` makes sure ``pipeline.py`` files and supporting files
  (session lists, JSON, ...) are included in your wheel.

If multiple installed distributions claim the same namespace, all of them are
reported as broken so resolution never depends on ``sys.path`` order. Broken plugins
are listed at the bottom of ``brainsets list`` and raise an error on
``brainsets prepare``; they never break built-in brainsets.


Dependencies
------------

Default: run in the active environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For most plugins, declare all pipeline dependencies in your ``pyproject.toml`` and
**omit** the ``# /// brainset-pipeline`` block from ``pipeline.py``. ``brainsets
prepare`` then runs the pipeline directly with the current Python interpreter. This
works offline (e.g. on HPC clusters) and avoids installing dependencies twice.

Since the pipeline runs from the user's working directory, use **absolute package
imports** for helper modules:

.. code-block:: python

    from my_plugin.pipelines.other_brainset.split import make_splits  # good
    from split import make_splits                                     # breaks

Opt-in: isolated ``uv`` environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If some pipelines need conflicting dependencies (e.g. different versions of the same
SDK), keep your base ``pyproject.toml`` dependencies minimal and add an inline
``# /// brainset-pipeline`` block (``python-version``, ``dependencies``) to those
pipelines (see :ref:`declaring-dependencies`).

``brainsets prepare`` then builds a temporary ``uv`` environment and installs both
``torch_brain`` and your plugin in it, matching how they are installed locally
(same PyPI version, same git commit, same local wheel/sdist, or an editable install
of a local checkout). Users can always bypass this with ``--use-active-env``.

.. warning::

    Never put ``torch`` in your base ``pyproject.toml`` dependencies. Pipelines do not
    need it, and it makes installing your plugin needlessly heavy. Put it in an
    optional extra if your ``Dataset`` classes need it.


Exposing ``Dataset`` classes
----------------------------

``torch_brain`` itself does not depend on ``torch``, but ``torch_brain.datasets``
imports it. Importing ``my_plugin.pipelines`` (which the CLI does) also executes
``my_plugin/__init__.py``, so keep that file torch-free and export your datasets from
``my_plugin.datasets``, mirroring ``torch_brain``:

.. code-block:: python

    # my_plugin/datasets.py
    from pathlib import Path

    from torch_brain.datasets import Dataset, get_processed_dir


    class MyBrainset(Dataset):
        def __init__(self, root: str | None = None, **kwargs):
            if root is None:
                root = get_processed_dir()
            super().__init__(dataset_dir=Path(root) / "my_brainset", **kwargs)

Users then write ``from my_plugin.datasets import MyBrainset``.


Conventions
-----------

Follow the same conventions as built-in pipelines so that plugin brainsets work
with existing ``torch_brain`` tooling:

* Name each pipeline folder identically to its ``Pipeline.brainset_id`` attribute.
* Save processed recordings with :meth:`Data.save <torch_brain.data.Data.save>`.
* Name splits ``"train"``, ``"valid"`` and ``"test"``.
* Pick a ``brainset_id`` that is unlikely to collide with other brainsets. If it does,
  ``brainsets prepare`` prints a warning since both write to the same folder.

These public helpers are available for plugin authors:

* :func:`torch_brain.datasets.get_processed_dir` - the configured processed data
  directory (default ``root`` for datasets).
* :func:`torch_brain.utils.bids.parse_participants_tsv` - parse ``participants.tsv``
  from a path, bytes or buffer.
* :func:`torch_brain.utils.split.get_integer_hash_from_string` - deterministic
  integer hash, useful for reproducible split assignments.


Testing your plugin
-------------------

Install your plugin in editable mode and check that the CLI picks it up:

.. code-block:: console

    $ pip install -e .
    $ brainsets list
    ...
    my_ns (my_plugin 0.1.0, community plugin):
    - my_ns:my_brainset
    $ brainsets prepare my_ns:my_brainset --list
    $ brainsets prepare my_ns:my_brainset -s <manifest_index>

While iterating on a single pipeline, you can also run it directly with
``brainsets prepare path/to/my_brainset --local``.

Once your plugin is published, open a pull request to add it to
:doc:`community_plugins`.
