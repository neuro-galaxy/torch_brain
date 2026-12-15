CLI Reference
=============


brainsets
---------

Command line interface for downloading and processing neural data with brainsets.

**Usage**

.. code:: shell

    brainsets [OPTIONS] [COMMAND] [ARGS]

**Commands**

.. rst-class:: cli-option

`brainsets config`_

    Manage brainsets configuration.

.. rst-class:: cli-option

`brainsets list`_

    List available brainsets.

.. rst-class:: cli-option

`brainsets prepare`_

    Download and process a single brainset.

**Options**

.. rst-class:: cli-option

``--install-completion``

    Install shell tab-completion for the ``brainsets`` command.


.. _cli_ref-brainsets-config:

brainsets config
----------------

Manage brainsets configuration.

**Usage**

.. code:: shell

    brainsets config [OPTIONS] COMMAND [ARGS]

**Commands**

.. rst-class:: cli-option

``brainsets config set [OPTIONS]``

    Set raw and processed data directories.

.. rst-class:: cli-option

``brainsets config show``

    Show previously set raw and processed data directories.

**Options**

.. rst-class:: cli-option

``--raw-dir`` *path*

    Path for storing raw data.

.. rst-class:: cli-option

``--processed-dir`` *path*

    Path for storing processed brainsets.

If no options are provided, you will be prompted to enter the paths interactively.



brainsets list
--------------

List available brainsets, grouped by source: built-in brainsets first, then one
group per installed :doc:`plugin </guides/pipeline/plugins>`. Plugins that could not
be loaded are listed at the bottom with the reason.

**Usage**

.. code:: shell

    brainsets list



brainsets prepare
-----------------

Download and process a single brainset.

.. code:: shell

    brainsets prepare [OPTIONS] BRAINSET

**Arguments**

.. rst-class:: cli-option

``BRAINSET``

    Name of the brainset to prepare (see ``brainsets list``). Built-in brainsets are
    addressed by their bare name (or ``torch_brain:<brainset_id>``), plugin brainsets
    by ``<namespace>:<brainset_id>`` (e.g. ``my_ns:my_brainset``).
    When used with ``--local``, this should be the path to a local pipeline directory.

**Options**

.. rst-class:: cli-option

``-c``, ``--cores`` *number*

    Number of parallel jobs. Default: 4.

.. rst-class:: cli-option

``--raw-dir`` *path*

    Path for storing raw data. Overrides config.

.. rst-class:: cli-option

``--processed-dir`` *path*

    Path for storing processed brainset. Overrides config.

.. rst-class:: cli-option

``--list``

    Print the manifest for the brainset and exit.

.. rst-class:: cli-option

``-s``, ``--single`` *manifest index id*

    Prepare a single item from the manifest if provided.

.. rst-class:: cli-option

``--local``

    Prepare a brainset from a local pipeline directory instead of an installed one.

.. rst-class:: cli-option

``--download-only``

    Only download raw data, skip processing.

.. rst-class:: cli-option

``--use-active-env``

    Run the pipeline in the current Python environment instead of an isolated ``uv``
    environment, even if it has an inline metadata block. Useful offline (e.g. on HPC
    clusters) when the dependencies are already installed. Pipelines without an inline
    metadata block always run in the current environment.

.. rst-class:: cli-option

``-v``, ``--verbose``

    Print debugging information.

Any additional arguments are passed through to the pipeline.
