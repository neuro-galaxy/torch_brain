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

    brainsets config COMMAND [ARGS]

**Commands**

.. rst-class:: cli-option

`brainsets config set`_

    Set raw and processed data directories.

.. rst-class:: cli-option

`brainsets config show`_

    Show previously set raw and processed data directories.


brainsets config set
~~~~~~~~~~~~~~~~~~~~

Set raw and processed data directories. You will be prompted for any missing paths.

**Usage**

.. code:: shell

    brainsets config set [OPTIONS]

**Options**

.. rst-class:: cli-option

``--data-dir`` *path*

    Main data directory. Raw data is stored in ``<path>/raw``, and processed
    brainsets in ``<path>/processed``. Cannot be combined with ``--raw-dir`` or
    ``--processed-dir``.

.. rst-class:: cli-option

``--raw-dir`` *path*

    Path for storing raw data.

.. rst-class:: cli-option

``--processed-dir`` *path*

    Path for storing processed brainsets.


brainsets config show
~~~~~~~~~~~~~~~~~~~~~

Show previously set raw and processed data directories.

**Usage**

.. code:: shell

    brainsets config show



brainsets list
--------------

List all pipelines provided by the installed package.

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

    Name of the brainset to prepare (see ``brainsets list``). When used with ``--local``,
    this should be the path to a local pipeline directory.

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

    Prepare a brainset from a local pipeline directory instead of the built-in registry.

.. rst-class:: cli-option

``--download-only``

    Only download raw data, skip processing.

.. rst-class:: cli-option

``--use-active-env``

    Developer flag. Do not create an isolated environment for the pipeline.

.. rst-class:: cli-option

``-v``, ``--verbose``

    Print debugging information.

Any additional arguments are passed through to the pipeline.
