Community Plugins
=================

Community plugins are independently maintained packages that add brainsets to the
``brainsets`` CLI. Once installed, their brainsets appear in ``brainsets list`` and
are prepared with ``brainsets prepare <namespace>:<brainset_id>``.

.. list-table::
    :header-rows: 1
    :widths: 20 12 20 48

    * - Plugin
      - Namespace
      - Modalities
      - Install
    * - `openneuro_brainsets <https://github.com/milosobral/openneuro_brainsets>`__
      - ``openneuro``
      - EEG, iEEG
      - ``pip install git+https://github.com/milosobral/openneuro_brainsets``

.. note::

    Community plugins are third-party software. They are not reviewed, tested or
    maintained by the ``torch_brain`` team; check a plugin's source and license before
    installing it, and report issues to its maintainers.

To list your own plugin, follow :doc:`plugins` and open a pull request adding a row
to this page.
