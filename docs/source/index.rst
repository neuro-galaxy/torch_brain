TorchBrain documentation
========================

.. role:: tb-venue

**TorchBrain** is a library for writing training pipelines and deep learning models
focused on neural data.

Its goal is to provide `PyTorch <https://pytorch.org>`_-compatible interfaces
like :ref:`Dataset <datasets_ref>`, :ref:`Samplers <samplers_ref>`,
:ref:`nn.Modules <nn_ref>`, and more to help you write your very own models and
training scripts.
To achieve efficient training, TorchBrain defines its own light-weight
:ref:`data format <data_guide>`.
It stores neural recordings temporally and is optimized for lazily loading
arbitrary time-slices.
Finally, TorchBrain also provides :ref:`a collection of tools <brainsets_guide>`
to pre-process existing datasets into this data format.

.. div:: tb-built-with

    .. div:: tb-built-with-head

        **Built with TorchBrain**

        :doc:`View all projects <projects>`

    .. div:: tb-timeline

        .. div:: tb-year

            2023

            | `POYO <https://poyo-brain.github.io>`__
            | :tb-venue:`NeurIPS`

        .. div:: tb-year

            2025

            | `POYO+ <https://poyo-plus.github.io>`__
            | :tb-venue:`ICLR`

            | `NuCLR <https://nerdslab.github.io/nuclr>`__
            | :tb-venue:`NeurIPS`

            | `POSSM <https://possm-brain.github.io>`__
            | :tb-venue:`NeurIPS`

        .. div:: tb-year

            2026

            | `BeeMO <https://nerdslab.github.io/beemo>`__
            | :tb-venue:`NeurIPS`

            | `MOJO <https://mojo-brain.github.io>`__
            | :tb-venue:`NeurIPS`

        .. div:: tb-year

            2027

            | `BrainWideBench <https://brainbench-org.github.io/ibl-bwb-project/>`__
            | :tb-venue:`ICLR`

        .. div:: tb-year tb-next

            Next

            | :ref:`+ Add yours <add_your_project>`

If you encounter any bugs or have feature requests, please submit them to our
`GitHub Issues page <https://github.com/neuro-galaxy/torch_brain/issues>`_.

.. image:: https://img.shields.io/pypi/v/torch_brain?color=blue&logo=pypi&logoColor=white
    :target: https://pypi.org/project/torch_brain/
    :alt: PyPI Package

.. image:: https://img.shields.io/badge/GitHub-Repository-black?logo=github&logoColor=white
    :target: https://github.com/neuro-galaxy/torch_brain
    :alt: GitHub Repository

.. image:: https://img.shields.io/discord/1338561153089146962?color=3CB371&label=Discord&logo=discord&logoColor=white
    :target: https://discord.gg/kQNKA6B8ZC
    :alt: Discord


.. note::
    We have merged ``temporaldata`` and ``brainsets`` into ``torch_brain``.
    If you are migrating from v0.1.x, please see this
    `migration guide <https://github.com/neuro-galaxy/torch_brain/blob/main/howto/MIGRATE_TO_v0.2.md>`_.


----

.. toctree::
    :maxdepth: 3

    installation
    guides/index

.. toctree::
    :maxdepth: 1

    cli/commands

.. toctree::
    :maxdepth: 2

    generated/api/index
