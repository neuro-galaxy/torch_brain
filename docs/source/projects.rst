:orphan:

Built with TorchBrain
=====================

Models and benchmarks that use TorchBrain, including ``brainsets`` and
``temporaldata``, which are now part of it. An asterisk (\*) marks equal contribution.

.. Entries are sorted from oldest to newest within each section.

.. role:: tb-by
.. role:: tb-chip
.. role:: tb-data
.. role:: tb-neurips
.. role:: tb-iclr
.. role:: tb-arxiv

Models
------

Decoders and foundation models.

.. list-table::
    :header-rows: 1
    :widths: 62 13 25
    :class: tb-projects

    * - Project
      - Data
      - Uses
    * - | `POYO <https://arxiv.org/abs/2310.16046>`__ :tb-neurips:`NeurIPS 2023` `code <https://github.com/nerdslab/poyo>`__
        | One decoder across many sessions and animals :tb-by:`Azabou et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`models` :tb-chip:`samplers` :tb-chip:`transforms`
    * - | `POYO+ <https://poyo-plus.github.io>`__ :tb-iclr:`ICLR 2025` `code <https://github.com/nerdslab/poyo_plus>`__
        | Multi-task decoding across cell types and brain regions :tb-by:`Azabou*, Pan* et al.`
      - :tb-data:`Calcium`
      - :tb-chip:`models` :tb-chip:`batching` :tb-chip:`brainsets`
    * - | `NuCLR <https://arxiv.org/abs/2512.01199>`__ :tb-neurips:`NeurIPS 2025` `code <https://github.com/nerdslab/nuclr>`__
        | Self-supervised neuron identity from population context :tb-by:`Arora et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`samplers` :tb-chip:`data` :tb-chip:`pipeline`
    * - | `POSSM <https://arxiv.org/abs/2506.05320>`__ :tb-neurips:`NeurIPS 2025`
        | Hybrid state-space model for real-time decoding :tb-by:`Ryoo*, Krishna*, Mao* et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`torch_brain`
    * - | `Self-supervised iEEG model <https://openreview.net/forum?id=CdP8Y4K4fz>`__ :tb-neurips:`BrainBodyFM @ NeurIPS 2025`
        | Masked-channel pretraining across participants :tb-by:`Mahato et al.`
      - :tb-data:`iEEG`
      - :tb-chip:`POYO+`
    * - | `BEEMO <https://arxiv.org/abs/2611.08263>`__ :tb-neurips:`NeurIPS 2026` `code <https://github.com/nerdslab/beemo>`__
        | Decoupled behavioral pretraining for motor decoding :tb-by:`Lachi et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`datasets` :tb-chip:`samplers` :tb-chip:`nn`
    * - | `MOJO <https://arxiv.org/abs/2607.14086>`__ :tb-neurips:`NeurIPS 2026`
        | Self-supervised training on unlabelled neural data :tb-by:`Mao*, Krishna* et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`POYO` :tb-chip:`POSSM`

Benchmarks
----------

Standardized comparisons across datasets.

.. list-table::
    :header-rows: 1
    :widths: 62 13 25
    :class: tb-projects

    * - Project
      - Data
      - Uses
    * - | `iMINDBench <https://arxiv.org/abs/2609.18104>`__ :tb-arxiv:`arXiv 2026`
        | Multi-institution iEEG decoding benchmark :tb-by:`Chau et al.`
      - :tb-data:`iEEG`
      - :tb-chip:`brainsets (planned)`
    * - | `BrainWideBench <https://arxiv.org/abs/2609.22064>`__ :tb-iclr:`ICLR 2027`
        | Pretraining and transfer across animals and regions :tb-by:`Andre*, Mahato* et al.`
      - :tb-data:`Spikes`
      - :tb-chip:`data` :tb-chip:`samplers`

.. _add_your_project:

Add your project
----------------

Using TorchBrain in your work? Open a pull request adding a row to this page, or tell us
on `Discord <https://discord.gg/kQNKA6B8ZC>`__.
