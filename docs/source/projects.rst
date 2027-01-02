:orphan:

Built with TorchBrain
=====================

Models and benchmarks that use TorchBrain, including ``brainsets`` and
``temporaldata``, which are now part of it. An asterisk (\*) marks equal contribution.

.. Entries are grouped by year, from oldest to newest.

.. role:: tb-by
.. role:: tb-venue

Models
------

Decoders and foundation models.

.. div:: tb-projects

    .. div:: tb-projects-year

        2023

        | `POYO <https://poyo-brain.github.io>`__ :tb-venue:`NeurIPS` `code <https://github.com/nerdslab/poyo>`__
        | One decoder across many sessions and animals :tb-by:`Azabou et al. · Spikes`

    .. div:: tb-projects-year

        2025

        | `POYO+ <https://poyo-plus.github.io>`__ :tb-venue:`ICLR` `code <https://github.com/nerdslab/poyo_plus>`__
        | Multi-task decoding across cell types and brain regions :tb-by:`Azabou*, Pan* et al. · Calcium`

        | `NuCLR <https://nerdslab.github.io/nuclr>`__ :tb-venue:`NeurIPS` `code <https://github.com/nerdslab/nuclr>`__
        | Self-supervised neuron identity from population context :tb-by:`Arora et al. · Spikes, Calcium`

        | `POSSM <https://possm-brain.github.io>`__ :tb-venue:`NeurIPS` `code <https://github.com/neuro-galaxy/torch_brain/tree/possm>`__
        | Hybrid state-space model for real-time decoding :tb-by:`Ryoo*, Krishna*, Mao* et al. · Spikes`

        | `Charmander <https://openreview.net/forum?id=CdP8Y4K4fz>`__ :tb-venue:`BrainBodyFM @ NeurIPS`
        | Masked-channel pretraining across participants :tb-by:`Mahato*, Xiao* et al. · iEEG`

        | `SCaPOYO <https://openreview.net/forum?id=bM3ZR0MK0f>`__ :tb-venue:`BrainBodyFM @ NeurIPS`
        | Joint pretraining on electrophysiology and calcium imaging :tb-by:`Knight et al. · Spikes, Calcium`

    .. div:: tb-projects-year

        2026

        | `BeeMO <https://nerdslab.github.io/beemo>`__ :tb-venue:`NeurIPS` `code <https://github.com/nerdslab/beemo>`__
        | Decoupled behavioral pretraining for motor decoding :tb-by:`Lachi et al. · Spikes`

        | `MOJO <https://mojo-brain.github.io>`__ :tb-venue:`NeurIPS` `code <https://github.com/mojo-brain/MOJO>`__
        | Self-supervised training on unlabelled neural data :tb-by:`Mao*, Krishna* et al. · Spikes`

        | `iCLR <https://openreview.net/forum?id=SbI1QXoDoK>`__ :tb-venue:`ML4H` `code <https://github.com/nerdslab/iCLR>`__
        | Population-aware channel embeddings across patients :tb-by:`Balaji*, Mahato* et al. · iEEG`

Benchmarks
----------

Standardized comparisons across datasets.

.. div:: tb-projects

    .. div:: tb-projects-year

        2026

        | `iMINDBench <https://imindbench.github.io>`__ :tb-venue:`BrainBodyFM @ NeurIPS` `code <https://github.com/imindbench/iMINDBench>`__
        | Multi-institution iEEG decoding benchmark :tb-by:`Chau et al. · iEEG`

    .. div:: tb-projects-year

        2027

        | `BrainWideBench <https://brainbench-org.github.io/ibl-bwb-project/>`__ :tb-venue:`ICLR` `code <https://github.com/brainbench-org/ibl-bwb>`__
        | Pretraining and transfer across animals and regions :tb-by:`Andre*, Mahato* et al. · Spikes`

.. _add_your_project:

Add your project
----------------

Using TorchBrain in your work? Open a pull request adding it to this page, or tell us
on `Discord <https://discord.gg/kQNKA6B8ZC>`__.
