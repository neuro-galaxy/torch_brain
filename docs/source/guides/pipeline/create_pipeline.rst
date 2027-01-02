Writing a brainset pipeline
===========================

.. currentmodule:: torch_brain.data
.. |BrainsetPipeline| replace:: :class:`~torch_brain.pipeline.BrainsetPipeline`
.. |get_manifest| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.get_manifest`
.. |download| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.download`
.. |process| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.process`
.. role:: bold-code(literal)
    :class: fw-bold

In TorchBrain, each recording is one HDF5 file that holds a :obj:`Data` object. We call a
collection of these recordings a *brainset*, and the code that creates it from a raw
dataset a *brainset pipeline*. This guide explains how these pipelines are written, and how
they run.

Datasets come in many formats, but preparing one usually comes down to three steps:

1. **List the recordings** in the dataset, and where to find their raw files.
2. **Download** the raw files for each recording.
3. **Process** these files into a :obj:`Data` object, and save it.

A brainset pipeline is written as a class with one method for each of these steps:
|get_manifest|, |download| and |process|. The ``brainsets`` command first calls
``get_manifest()``, which returns the *manifest*: a list of work items, typically one for each
recording. It then splits these items across parallel worker processes. For each item, a
worker calls ``download()``, then passes its output to ``process()``.

.. figure:: static/pipeline_flow.svg
    :width: 100%
    :align: center
    :alt: get_manifest runs in the main process and splits into N recordings. Each recording runs download, then process, on one of the parallel workers.

    How the ``brainsets`` command runs the three methods of a pipeline.

Each pipeline has its own directory, with a ``pipeline.py`` file in it:

.. code-block:: text

    my_pipeline/
    ├── pipeline.py
    └── ...              # optional: data files, such as a list of recordings

``pipeline.py`` defines a subclass of |BrainsetPipeline|, which is always named ``Pipeline``.
Here is what one looks like, without the details of any particular dataset:

.. code-block:: python

    import pandas as pd

    from torch_brain.data import Data
    from torch_brain.pipeline import BrainsetPipeline


    class Pipeline(BrainsetPipeline):
        brainset_id = "my_brainset"  # names the output directory

        @classmethod
        def get_manifest(cls, raw_dir, args):
            # One row for each recording. The columns are up to you, and usually
            # say where to find the raw files.
            recordings = [
                {"id": "recording_1", "url": "https://..."},
                {"id": "recording_2", "url": "https://..."},
            ]
            # The index must hold a unique string ID for each recording.
            return pd.DataFrame(recordings).set_index("id")

        def download(self, manifest_item):
            # manifest_item is one row of the manifest.
            recording_id = manifest_item.Index
            url = manifest_item.url

            path = self.raw_dir / recording_id
            ...  # download the url to this path

            # Return anything that process() needs, usually the paths of the files.
            return recording_id, path

        def process(self, download_output):
            # download_output is what download() returned.
            recording_id, path = download_output

            data = Data(...)  # build it from the raw files
            data.save(self.processed_dir / f"{recording_id}.h5")

:bold-code:`get_manifest()` fetches information about the dataset, and returns the manifest.
The manifest contains all the work that can be done in parallel, usually one item for each
recording. It is represented as a ``pandas.DataFrame``, with one row for each item. The index
must hold a unique string ID for each row. The columns are up to you, and usually say where to
find the raw files.

:bold-code:`download()` receives one row of the manifest, with the ID in
``manifest_item.Index``. It can return anything that ``process()`` needs, usually the paths
of the downloaded files.

:bold-code:`process()` receives what ``download()`` returned. It builds the :obj:`Data`
object, and saves it in ``self.processed_dir``. What goes in this object depends on the
dataset. :doc:`../data/data_objects_intro` explains the objects for spikes, continuous
signals, trials, etc.


Running a pipeline
------------------

Pipelines run with the ``brainsets prepare`` command. By default, it takes the name of a
pipeline included in TorchBrain, as explained in :doc:`using_existing_data`. With
``--local``, it takes the path to a pipeline directory instead, which is how you run your
own:

.. code-block:: shell

    brainsets prepare ./my_pipeline --local

This runs the pipeline on all the recordings. The files are saved in the directories set with
``brainsets config set``, or passed with ``--raw-dir`` and ``--processed-dir``.

Other options control what runs. The first two are useful while developing a pipeline:

.. code-block:: shell

    # Print the manifest, without processing anything
    brainsets prepare ./my_pipeline --local --list

    # Run a single recording, using its ID in the manifest
    brainsets prepare ./my_pipeline --local -s recording_1

    # Run all recordings, with 8 parallel workers
    brainsets prepare ./my_pipeline --local --cores 8

The :doc:`CLI reference </cli/commands>` lists all the options.


Dependencies and isolated environments
--------------------------------------

Different datasets need different packages to read their files. A pipeline lists the ones it
needs in a comment block at the top of ``pipeline.py``:

.. code-block:: python

    # /// brainset-pipeline
    # python-version = "3.11"
    # dependencies = ["mne==1.11.0"]
    # ///

``brainsets`` then runs the pipeline in a temporary environment with these packages, so they
never conflict with the ones you use for training. TorchBrain is always included.
``python-version`` must be a single version, not a range.

With ``--use-active-env``, the pipeline runs in your current environment instead. This is
useful while developing.


Custom options
--------------

A pipeline can add its own options to ``brainsets prepare``, with the ``parser`` attribute.
For example, this one skips the recordings that are already processed, unless
``--reprocess`` is passed:

.. code-block:: python

    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--reprocess", action="store_true")


    class Pipeline(BrainsetPipeline):
        parser = parser
        ...

        def process(self, download_output):
            recording_id, path = download_output
            output_path = self.processed_dir / f"{recording_id}.h5"
            if output_path.exists() and not self.args.reprocess:
                return
            ...

The values are in ``args`` in ``get_manifest()``, and in ``self.args`` in ``download()`` and
``process()``. Most of our pipelines have ``--reprocess``, and a similar ``--redownload``.


Parallel runs
-------------

The number of workers is set with ``--cores``, and is 4 by default. Each worker is a separate
process, which has two consequences:

- Recordings can finish in any order, so one cannot depend on the output of another.
- Each worker imports ``pipeline.py`` again. Anything that ``download()`` and ``process()``
  need from ``get_manifest()`` has to be in the manifest. Global variables and class
  attributes that are set in ``get_manifest()`` do not reach the workers.

While a pipeline runs, the terminal shows the status of each recording. A pipeline can set
this status with ``self.update_status("Loading")``. If a recording fails, the others keep
going, and its error is saved in ``pipeline_logs/<recording_id>.err`` in the output
directory.


Examples to start from
----------------------

Here are two complete pipelines, which are simplified versions of ones that we include:

.. dropdown:: Spikes: monkeys reaching to targets (DANDI, NWB files)

    .. literalinclude:: examples/spikes/pipeline.py

.. dropdown:: EEG: people sleeping through the night (PhysioNet, EDF files)

    .. literalinclude:: examples/eeg/pipeline.py

All the pipelines included in TorchBrain are in
`brainsets-pipelines <https://github.com/neuro-galaxy/torch_brain/tree/main/torch_brain/pipeline/brainsets-pipelines>`__.
The one that is closest to your dataset is a good base for your own pipeline. If your dataset
is public, we welcome a pull request that adds its pipeline there!
