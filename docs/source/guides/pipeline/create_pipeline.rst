Writing a brainset pipeline
===========================

.. currentmodule:: torch_brain.data
.. |BrainsetPipeline| replace:: :class:`~torch_brain.pipeline.BrainsetPipeline`
.. |get_manifest| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.get_manifest`
.. |download| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.download`
.. |process| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.process`

In TorchBrain, each recording is one HDF5 file that holds a :obj:`Data` object. We call a
collection of these recordings a *brainset*, and the code that creates it from a raw
dataset a *brainset pipeline*. In this guide, you will learn how to write a pipeline for
your own dataset.

Datasets come in many formats, but preparing one usually comes down to three steps:

1. **List the recordings** in the dataset, and where to find their raw files.
2. **Download** the raw files for each recording.
3. **Process** these files into a :obj:`Data` object, and save it.

A brainset pipeline is written as a class with one method for each of these steps:
|get_manifest|, |download| and |process|. The ``brainsets`` command first calls
|get_manifest|, which returns the *manifest*: a list of work items, typically one for each
recording. It then splits these items across parallel worker processes. For each item, a
worker calls |download|, then passes its output to |process|. The manifest itself is a
:obj:`pandas.DataFrame`, with one row for each item.

.. figure:: static/pipeline_flow.svg
    :width: 100%
    :align: center
    :alt: get_manifest runs in the main process and splits into N recordings. Each recording runs download, then process, on one of the parallel workers.

    How the ``brainsets`` command runs the three methods of a pipeline.


The pipeline in code
--------------------

Here is how the diagram looks in code. Create a directory, for example ``my_pipeline``, with
a ``pipeline.py`` file in it. In this file, define a subclass of |BrainsetPipeline| named
``Pipeline``:

.. code-block:: python

    import pandas as pd

    from torch_brain.data import Data
    from torch_brain.pipeline import BrainsetPipeline


    class Pipeline(BrainsetPipeline):
        brainset_id = "my_brainset"  # names the output directory

        @classmethod
        def get_manifest(cls, raw_dir, args):
            return pd.DataFrame(
                {"url": ["https://...", "https://..."]},
                index=["recording_1", "recording_2"],
            )

        def download(self, manifest_item):
            recording_id = manifest_item.Index
            path = self.raw_dir / recording_id
            # Download manifest_item.url to path
            ...
            return recording_id, path

        def process(self, download_output):
            recording_id, path = download_output
            # Read the raw file, and build a Data object
            data = Data(...)
            data.save(self.processed_dir / f"{recording_id}.h5")

- The index of the manifest holds a unique string ID for each recording. You choose the
  columns: they hold what you need to find the raw files, and any metadata that |process|
  needs, such as the subject. If a recording has several files, put them all in the same
  row.
- |download| receives one row of the manifest as a named tuple, and |process| receives
  whatever |download| returns. If your files are already on your computer, put their paths
  in the manifest and return them from |download|.
- To build the :obj:`Data` object, see :doc:`../data/data_objects_intro`. It shows which
  objects to use for spikes, continuous signals, trials, etc.

.. important::

    In |process|, all times must be in seconds and on the same clock. If an object has
    additional columns that hold times (e.g. the go cue of each trial), list them in its
    ``timekeys``. Otherwise, their values will be wrong after slicing, and there is no
    error.


Running it
----------

Start with one recording, and run the others once it looks right:

.. code-block:: shell

    # List the recordings
    brainsets prepare ./my_pipeline --local --list

    # Run a single recording
    brainsets prepare ./my_pipeline --local -s recording_1

    # Run all recordings, 8 at a time
    brainsets prepare ./my_pipeline --local --cores 8

``--local`` runs a pipeline from a directory, instead of one included in TorchBrain. The
files are saved in the directories that you set with ``brainsets config set``, or pass
with ``--raw-dir`` and ``--processed-dir``.


Dependencies and isolated environments
--------------------------------------

If your pipeline needs other packages, list them in a comment block at the top of
``pipeline.py``:

.. code-block:: python

    # /// brainset-pipeline
    # python-version = "3.11"
    # dependencies = ["mne==1.11.0"]
    # ///

``brainsets`` then runs the pipeline in a temporary environment with these packages, so they
never conflict with the ones you use for training. TorchBrain is always included.
``python-version`` must be a single version, not a range.

While developing, you can pass ``--use-active-env`` to run in your current environment
instead.


Adding your own options
-----------------------

To add options to ``brainsets prepare``, set ``parser`` on your class. For example, this
pipeline skips the recordings that are already processed, unless you pass ``--reprocess``:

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

The values are in ``args`` in |get_manifest|, and in ``self.args`` in |download| and
|process|. Most of our pipelines have ``--reprocess``, and a similar ``--redownload``.


Parallel runs
-------------

By default, there are 4 workers. Use ``--cores`` to change this. Since each one is a
separate process, there are two things to keep in mind:

- Recordings can finish in any order, so one should not depend on the output of another.
- Each worker imports ``pipeline.py`` again. If |get_manifest| computes something that
  |download| or |process| needs, put it in the manifest. Setting a global variable or a
  class attribute will not work.

Call ``self.update_status("Loading")`` to show what each recording is doing. If one fails,
the others keep going, and its error is saved in ``pipeline_logs/<recording_id>.err`` in the
output directory. Run it alone with ``-s`` to debug it.


Examples to start from
----------------------

Here are two complete pipelines, which are simplified versions of ones that we include:

.. dropdown:: Spikes: monkeys reaching to targets (DANDI, NWB files)

    .. literalinclude:: examples/spikes/pipeline.py

.. dropdown:: EEG: people sleeping through the night (PhysioNet, EDF files)

    .. literalinclude:: examples/eeg/pipeline.py

All the pipelines included in TorchBrain are in
`brainsets-pipelines <https://github.com/neuro-galaxy/torch_brain/tree/main/torch_brain/pipeline/brainsets-pipelines>`__.
Copy the one that is closest to your dataset and use it as a base for yours. If your
dataset is public, consider opening a pull request to add your pipeline there!
