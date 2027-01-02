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

1. **List the recordings**, with the metadata that you need to find and describe each one.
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

Before writing a pipeline, run ``brainsets list`` to check if we already have one for your
dataset (see :doc:`using_existing_data`). For EEG and iEEG datasets on OpenNeuro,
:doc:`openneuro_pipeline` needs much less code.


The shape of a pipeline
-----------------------

To write a pipeline, create a directory with a ``pipeline.py`` file in it. In this file,
define a subclass of |BrainsetPipeline| named ``Pipeline``:

.. code-block:: python

    # /// brainset-pipeline
    # python-version = "3.11"
    # dependencies = ["mne==1.11.0"]
    # ///

    from argparse import ArgumentParser

    import pandas as pd

    from torch_brain.data import Data
    from torch_brain.pipeline import BrainsetPipeline

    parser = ArgumentParser()
    parser.add_argument("--reprocess", action="store_true")


    class Pipeline(BrainsetPipeline):
        brainset_id = "my_brainset"  # names the output directory
        parser = parser

        @classmethod
        def get_manifest(cls, raw_dir, args):
            # Runs once. List the recordings, one per row.
            return pd.DataFrame(
                {"url": ["https://...", "https://..."]},
                index=["recording_1", "recording_2"],
            )

        def download(self, manifest_item):
            # Runs for each recording. Save its files in self.raw_dir.
            recording_id = manifest_item.Index
            path = self.raw_dir / f"{recording_id}.edf"
            ...
            return recording_id, path

        def process(self, download_output):
            # Runs for each recording, with what download returned.
            recording_id, path = download_output
            output_path = self.processed_dir / f"{recording_id}.h5"
            if output_path.exists() and not self.args.reprocess:
                return

            data = Data(...)
            data.save(output_path)

- |get_manifest| returns the manifest. Its index holds a unique string ID for each
  recording. You choose the columns: they hold what you need to find the raw files, such as
  a URL or a path, and any metadata that |process| needs, such as the subject. If a
  recording has several files, put them all in the same row.
- |download| receives one row of the manifest as a named tuple, so the ID is in
  ``manifest_item.Index`` and a ``url`` column is in ``manifest_item.url``. It fetches the
  files, and returns whatever |process| needs. If your files are already on your computer,
  put their paths in the manifest and return them here.
- |process| receives the output of |download|, builds the :obj:`Data` object and saves
  it. :doc:`../data/data_objects_intro` shows which objects to use for spikes, continuous
  signals, trials, etc.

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

The comment block at the top of ``pipeline.py`` lists the packages that your pipeline needs.
When it is there, ``brainsets`` runs the pipeline in a temporary environment with these
packages, so they never conflict with the ones you use for training. TorchBrain is always
included. ``python-version`` must be a single version, not a range.

While developing, you can pass ``--use-active-env`` to run in your current environment
instead.


Adding your own options
-----------------------

Any option that you add to ``parser`` can be passed to ``brainsets prepare``. Its value is
in ``args`` in |get_manifest|, and in ``self.args`` in |download| and |process|. Most of our
pipelines have two: ``--redownload`` and ``--reprocess``, to redo work even if the files
already exist.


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
