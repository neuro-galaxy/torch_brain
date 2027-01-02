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

The `brainsets-pipelines <https://github.com/neuro-galaxy/torch_brain/tree/main/torch_brain/pipeline/brainsets-pipelines>`__
directory has all the pipelines included in TorchBrain. It is a good source of starter code
for your own.


Running a pipeline
------------------

Pipelines run with the ``brainsets prepare`` command. By default, it takes the name of a
pipeline included in TorchBrain. With ``--local``, it takes the path to a pipeline directory
instead, which is how you run your own:

.. code-block:: shell

    brainsets prepare ./my_pipeline --local

Other useful options while developing the pipeline:

.. code-block:: shell

    # Print the manifest, without processing anything
    brainsets prepare ./my_pipeline --local --list

    # Run a single recording, using its ID in the manifest
    brainsets prepare ./my_pipeline --local -s recording_1

    # Run all recordings, with 8 parallel workers
    brainsets prepare ./my_pipeline --local --cores 8

See also:

- :doc:`using_existing_data`
- :doc:`/cli/commands`


More features
-------------

Dependencies and isolated environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Different datasets need different packages to read their files. ``brainsets`` can run each
pipeline in a temporary, isolated environment with its own packages, so that they don't
conflict with the ones in your research environment. To use this, add a comment block like
this one at the top of ``pipeline.py``:

.. code-block:: python

    # /// brainset-pipeline
    # python-version = "3.11"
    # dependencies = ["mne==1.11.0"]
    # ///

**Notes:**

- This format is similar to `PEP 723 <https://peps.python.org/pep-0723/>`__, the standard for
  listing the dependencies of a Python script.
- TorchBrain is always included, so you don't need to list it.
- ``python-version`` must be a single version, not a range.

Custom options
~~~~~~~~~~~~~~

A pipeline can have its own command-line options, for example to set the cutoff frequency of a
filter, or to redo the recordings that are already processed. To use this, define an
``ArgumentParser``, and set it as the ``parser`` of your class:

.. code-block:: python

    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--lowpass", type=float, default=100.0, help="Cutoff in Hz")
    parser.add_argument("--reprocess", action="store_true")


    class Pipeline(BrainsetPipeline):
        parser = parser
        ...

        def process(self, download_output):
            recording_id, path = download_output
            output_path = self.processed_dir / f"{recording_id}.h5"

            # Skip the recording if it is already processed
            if output_path.exists() and not self.args.reprocess:
                return

            signal = ...  # read it from the raw files
            signal = lowpass_filter(signal, cutoff=self.args.lowpass)
            ...

The options can then be passed to ``brainsets prepare``:

.. code-block:: shell

    brainsets prepare ./my_pipeline --local --lowpass 40 --reprocess

**Notes:**

- ``download()`` and ``process()`` read the options from ``self.args``. ``get_manifest()``
  receives them as ``args``.
- Most pipelines included in TorchBrain have ``--reprocess``, and ``--redownload`` to download
  the raw files again.
