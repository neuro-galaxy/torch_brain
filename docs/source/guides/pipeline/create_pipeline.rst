Writing a preprocessing pipeline
================================

.. currentmodule:: torch_brain.data

What is Brainsets?
------------------

Brainsets is TorchBrain's toolkit for preprocessing neural recordings.
A *brainset* is a collection of recordings in
:ref:`TorchBrain's data format <data_guide>`. A *pipeline* describes where
to find the raw files and how to turn them into a brainset. The
``brainsets`` command runs the pipeline.

Typically, each recording becomes one HDF5 file containing a :class:`Data`
object. You choose the fields that matter for your research. For example, a
recording might contain spike times and hand position, or EEG, EMG and sleep
stages. Once those fields share a time axis, you can load a window of all of
them together with ``data.slice(start, end)``. You can change the window size
later without preprocessing the recording again.

Run ``brainsets list`` to see whether TorchBrain already includes a pipeline
for your dataset. If it does, see :doc:`using_existing_data`. Otherwise,
this guide shows how to write and test your own.

What can you process independently?
-----------------------------------

Start by picking one recording and identifying all the files you need to
interpret it. For example, if the signal is in one file and the annotations
are in another, you'll want to process the pair together.

Each independent job gets one row in a table called the **manifest**.
To write a pipeline, subclass :class:`~torch_brain.pipeline.BrainsetPipeline`
and implement three methods.

1. ``get_manifest(cls, raw_dir, args)`` runs once and returns a pandas
   DataFrame. Give each row a unique, stable string ID as its index. The
   columns can hold paths, URLs, subject IDs or anything else you need.
2. ``download(self, manifest_item)`` receives one row. Fetch any missing
   files into ``self.raw_dir``, or just return their paths if they're local.
3. ``process(self, download_output)`` receives exactly what ``download``
   returned. Build the :class:`Data` object and save it in
   ``self.processed_dir``.

The runner loops over the rows for you.

A small local pipeline
----------------------

Let's try this with two recordings. Each text file contains event times in
seconds, one per line. After :doc:`installing TorchBrain </installation>`,
create the files in an empty directory.

.. code-block:: shell

    mkdir -p my_events raw/my_events
    printf '0.2\n0.5\n1.3\n' > raw/my_events/run_01.txt
    printf '0.1\n0.7\n1.8\n' > raw/my_events/run_02.txt

Save the following as ``my_events/pipeline.py``. The runner looks for a class
named ``Pipeline`` in this file. Choose a unique ``brainset_id`` for your
dataset. The runner appends it to both the raw and processed directory paths.

.. code-block:: python

    import numpy as np
    import pandas as pd

    from torch_brain.data import Data, IrregularTimeSeries, SessionDescription
    from torch_brain.pipeline import BrainsetPipeline


    class Pipeline(BrainsetPipeline):
        brainset_id = "my_events"

        @classmethod
        def get_manifest(cls, raw_dir, args):
            paths = sorted(raw_dir.glob("*.txt"))
            return pd.DataFrame({"path": paths}, index=[p.stem for p in paths])

        def download(self, manifest_item):
            return manifest_item.path

        def process(self, path):
            times = np.loadtxt(path, ndmin=1)
            data = Data(
                session=SessionDescription(id=path.stem),
                events=IrregularTimeSeries(timestamps=times),
            )
            data.save(self.processed_dir / f"{path.stem}.h5")

Check one recording
-------------------

Pass the directory containing ``pipeline.py`` with ``--local``. We'll specify
both data directories explicitly so you can try this without changing your
:doc:`CLI configuration <using_existing_data>`.

.. code-block:: shell

    brainsets prepare ./my_events --local \
        --raw-dir ./raw --processed-dir ./processed --list

You should see two rows indexed by ``run_01`` and ``run_02``. Pick one ID
with ``-s`` to run that row directly and see any errors in your terminal.

.. code-block:: shell

    brainsets prepare ./my_events --local \
        --raw-dir ./raw --processed-dir ./processed -s run_01

Load the result in Python. Only the first two events should fall in the
first second.

.. code-block:: pycon

    >>> from torch_brain.data import Data
    >>> data = Data.load("processed/my_events/run_01.h5", lazy=False)
    >>> data.session.id
    'run_01'
    >>> data.slice(0.0, 1.0).events.timestamps
    array([0.2, 0.5])

For your own data, pick a window around a known event and compare it with
the raw recording. Check that the right channels or units are present and
that the event lines up with the signal. See :doc:`../data/io` for how to
inspect a large recording without loading it all into memory.

Running the full manifest in parallel
-------------------------------------

Omit ``-s`` to run all rows. Here we use two workers, one per recording.

.. code-block:: shell

    brainsets prepare ./my_events --local \
        --raw-dir ./raw --processed-dir ./processed --cores 2

The runner distributes rows across local worker processes (four by default).
Each worker imports ``pipeline.py`` independently, so put any information
it needs from ``get_manifest`` in the manifest itself. For each row, the
same worker runs ``download`` and then ``process``.

Other rows can run at the same time and finish in any order.
Give each row distinct output paths and avoid relying on a previous row
to create a file. This example overwrites ``run_01.h5`` on the second run.
For expensive jobs, consider reusing completed downloads and outputs.

Use ``self.update_status("Reading signals")`` to report progress. If a row
fails, check the ``pipeline_logs`` directory under ``self.processed_dir``.
For example, ``processed/my_events/pipeline_logs/run_02.err`` contains
the traceback if ``run_02`` fails. Rerun that ID with ``-s`` to debug it.

Adapting the pipeline to your dataset
-------------------------------------

**Finding the files.** In ``get_manifest``, you might query a data archive
or read a session table. Give each file in a pair its own column, such
as ``signal_url`` and ``annotations_url``. Then ``download`` can fetch both
files and return a pair of paths that you unpack in ``process``. Use
``--download-only`` to test retrieval on its own.

If you need custom options such as ``--redownload``, set the ``parser``
class attribute to an ``argparse.ArgumentParser`` with those options.
The runner passes the parsed arguments to ``get_manifest`` as ``args``
and makes them available in ``download`` and ``process`` as ``self.args``.

**Choosing what to save.** Think about what you want to access together
when you slice a recording. You can combine any of these objects in a
single :class:`Data` object.

.. list-table::
    :header-rows: 1

    * - What you have
      - What to store
    * - EEG, EMG or other regularly sampled signals
      - A :class:`RegularTimeSeries` for signals sampled together
    * - Spikes, stimulus onsets or irregular measurements
      - An :class:`IrregularTimeSeries` with explicit timestamps
    * - Trials, sleep stages or periods with artifacts
      - An :class:`Interval` with start and end times
    * - Channel names, electrode locations or unit IDs
      - An :class:`ArrayDict` with one row per channel or unit

Use seconds relative to the same origin for all time-dependent fields.
Signals can keep their original sampling rates. If a device stopped
recording, use its :doc:`domain <../data/domain>` to distinguish missing
data from a period with no events. See :doc:`../data/data_objects_intro`
for examples of constructing and slicing these objects.

**Describing the recording.** Use :class:`BrainsetDescription` to record
the source, its version (``origin_version``) and the version of your
preprocessing (``derived_version``). Alongside :class:`SessionDescription`,
you can include :class:`SubjectDescription` and :class:`DeviceDescription`.
If the dataset defines training, validation and test periods, you can save
them as ``train_domain``, ``valid_domain`` and ``test_domain`` intervals for
:ref:`sampling <sampling_guide>`.

.. _declaring-dependencies:

Running in an isolated environment
----------------------------------

The example above runs in your active Python environment. If your raw
files need a particular reader, put a metadata block like this at the
top of ``pipeline.py``.

.. code-block:: python

    # /// brainset-pipeline
    # python-version = "3.11"
    # dependencies = ["mne==1.11.0"]
    # ///

When this block is present, ``brainsets prepare`` uses ``uv`` to run the
pipeline in an isolated environment. Two pipelines can then use different
versions of the same reader without changing your training environment.
The CLI adds ``torch_brain`` automatically. Specify a single Python version
and pin the packages you depend on for reproducible runs.

During development, ``--use-active-env`` skips isolation. You'll need the
dependencies installed locally. Test once without this flag to catch any
missing dependencies.

Examples from real datasets
---------------------------

* The `Perich & Miller pipeline <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/perich_miller_population_2018/pipeline.py>`__
  pairs spike times with cursor movements and trials from NWB files.
* The `Sleep-EDF pipeline <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/kemp_sleep_edf_2013/pipeline.py>`__
  pairs each recording with its sleep stage annotations.
* For EEG or iEEG on OpenNeuro, :doc:`openneuro_pipeline` shows how to
  reuse a pipeline that already handles discovery and download.
