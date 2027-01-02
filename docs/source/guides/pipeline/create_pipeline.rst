Writing a preprocessing pipeline
================================

.. currentmodule:: torch_brain.data
.. |BrainsetPipeline| replace:: :class:`~torch_brain.pipeline.BrainsetPipeline`
.. |get_manifest| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.get_manifest`
.. |download| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.download`
.. |process| replace:: :meth:`~torch_brain.pipeline.BrainsetPipeline.process`

Every dataset has its own layout. The neural activity might be in one file and
the behavior or sleep stages in another, each with its own format. Before training
a model, you want all of it in one place and on the same clock.

In TorchBrain, each recording becomes one HDF5 file that holds a :obj:`Data`
object. We call a collection of these recordings a *brainset*. A *pipeline* is the
code that downloads the raw files and turns them into a brainset.

In this guide, we will write a pipeline from scratch and check its output on one
real recording. Pick the example that is closest to your data:

- **Spikes:** monkeys reaching to targets, stored as NWB files on
  `DANDI <https://dandiarchive.org/dandiset/000688>`__.
- **EEG:** people sleeping through the night, stored as EDF files on
  `PhysioNet <https://www.physionet.org/content/sleep-edfx/1.0.0/>`__.

Selecting a tab switches every example on this page. The steps are the same for any
other modality, and :ref:`other_modalities` covers what changes for iEEG, calcium
imaging and fMRI.

.. tip::

    Run ``brainsets list`` first to check if we already have a pipeline for your
    dataset. If we do, see :doc:`using_existing_data`. If your dataset is EEG or iEEG
    on OpenNeuro, :doc:`openneuro_pipeline` needs much less code.


Step 1 - Create the pipeline
----------------------------

A pipeline is a directory with a ``pipeline.py`` file in it. Let's call ours
``my_pipeline``:

.. code-block:: text

    my_pipeline/
    ├── pipeline.py
    └── ...              # optional: helper modules, lists of sessions, etc.

``pipeline.py`` starts with the dependencies and the imports. Then it defines a
subclass of |BrainsetPipeline|, which has to be named ``Pipeline``:

.. tab:: Spikes

    .. literalinclude:: tutorial/spikes/pipeline.py
        :end-before: @classmethod

    :download:`Download the complete pipeline.py <tutorial/spikes/pipeline.py>`

.. tab:: EEG

    .. literalinclude:: tutorial/eeg/pipeline.py
        :end-before: @classmethod

    :download:`Download the complete pipeline.py <tutorial/eeg/pipeline.py>`

There are three things to set here:

- **Dependencies:** the comment block at the top lists the packages that your pipeline
  needs. ``brainsets`` installs them in a temporary environment, so they never
  conflict with the ones you use for training. ``torch_brain`` is always included.
  ``python-version`` must be a single version, not a range.
- **Brainset ID:** ``brainset_id`` names the directories where your data is stored,
  so it must be unique. We use
  ``<first_author>_<last_author>_<first_word_in_title>_<year>``. Here, ``tutorial``
  replaces the title word because we already have pipelines for both datasets.
- **Arguments:** ``parser`` adds your own options to the command line. We will use
  ``--redownload`` and ``--reprocess`` below.

The rest of the work is in three methods, which we will write next:

- |get_manifest| lists the recordings.
- |download| fetches the files of *one* recording.
- |process| turns these files into a :obj:`Data` object and saves it.


Step 2 - List the recordings
----------------------------

The *manifest* is a :obj:`pandas.DataFrame` with one row per recording. Its index
holds a unique ID for each recording, and its columns hold whatever you need to download
it.

.. tab:: Spikes

    Each recording is a single NWB file, so we store its path and URL:

    .. literalinclude:: tutorial/spikes/pipeline.py
        :pyobject: Pipeline.get_manifest
        :dedent: 4

.. tab:: EEG

    Each recording has two files: one for the signals and one for the sleep stages.
    We put both in the same row, since we will need them together:

    .. literalinclude:: tutorial/eeg/pipeline.py
        :pyobject: Pipeline.get_manifest
        :dedent: 4

This is enough to list the recordings. If you have not set your data directories yet,
run ``brainsets config set`` first. Then run:

.. code-block:: shell

    brainsets prepare ./my_pipeline --local --list

``--local`` says that ``./my_pipeline`` is a path, and not one of the pipelines
included in TorchBrain.

.. tab:: Spikes

    You should see 84 recordings:

    .. code-block:: text

        Discovered 84 manifest items.
                                                                          path  ...
        recording_id                                                            ...
        sub-C_ses-CO-20131003   sub-C/sub-C_ses-CO-20131003_behavior+ecephys.nwb ...
        ...

.. tab:: EEG

    You should see 153 recordings:

    .. code-block:: text

        Discovered 153 manifest items.
                     signal_file             stages_file
        SC4001  SC4001E0-PSG.edf  SC4001EC-Hypnogram.edf
        SC4002  SC4002E0-PSG.edf  SC4002EC-Hypnogram.edf
        ...

Choose IDs that are easy to read, such as ``sub-01_task-rest_run-01``. You will use them
to run a single recording, and to find it again once it is processed.


Step 3 - Download one recording
-------------------------------

|download| receives one row of the manifest. It saves the files in ``self.raw_dir``
and returns what |process| will need:

.. tab:: Spikes

    .. literalinclude:: tutorial/spikes/pipeline.py
        :pyobject: Pipeline.download
        :dedent: 4

.. tab:: EEG

    .. literalinclude:: tutorial/eeg/pipeline.py
        :pyobject: Pipeline.download
        :dedent: 4

Key things to remember:

- |process| only sees what |download| returns. This is why we return the recording ID
  (``manifest_item.Index``) along with the paths.
- Don't download a file again if it is already there, unless the user asks for it. The
  download functions we use here do this check for us.
- ``self.args`` holds the options that you added to ``parser``.
- ``self.update_status(...)`` shows what a recording is currently doing in the terminal.

.. tip::

    If your files are already on your computer, put their paths in the manifest. Then
    |download| only has to return them, along with the recording ID.

Let's try it on one recording (~50MB). The pipeline can't run without a |process| method,
so add a placeholder to the class for now:

.. code-block:: python

    def process(self, download_output):
        pass

Then pass the recording ID with ``-s``:

.. tab:: Spikes

    .. code-block:: shell

        brainsets prepare ./my_pipeline --local --download-only -s sub-C_ses-CO-20131003

.. tab:: EEG

    .. code-block:: shell

        brainsets prepare ./my_pipeline --local --download-only -s SC4001


Step 4 - Process the recording
------------------------------

Let's replace the placeholder. First, we choose the output file. If it already exists, we
skip the recording, unless the user passed ``--reprocess``. Otherwise, we open the raw
files:

.. tab:: Spikes

    .. literalinclude:: tutorial/spikes/pipeline.py
        :pyobject: Pipeline.process
        :end-before: self.update_status("Extracting Spikes")
        :dedent: 4

.. tab:: EEG

    .. literalinclude:: tutorial/eeg/pipeline.py
        :pyobject: Pipeline.process
        :end-before: self.update_status("Extracting EEG")
        :dedent: 4

The snippets below continue the same method.


Neural activity
^^^^^^^^^^^^^^^

We store neural activity in two objects. A time series holds the activity itself, and an
:obj:`ArrayDict` describes *where* it came from, with one row per unit, channel or brain
region.

.. tab:: Spikes

    Spikes happen at irregular times, so they go in an :obj:`IrregularTimeSeries`:

    .. literalinclude:: tutorial/spikes/pipeline.py
        :start-after: self.update_status("Extracting Spikes")
        :end-before: self.update_status("Extracting Behavior")
        :dedent: 8

    The spikes of all units are in one long array, sorted by time. ``unit_index`` says
    which row of ``units`` each spike belongs to.

    .. tip::

        :obj:`torch_brain.utils.dandi.extract_spikes_from_nwbfile` does this for NWB
        files with spikes from Utah arrays.

.. tab:: EEG

    EEG is sampled at a fixed rate, so it goes in a :obj:`RegularTimeSeries`:

    .. literalinclude:: tutorial/eeg/pipeline.py
        :start-after: self.update_status("Extracting EEG")
        :end-before: self.update_status("Extracting Sleep Stages")
        :dedent: 8

    Time is always the first dimension. Column ``i`` of ``signal`` is described by row
    ``i`` of ``channels``.

    .. tip::

        :obj:`torch_brain.utils.mne.extract_signal` and
        :obj:`torch_brain.utils.mne.extract_channels` do this for any recording that MNE
        can read.


Behavior and annotations
^^^^^^^^^^^^^^^^^^^^^^^^

Next, we add what was happening during the recording. Continuous measurements go in a
time series, like the neural activity. Anything with a start and an end goes in an
:obj:`Interval`.

.. tab:: Spikes

    Here we have the position of the cursor, and the trials:

    .. literalinclude:: tutorial/spikes/pipeline.py
        :start-after: self.update_status("Extracting Behavior")
        :end-before: brainset = BrainsetDescription(
        :dedent: 8

.. tab:: EEG

    Here we have the sleep stages:

    .. literalinclude:: tutorial/eeg/pipeline.py
        :start-after: self.update_status("Extracting Sleep Stages")
        :end-before: brainset = BrainsetDescription(
        :dedent: 8

All times must be in seconds and on the same clock. In both examples, the raw files
already share one. If yours don't, correct for it here. For example, if a signal starts
12 seconds after time zero of your events, pass ``domain_start=12.0`` to
:obj:`RegularTimeSeries`. Signals with different sampling rates can be stored together, so
you don't need to resample them.

.. important::

    **List any additional columns that hold times in** ``timekeys``. When you slice a
    recording, times are shifted so that the slice starts at zero. ``timestamps``,
    ``start`` and ``end`` are always shifted, but TorchBrain can't know that a column
    like ``go_cue_time`` is also a time. If you forget it, its values will be wrong
    after slicing, and there is no error.

    Durations, such as a reaction time, should not be listed.


Metadata
^^^^^^^^

Then we describe where the recording comes from:

.. tab:: Spikes

    .. literalinclude:: tutorial/spikes/pipeline.py
        :start-at: brainset = BrainsetDescription(
        :end-before: successful_trials =
        :dedent: 8

.. tab:: EEG

    .. literalinclude:: tutorial/eeg/pipeline.py
        :start-at: brainset = BrainsetDescription(
        :end-before: scored_stages =
        :dedent: 8

- ``origin_version`` is the version of the raw data. Use ``"0.0.0"`` if it has none.
- ``derived_version`` is the version of *your* processing. Increase it when you change
  what the pipeline saves.


Train, validation and test splits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A split is an :obj:`Interval` that says which parts of the recording can be used. By
convention, we save them as ``train_domain``, ``valid_domain`` and ``test_domain``.

.. tab:: Spikes

    We split the successful trials into 70% train, 10% validation and 20% test:

    .. literalinclude:: tutorial/spikes/pipeline.py
        :start-at: successful_trials =
        :end-before: data = Data(
        :dedent: 8

.. tab:: EEG

    We leave out the periods labeled ``Sleep stage ?`` and cut the rest into 30-second
    epochs. Then we split the epochs into 70% train, 10% validation and 20% test:

    .. literalinclude:: tutorial/eeg/pipeline.py
        :start-at: scored_stages =
        :end-before: data = Data(
        :dedent: 8

Splits don't remove anything: the full recording is still saved. See
:ref:`sampling_guide` for how they are used during training.


Save the recording
^^^^^^^^^^^^^^^^^^

Finally, we put everything in one :obj:`Data` object and save it. You can name the fields
as you like, except for ``domain``, which is the period over which the recording is valid
(see :doc:`../data/domain`). By default, it covers all of the fields. We set it ourselves
because annotations can extend past the end of the signals.

.. tab:: Spikes

    .. literalinclude:: tutorial/spikes/pipeline.py
        :start-at: data = Data(
        :dedent: 8

.. tab:: EEG

    .. literalinclude:: tutorial/eeg/pipeline.py
        :start-at: data = Data(
        :dedent: 8


Step 5 - Run it and check the result
------------------------------------

Let's process the recording that we downloaded:

.. tab:: Spikes

    .. code-block:: shell

        brainsets prepare ./my_pipeline --local -s sub-C_ses-CO-20131003

.. tab:: EEG

    .. code-block:: shell

        brainsets prepare ./my_pipeline --local -s SC4001

The output is in your processed data directory, under the ``brainset_id``. Let's load it
and slice around an event, to check that all times shift together and that we get the
expected number of samples.

.. tab:: Spikes

    We start the slice 1 second before the first go cue, so the go cue should now be at
    1 second. The cursor is sampled at 100Hz, so 2 seconds should give us 200 samples:

    .. code-block:: pycon

        >>> from torch_brain.data import Data
        >>> path = "data/processed/perich_miller_tutorial_2018/sub-C_ses-CO-20131003.h5"
        >>> data = Data.load(path, lazy=False)

        >>> go_cue = data.trials.go_cue_time[0]
        >>> window = data.slice(go_cue - 1.0, go_cue + 1.0)
        >>> window.trials.go_cue_time
        array([1.])

        >>> len(window.cursor)
        200
        >>> len(window.spikes)
        902

.. tab:: EEG

    We start the slice 10 seconds before the first REM period, so REM should now start at
    10 seconds. The EEG is sampled at 100Hz, so 30 seconds should give us 3000 samples:

    .. code-block:: pycon

        >>> from torch_brain.data import Data
        >>> path = "data/processed/kemp_sleep_tutorial_2013/SC4001.h5"
        >>> data = Data.load(path, lazy=False)

        >>> rem = data.stages.select_by_mask(data.stages.stage == "Sleep stage R")
        >>> window = data.slice(rem.start[0] - 10.0, rem.start[0] + 20.0)
        >>> window.stages.stage
        array(['Sleep stage 3', 'Sleep stage R'], dtype='<U13')
        >>> window.stages.start
        array([-20.,  10.])

        >>> window.eeg.signal.shape  # (n_samples, n_channels)
        (3000, 2)

    The stage before REM starts at -20 seconds because it began before our slice.
    Intervals that are partly inside a slice keep their full length.

This does not tell you if the raw files were aligned in the first place. For that, find an
event that you can see in both, such as a trigger in the signal and its time in the event
file, and check that they match.

While developing:

- Pass ``--reprocess`` after changing |process|. Otherwise, the existing file is kept.
- Pass ``--use-active-env`` to use your current environment instead of a temporary one.
  You will need to install the dependencies yourself.


Running all recordings in parallel
----------------------------------

Once one recording looks right, drop ``-s`` to run all of them. Here we use 8 processes
(the default is 4):

.. code-block:: shell

    brainsets prepare ./my_pipeline --local --cores 8

If a recording fails, the others keep going. Its error is saved in
``pipeline_logs/<recording_id>.err``, next to the processed files. To debug it, run it
alone with ``-s``.

Each process imports ``pipeline.py`` again. If |get_manifest| computes something that
|download| or |process| needs, put it in the manifest; a global variable or a class
attribute will not work.


.. _other_modalities:

Other modalities
----------------

The three methods stay the same for any modality. What changes is the objects that you
build in |process|. To choose one, ask how the data is spread over time:

.. list-table::
    :header-rows: 1

    * - Your data
      - Store it in
    * - Sampled at a fixed rate: EEG, iEEG, EMG, calcium traces, fMRI
      - :obj:`RegularTimeSeries`
    * - At irregular times: spikes, stimulus onsets, licks
      - :obj:`IrregularTimeSeries`
    * - With a start and an end: trials, sleep stages, artifacts
      - :obj:`Interval`
    * - Not over time: units, channels, brain regions
      - :obj:`ArrayDict`

For example, fMRI has one sample per repetition time (TR). Time has to be the first
dimension, so we flatten the brain into one column per voxel, and keep the position of each
voxel in an :obj:`ArrayDict`:

.. code-block:: python

    # volumes: shape (x, y, z, n_volumes)
    # brain_mask: boolean, shape (x, y, z)
    bold = RegularTimeSeries(
        signal=volumes[brain_mask].T,  # shape (n_volumes, n_voxels)
        sampling_rate=1 / tr,  # in Hz, with the TR in seconds
    )
    voxels = ArrayDict(
        position=np.argwhere(brain_mask),  # shape (n_voxels, 3)
    )

:doc:`../data/data_objects_intro` shows how to create and slice each of these objects.
These pipelines are good starting points:

- **Calcium imaging:** `allen_visual_coding_ophys_2016 <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/allen_visual_coding_ophys_2016/pipeline.py>`__
- **EEG and iEEG on OpenNeuro:** :doc:`openneuro_pipeline`
- **Neuropixels:** `vollan_moser_alternating_2025 <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/vollan_moser_alternating_2025/pipeline.py>`__

The complete versions of the two pipelines in this guide are
`perich_miller_population_2018 <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/perich_miller_population_2018/pipeline.py>`__
and `kemp_sleep_edf_2013 <https://github.com/neuro-galaxy/torch_brain/blob/main/torch_brain/pipeline/brainsets-pipelines/kemp_sleep_edf_2013/pipeline.py>`__.


Sharing your pipeline
---------------------

If your dataset is public, consider adding your pipeline to TorchBrain, so that anyone can
run it with ``brainsets prepare <brainset_id>``:

1. Run it once without ``--use-active-env``, to check that no dependency is missing.
2. Name the directory after your ``brainset_id`` and move it to
   ``torch_brain/pipeline/brainsets-pipelines/``.
3. Open a pull request on `GitHub <https://github.com/neuro-galaxy/torch_brain>`__.
