---
name: torch-brain-workflows
description: >-
  Guides using torch_brain (v0.2+) in neuroscience and PyTorch projects:
  creating and slicing Data, IrregularTimeSeries, RegularTimeSeries, and
  Interval objects, subclassing time-indexed Dataset with DatasetIndex,
  choosing Samplers, and collating variable-length batches with
  torch_brain.batching. Use when writing or debugging user code that imports
  torch_brain, loads brainset HDF5 recordings, or builds a training pipeline.
---

# `torch_brain` Workflows (v0.2+)

`torch_brain` pairs a lazy, time-based neural data format (`torch_brain.data`)
with PyTorch-compatible datasets, samplers, collation recipes, and models.
For runnable API examples, see
[references/data_and_sampling.md](references/data_and_sampling.md).

## Import Map (v0.2+)

`temporaldata` and `brainsets` were merged into `torch_brain` in v0.2.
**Never** import `temporaldata`, `brainsets`, `torch_brain.dataset` (singular),
or `torch_brain.data.{collate,dataset,sampler}`:

- `torch_brain.data`: `Data`, `ArrayDict`, `Interval`, `IrregularTimeSeries`,
  `RegularTimeSeries`, `BrainsetDescription`, `SubjectDescription`,
  `SessionDescription`, `DeviceDescription`
- `torch_brain.datasets`: `Dataset`, `DatasetIndex`, `NestedDataset`, built-in
  dataset classes (e.g. `PeiPandarinathNLB2021`, `OpenNeuroDataset`)
- `torch_brain.samplers`: `TrialSampler`, `RandomFixedWindowSampler`,
  `SequentialFixedWindowSampler`, `DistributedEvaluationSamplerWrapper`,
  `DistributedStitchingFixedWindowSampler`
- `torch_brain.batching`: `collate`, `chain`, `pad`, `pad8`, `pad2d`,
  `track_mask`, `track_batch`
- `torch_brain.transforms`: `Compose`, `BinSpikes`, `RandomCrop`,
  `RandomTimeScaling`, `UnitDropout`, `UnitFilter`
- `torch_brain.utils`: top-level `bin_spikes`; submodules
  `torch_brain.utils.{bids,dandi,mne,openneuro,s3,signal,split,stitcher}`
  (e.g. `torch_brain.utils.split.generate_stratified_folds`)

## Core Mental Model

1. **Time-based lazy slicing (`Data`):**
   - A recording is a `Data` object holding heterogeneous modalities:
     - `IrregularTimeSeries` for timestamped events (e.g. spikes)
     - `RegularTimeSeries` for uniformly sampled signals (e.g. EEG, LFP, velocity)
     - `Interval` for start/end annotations (e.g. trials, train/valid/test splits)
     - `ArrayDict` / arrays for static metadata (e.g. `units`, `channels`)
   - `data.slice(start, end)` crops **every** modality consistently by time,
     regardless of sampling rate. When loaded from HDF5 via
     `Data.from_hdf5(h5file)`, reads are lazy in both time and attributes: only
     accessed attributes in the sliced window are read from disk.
2. **`Dataset` is indexed by time, not integers:**
   - A `torch_brain.datasets.Dataset` takes a `DatasetIndex(recording_id, start, end)`
     in `__getitem__`, not an `int`.
   - Subclass a dataset and override two methods for your task:
     1. `get_sampling_intervals() -> dict[str, Interval]` — decides *which*
        time intervals per recording are eligible to sample.
     2. `__getitem__(self, index: DatasetIndex)` — calls
        `data = super().__getitem__(index)` to get the lazily sliced `Data`,
        then converts only the attributes you access into tensors/dicts.
3. **`Sampler` decides windows; `DataLoader` stays vanilla PyTorch:**
   - Pass `dataset.get_sampling_intervals()` into a sampler:
     - `TrialSampler` — one sample per interval (e.g. behavioral trial).
     - `RandomFixedWindowSampler` — random fixed-duration windows for training.
     - `SequentialFixedWindowSampler` — sliding fixed windows for evaluation.
   - Pass `sampler=...` into `torch.utils.data.DataLoader`.
4. **Variable-length batching (`torch_brain.batching`):**
   - Wrap variable-length tensors returned by `__getitem__` with `pad(x)` or
     `chain(x)` (plus `track_mask(x)` or `track_batch(x)` when needed) and pass
     `collate_fn=collate` to `DataLoader`.
5. **Multi-dataset training (`NestedDataset`):**
   - Combine multiple `Dataset` instances with `NestedDataset({"ds1": ds1, "ds2": ds2})`.
   - Use `namespace_attributes` on child datasets (e.g. `["session.id", "subject.id"]`)
     so IDs don't collide across datasets.
6. **Data-only installs:** `torch_brain.data` and the `brainsets` CLI work
   without `torch` installed; `datasets`, `samplers`, `batching`, `transforms`,
   `nn`, and `models` require PyTorch.

## Common Pitfalls

- **Indexing a `Dataset` with `dataset[0]`:** Raises/fails because `__getitem__`
  expects `DatasetIndex(recording_id, start, end)`. Use a sampler or construct
  `DatasetIndex` explicitly.
- **Calling `data.materialize()` unnecessarily:** Loads the entire recording
  from HDF5 into RAM. Slice first (`data.slice(start, end)`) and access only
  needed attributes.
- **Forgetting `collate_fn=collate`:** Returning `pad(...)`/`chain(...)` objects
  to PyTorch's `default_collate` fails; always pass `collate_fn=collate` from
  `torch_brain.batching`.
- **Missing `domain`:** `Data` requires `domain` (an `Interval` or `"auto"`)
  whenever it holds time-based attributes. `IrregularTimeSeries` defaults to
  `domain="auto"` (pass an explicit `Interval` when events do not span the full
  recording). For `RegularTimeSeries`, `domain` is computed automatically from
  `domain_start` and `sampling_rate` (do not pass the deprecated `domain`
  argument).
