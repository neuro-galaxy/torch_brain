# `torch_brain` Data, Sampling, and Collation Cheat Sheet

All examples below are runnable against `torch_brain` v0.2+.

## 1. Constructing and Time-Slicing `Data`

```python
>>> import numpy as np
>>> from torch_brain.data import (
...     Data,
...     Interval,
...     IrregularTimeSeries,
...     RegularTimeSeries,
... )
>>> data = Data(
...     spikes=IrregularTimeSeries(
...         timestamps=np.array([0.1, 0.2, 0.3, 1.5, 2.2, 2.8]),
...         unit_index=np.array([0, 0, 1, 0, 1, 2]),
...         domain="auto",
...     ),
...     lfp=RegularTimeSeries(
...         raw=np.zeros((1000, 3), dtype=np.float32),
...         sampling_rate=250.0,
...     ),
...     trials=Interval(start=np.array([0.0, 1.0, 2.0]), end=np.array([1.0, 2.0, 3.0])),
...     domain=Interval(0.0, 4.0),
... )
>>> window = data.slice(1.0, 3.0)
>>> len(window.spikes)
3
>>> window.lfp.raw.shape
(500, 3)
>>> len(window.trials)
2

```

## 2. Lazy HDF5 Round-Trip

```python
>>> import tempfile
>>> from pathlib import Path
>>> import h5py
>>> import numpy as np
>>> from torch_brain.data import Data, Interval, RegularTimeSeries
>>> data = Data(
...     eeg=RegularTimeSeries(
...         raw=np.arange(400, dtype=np.float32).reshape(200, 2),
...         sampling_rate=100.0,
...     ),
...     domain=Interval(0.0, 2.0),
... )
>>> with tempfile.TemporaryDirectory() as tmp:
...     path = Path(tmp) / "rec.h5"
...     with h5py.File(path, "w") as f:
...         data.to_hdf5(f)
...     with h5py.File(path, "r") as f:
...         lazy = Data.from_hdf5(f)
...         chunk = lazy.slice(0.5, 1.5)
...         chunk.eeg.raw.shape
(100, 2)

```

## 3. Samplers (`TrialSampler` and Fixed-Window Samplers)

```python
>>> from torch_brain.data import Interval
>>> from torch_brain.samplers import (
...     RandomFixedWindowSampler,
...     SequentialFixedWindowSampler,
...     TrialSampler,
... )
>>> intervals = {
...     "rec_a": Interval(start=[0.0, 2.0], end=[1.0, 3.0]),
...     "rec_b": Interval(start=[0.0], end=[2.0]),
... }
>>> len(TrialSampler(sampling_intervals=intervals, shuffle=False))
3
>>> seq = SequentialFixedWindowSampler(
...     sampling_intervals=intervals, window_length=1.0, step=1.0
... )
>>> len(seq)
4
>>> next(iter(seq))
DatasetIndex(recording_id='rec_a', start=0.0, end=1.0, _namespace='')
>>> len(RandomFixedWindowSampler(sampling_intervals=intervals, window_length=1.0))
4

```

## 4. Variable-Length Batching (`torch_brain.batching`)

```python
>>> import torch
>>> from torch_brain.batching import chain, collate, pad, track_batch, track_mask
>>> samples = [
...     {
...         "spikes": chain(torch.tensor([0.1, 0.2])),
...         "spike_batch": track_batch(torch.tensor([0.1, 0.2])),
...         "queries": pad(torch.zeros(2, 4)),
...         "query_mask": track_mask(torch.zeros(2, 4)),
...     },
...     {
...         "spikes": chain(torch.tensor([0.5, 0.6, 0.7])),
...         "spike_batch": track_batch(torch.tensor([0.5, 0.6, 0.7])),
...         "queries": pad(torch.ones(4, 4)),
...         "query_mask": track_mask(torch.ones(4, 4)),
...     },
... ]
>>> batch = collate(samples)
>>> batch["spikes"].shape
torch.Size([5])
>>> batch["spike_batch"].tolist()
[0, 0, 1, 1, 1]
>>> batch["queries"].shape
torch.Size([2, 4, 4])
>>> batch["query_mask"].tolist()
[[True, True, False, False], [True, True, True, True]]

```
