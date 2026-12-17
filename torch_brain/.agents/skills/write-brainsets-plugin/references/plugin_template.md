# Brainsets Plugin Scaffold & Registry Template

## Directory Layout

```text
my_brainsets/
├── pyproject.toml
├── README.md
├── LICENSE
└── src/
    └── my_brainsets/
        ├── __init__.py          # Lazy export of MyDataset2026 (keeps package torch-free)
        ├── dataset.py           # Subclass of torch_brain.datasets.Dataset
        └── pipelines/
            ├── __init__.py
            └── my_dataset_2026/
                └── pipeline.py  # class Pipeline(BrainsetPipeline)
```

## `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "my_brainsets"
version = "0.1.0"
description = "Brainsets pipelines for my neural datasets."
readme = "README.md"
license = { text = "Apache-2.0" }
requires-python = ">=3.10"
dependencies = ["torch_brain>=0.2.1,<0.3"]

[project.entry-points."brainsets.pipelines"]
my_brainsets = "my_brainsets.pipelines"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"my_brainsets.pipelines" = ["*/pipeline.py"]
```

## Torch-Safe Top-Level `__init__.py`

Lazy-loading `Dataset` subclasses prevents `ModuleNotFoundError: torch` if a
pipeline module imports anything under `my_brainsets` in the isolated `uv`
pipeline environment:

```python
__all__ = ["MyDataset2026"]


def __getattr__(name: str):
    if name == "MyDataset2026":
        from .dataset import MyDataset2026

        return MyDataset2026
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

## Minimal `pipeline.py`

```python
# /// brainset-pipeline
# python-version = "3.11"
# dependencies = [
#     "scipy>=1.11",
# ]
# ///

from argparse import ArgumentParser, Namespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from torch_brain.data import (
    BrainsetDescription,
    Data,
    Interval,
    RegularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline import BrainsetPipeline

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")


class Pipeline(BrainsetPipeline):
    brainset_id = "my_dataset_2026"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir: Path, args: Namespace | None) -> pd.DataFrame:
        return pd.DataFrame(
            [{"session_id": "sub01_ses01", "url": "https://example.org/sub01.npy"}]
        ).set_index("session_id")

    def download(self, manifest_item) -> Path:
        raw_path = self.raw_dir / f"{manifest_item.Index}.npy"
        if raw_path.exists() and not self.args.redownload:
            return raw_path
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        # Fetch manifest_item.url -> raw_path
        return raw_path

    def process(self, raw_path: Path) -> None:
        out_path = self.processed_dir / f"{raw_path.stem}.h5"
        if out_path.exists() and not self.args.reprocess:
            return

        signal = np.load(raw_path)  # shape (T, C)
        data = Data(
            brainset=BrainsetDescription(
                id=self.brainset_id,
                origin_version="1.0.0",
                derived_version="1.0.0",
                source="https://example.org/my-dataset",
                description="Example neural recording dataset.",
            ),
            subject=SubjectDescription(id="sub01"),
            session=SessionDescription(id=raw_path.stem),
            eeg=RegularTimeSeries(raw=signal, sampling_rate=250.0),
            domain="auto",
        )
        # Optional: attach train/valid/test Interval splits on `data`
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        with h5py.File(out_path, "w") as f:
            data.to_hdf5(f)
```

## Minimal `dataset.py`

```python
from pathlib import Path

from torch_brain.datasets import Dataset


class MyDataset2026(Dataset):
    def __init__(self, root: str | Path, **kwargs):
        super().__init__(dataset_dir=Path(root) / "my_dataset_2026", **kwargs)
```

## Registry Entry (`torch_brain/pipeline/plugins.toml`)

```toml
[my_brainsets]
package = "my_brainsets"
description = "One line describing the plugin."
install = "git+https://github.com/me/my_brainsets@v0.1.0"
repository = "https://github.com/me/my_brainsets"
license = "Apache-2.0"
maintainers = ["@me"]
modalities = ["eeg"]

[[my_brainsets.brainsets]]
id = "my_dataset_2026"
description = "One line describing the dataset."
source = "https://example.org/my-dataset"
```
