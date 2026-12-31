"""Base pipeline class for DANDI datasets."""

__all__ = [
    "DandiPipeline",
]

# Drives the generated API reference; see docs/source/api_reference.py.
__api_ref__ = {
    "description": None,
    "sections": [{"autosummary": __all__}],
}

import re
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
from pynwb import NWBHDF5IO, NWBFile

from torch_brain.data import BrainsetDescription, Data, SessionDescription
from torch_brain.utils.dandi import download_file, get_nwb_asset_list
from torch_brain.utils.nwb import convert_subject

from .pipeline import BrainsetPipeline

base_dandi_parser = ArgumentParser()
base_dandi_parser.add_argument("--redownload", action="store_true")
base_dandi_parser.add_argument("--reprocess", action="store_true")


class DandiPipeline(BrainsetPipeline, ABC):
    r"""Abstract base class for pipelines of `DANDI <https://dandiarchive.org/>`_ datasets.

    It lists and downloads the NWB files, skips the recordings that are already
    processed, and stores the metadata. Subclasses choose what to extract, usually with
    the converters of :mod:`torch_brain.utils.nwb`, and define the splits.

    **Subclasses must implement:**
        - The attributes :attr:`brainset_id`, :attr:`dandiset_id`,
          :attr:`derived_version` and :attr:`description`
        - :meth:`get_session_id()`: Name the recording of an NWB file
        - :meth:`extract()`: Extract the contents of an NWB file

    Example:

        >>> from torch_brain.pipeline.dandi import DandiPipeline
        >>> from torch_brain.utils.nwb import convert_intervals, convert_units
        >>>
        >>> class Pipeline(DandiPipeline):
        ...     brainset_id = "author_author_topic_2024"
        ...     dandiset_id = "DANDI:000000/0.240101.0000"
        ...     derived_version = "1.0.0"
        ...     description = "Sorted units from ..."
        ...
        ...     @classmethod
        ...     def get_session_id(cls, path):
        ...         return path.split("/")[-1].removesuffix("_ecephys.nwb")
        ...
        ...     def extract(self, nwbfile, path):
        ...         spikes, units = convert_units(nwbfile)
        ...         trials = convert_intervals(nwbfile.trials)
        ...         train, valid, test = trials.split([0.7, 0.1, 0.2], shuffle=True)
        ...         return dict(
        ...             spikes=spikes,
        ...             units=units,
        ...             trials=trials,
        ...             train_domain=train,
        ...             valid_domain=valid,
        ...             test_domain=test,
        ...         )
    """

    parser = base_dandi_parser

    dandiset_id: str
    """Dandiset and version, e.g. ``"DANDI:000140/0.220113.0408"``."""
    allow_draft: bool = False
    """Must be set to :obj:`True` to use the ``draft`` version of a dandiset. A draft can
    change at any time, so prefer a published version if there is one."""
    derived_version: str
    """Version of the processed data."""
    description: str
    """Description of the brainset."""

    @classmethod
    @abstractmethod
    def get_session_id(cls, path: str) -> str:
        r"""Return the id of a recording, which is also the name of its processed file.

        Args:
            path: Path of the NWB file. Only its end, the path in the dandiset, is
                always the same.
        """
        ...

    @classmethod
    def get_manifest_id(cls, path: str) -> str:
        r"""Return the id of a recording in the manifest, which is used to prepare a
        single one. Defaults to :meth:`get_session_id()`.

        Args:
            path: Path of the NWB file in the dandiset
        """
        return cls.get_session_id(path)

    @abstractmethod
    def extract(self, nwbfile: NWBFile, path: str) -> dict[str, Any]:
        r"""Return the attributes of the :obj:`Data <torch_brain.data.Data>` object.

        ``brainset``, ``subject`` and ``session`` are added if they are not returned.
        ``domain`` defaults to ``"auto"``.

        Args:
            nwbfile: An open NWB file handle. It is closed afterwards, so the data must
                be loaded in memory.
            path: Same as in :meth:`get_session_id()`
        """
        ...

    @classmethod
    def _parse_dandiset_id(cls) -> tuple[str, str]:
        match = re.fullmatch(r"DANDI:(\d{6})/(draft|\d+\.\d+\.\d+)", cls.dandiset_id)
        if match is None:
            raise ValueError(
                f"dandiset_id must look like 'DANDI:000140/0.220113.0408', "
                f"got {cls.dandiset_id!r}"
            )
        dandiset, version = match.groups()
        if version == "draft" and not cls.allow_draft:
            raise ValueError(
                f"{cls.dandiset_id} can change at any time. Use a published version, or "
                "set allow_draft = True if there is none"
            )
        return dandiset, version

    @classmethod
    def get_manifest(cls, raw_dir: Path, args: Namespace | None) -> pd.DataFrame:
        r"""List the NWB files of the dandiset."""
        cls._parse_dandiset_id()
        manifest = pd.DataFrame(
            [
                {
                    "id": cls.get_manifest_id(asset.path),
                    "path": asset.path,
                    "url": asset.download_url,
                }
                for asset in get_nwb_asset_list(cls.dandiset_id)
            ],
            columns=["id", "path", "url"],
        ).set_index("id")
        if not manifest.index.is_unique:
            duplicates = manifest.index[manifest.index.duplicated()].unique().tolist()
            raise ValueError(f"Several files have the same id: {duplicates}")
        return manifest

    def download(self, manifest_item: NamedTuple) -> Path:
        r"""Download an NWB file, unless it is already there."""
        self.update_status("DOWNLOADING")
        return download_file(
            manifest_item.path,
            manifest_item.url,
            self.raw_dir,
            overwrite=self.args.redownload,
        )

    def process(self, download_output: Path) -> None:
        r"""Process an NWB file with :meth:`extract()` and save the result."""
        dandiset, version = self._parse_dandiset_id()
        path = Path(download_output).as_posix()
        session_id = self.get_session_id(path)
        store_path = self.processed_dir / f"{session_id}.h5"
        if store_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        self.update_status("Extracting")
        with NWBHDF5IO(download_output, "r") as io:
            nwbfile = io.read()
            contents = self.extract(nwbfile, path)
            if "subject" not in contents:
                contents["subject"] = convert_subject(nwbfile)
            if "session" not in contents:
                contents["session"] = SessionDescription(
                    id=session_id,
                    recording_date=nwbfile.session_start_time.replace(tzinfo=None),
                )
        contents.setdefault(
            "brainset",
            BrainsetDescription(
                id=self.brainset_id,
                origin_version=f"dandi/{dandiset}/{version}",
                derived_version=self.derived_version,
                source=f"https://dandiarchive.org/dandiset/{dandiset}",
                description=self.description,
            ),
        )

        self.update_status("Storing")
        Data(**contents).save(store_path)
