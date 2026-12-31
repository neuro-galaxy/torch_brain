import datetime
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
from pynwb import NWBHDF5IO, NWBFile
from pynwb.file import Subject

from torch_brain.data import Data
from torch_brain.pipeline import dandi
from torch_brain.utils.nwb import convert_units


class ToyPipeline(dandi.DandiPipeline):
    brainset_id = "toy"
    dandiset_id = "DANDI:000001/0.240101.0000"
    derived_version = "1.0.0"
    description = "A toy brainset"

    @classmethod
    def get_session_id(cls, path):
        return path.split("/")[-1].removesuffix(".nwb")

    def extract(self, nwbfile, path):
        spikes, units = convert_units(nwbfile)
        return {"spikes": spikes, "units": units}


@pytest.fixture
def assets(monkeypatch):
    assets = [
        SimpleNamespace(path=f"sub-{x}/{x}.nwb", download_url=f"https://x.invalid/{x}")
        for x in "ab"
    ]
    monkeypatch.setattr(dandi, "get_nwb_asset_list", lambda dandiset_id: assets)
    return assets


def test_manifest(assets, tmp_path):
    manifest = ToyPipeline.get_manifest(tmp_path, None)
    assert manifest.index.tolist() == ["a", "b"]
    assert manifest.loc["b"].to_dict() == {
        "path": "sub-b/b.nwb",
        "url": "https://x.invalid/b",
    }
    assets.append(assets[0])
    with pytest.raises(ValueError, match="same id: \\['a'\\]"):
        ToyPipeline.get_manifest(tmp_path, None)


def test_draft_must_be_allowed(assets, tmp_path, monkeypatch):
    monkeypatch.setattr(ToyPipeline, "dandiset_id", "DANDI:000001/draft")
    with pytest.raises(ValueError, match="allow_draft"):
        ToyPipeline.get_manifest(tmp_path, None)
    monkeypatch.setattr(ToyPipeline, "allow_draft", True)
    assert len(ToyPipeline.get_manifest(tmp_path, None)) == 2


@pytest.mark.parametrize("dandiset_id", ["DANDI:000001", "000001/draft"])
def test_version_is_required(assets, tmp_path, monkeypatch, dandiset_id):
    monkeypatch.setattr(ToyPipeline, "dandiset_id", dandiset_id)
    with pytest.raises(ValueError, match="must look like"):
        ToyPipeline.get_manifest(tmp_path, None)


def test_process(tmp_path):
    nwbfile = NWBFile(
        session_description="",
        identifier="a",
        session_start_time=datetime.datetime(2020, 1, 2, tzinfo=datetime.timezone.utc),
        subject=Subject(subject_id="A", species="Mus musculus", sex="F"),
    )
    nwbfile.add_unit(spike_times=[0.5, 1.5])
    with NWBHDF5IO(tmp_path / "a.nwb", "w") as io:
        io.write(nwbfile)

    def run(reprocess):
        args = Namespace(redownload=False, reprocess=reprocess)
        ToyPipeline(tmp_path, tmp_path, args).process(tmp_path / "a.nwb")

    run(reprocess=False)
    store_path = tmp_path / "a.h5"
    data = Data.load(store_path, lazy=False)
    assert data.brainset.origin_version == "dandi/000001/0.240101.0000"
    assert data.subject.id == "a"
    assert data.session.id == "a"
    assert data.session.recording_date == "2020-01-02 00:00:00"
    np.testing.assert_array_equal(data.spikes.timestamps, [0.5, 1.5])

    store_path.write_bytes(b"")
    run(reprocess=False)
    assert store_path.stat().st_size == 0
    run(reprocess=True)
    assert store_path.stat().st_size > 0
