import datetime
from argparse import Namespace

import h5py
import numpy as np
import pytest
from _utils import add_pipelines_to_path
from pynwb import NWBHDF5IO, NWBFile
from pynwb.behavior import Position
from pynwb.ecephys import LFP, ElectricalSeries
from pynwb.file import Subject

from torch_brain.data import Data
from torch_brain.datasets import GrosmarkBuzsakiDiversity2016

add_pipelines_to_path()
from grosmark_buzsaki_diversity_2016 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as grosmark,
)

LFP_RATE, POS_RATE = 1250.0, 40.0
MAZE = (10.0, 20.0)
DURATION = 30.0
N_CHANNELS = 4
CONVERSION = 3.8e-07
# unit 1 only fires outside of the maze
SPIKE_TIMES = [[1.0, 10.0, 15.5, 20.0, 25.0], [2.0, 29.0], [12.0, 19.9]]
RUN = slice(100, 320)  # position samples, 12.5 s to 18 s

FILES = {
    "buddy_20130627": ("sub-Buddy_ses-Buddy-06272013_behavior+ecephys.nwb", True),
    "gatsby_20130828": ("sub-Gatsby_ses-Gatsby-08282013_behavior+ecephys.nwb", False),
}


def _make_nwb(path, subject, with_trials):
    """Synthetic file with the same layout as the ones on DANDI."""
    rng = np.random.default_rng(0)
    nwb = NWBFile(
        session_description="synthetic",
        identifier=subject,
        session_start_time=datetime.datetime(2013, 6, 27, tzinfo=datetime.timezone.utc),
        subject=Subject(subject_id=subject, species="Rattus norvegicus", sex="M"),
    )
    nwb.add_epoch_column("label", "epoch")
    for label, start, end in [
        ("PRE", 0.0, MAZE[0]),
        ("MAZE", *MAZE),
        ("POST", MAZE[1], DURATION),
    ]:
        nwb.add_epoch(start_time=start, stop_time=end, label=label)

    group = nwb.create_electrode_group(
        "shank1", "shank", "CA1", nwb.create_device("probe")
    )
    for name in (
        "channel_id",
        "hemisphere",
        "spike_group",
        "shank_electrode_number",
        "bad_electrode",
    ):
        nwb.add_electrode_column(name, name)
    for i in range(N_CHANNELS):
        nwb.add_electrode(
            location="CA1",
            group=group,
            channel_id=i,
            hemisphere="left",
            spike_group=1,
            shank_electrode_number=i,
            bad_electrode=i == 2,
        )
    signal = rng.integers(
        -3000, 3000, (int(DURATION * LFP_RATE), N_CHANNELS), dtype=np.int16
    )
    ecephys = nwb.create_processing_module("ecephys", "ecephys")
    ecephys.add(
        LFP(
            electrical_series=ElectricalSeries(
                name="lfp",
                data=signal,
                electrodes=nwb.create_electrode_table_region(
                    list(range(N_CHANNELS)), "all"
                ),
                rate=LFP_RATE,
                starting_time=0.0,
                conversion=CONVERSION,
            )
        )
    )

    for name in ("cell_type", "hemisphere", "spike_group", "cluster_id"):
        nwb.add_unit_column(name, name)
    for i, times in enumerate(SPIKE_TIMES):
        nwb.add_unit(
            spike_times=times,
            cell_type="pyramidal cell",
            hemisphere="left",
            spike_group=1,
            cluster_id=i + 2,
        )

    n = int((MAZE[1] - MAZE[0]) * POS_RATE)
    linear = np.full(n, np.nan)
    linear[RUN] = np.linspace(0, 1.6, RUN.stop - RUN.start)
    position = Position(name="position")
    for name, x in (
        ("position_2d", rng.uniform(size=(n, 2))),
        ("linearized_position", linear),
    ):
        position.create_spatial_series(
            name=name,
            data=x,
            reference_frame="maze",
            rate=POS_RATE,
            starting_time=MAZE[0],
        )
    nwb.create_processing_module("behavior", "behavior").add(position)

    if with_trials:
        nwb.add_trial_column("direction", "direction")
        nwb.add_trial(start_time=12.0, stop_time=14.0, direction="in")
        nwb.add_trial(start_time=15.0, stop_time=17.0, direction="out")

    with NWBHDF5IO(path, "w") as io:
        io.write(nwb)
    return signal


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("grosmark")
    pipeline = grosmark.Pipeline(
        raw_dir=root,
        processed_dir=root / "grosmark_buzsaki_diversity_2016",
        args=Namespace(redownload=False, reprocess=False),
    )
    pipeline.processed_dir.mkdir()
    signals = {}
    for rid, (name, with_trials) in FILES.items():
        signals[rid] = _make_nwb(root / name, rid.split("_")[0], with_trials)
        pipeline.process(root / name)
    return root, signals


@pytest.mark.parametrize("rid", FILES)
def test_recording(processed, rid):
    root, signals = processed
    with h5py.File(root / "grosmark_buzsaki_diversity_2016" / f"{rid}.h5") as f:
        data = Data.from_hdf5(f, lazy=False)

    assert data.session.id == rid
    assert data.subject.id == rid.split("_")[0]
    np.testing.assert_allclose([data.domain.start[0], data.domain.end[-1]], MAZE)

    # only the maze epoch, with its original values and times
    first, last = (int(t * LFP_RATE) for t in MAZE)
    assert data.lfp.signal.dtype == np.int16
    np.testing.assert_array_equal(data.lfp.signal, signals[rid][first:last])
    np.testing.assert_allclose(data.lfp.timestamps[0], MAZE[0])
    np.testing.assert_allclose(data.channels.volts_per_count, CONVERSION)
    assert data.channels.bad.tolist() == [False, False, True, False]

    np.testing.assert_allclose(data.spikes.timestamps, [10.0, 12.0, 15.5, 19.9])
    assert data.spikes.unit_index.tolist() == [0, 2, 0, 2]
    assert data.units.count.tolist() == [2, 0, 2]

    assert np.isfinite(data.position.linear).sum() == RUN.stop - RUN.start
    assert len(data.run_intervals) == 1
    run = data.slice(data.run_intervals.start[0], data.run_intervals.end[0])
    np.testing.assert_array_equal(run.position.linear, data.position.linear[RUN])

    if FILES[rid][1]:
        assert data.trials.direction.tolist() == ["in", "out"]
    else:
        assert len(data.trials) == 0


def test_dataset(processed):
    root, _ = processed
    ds = GrosmarkBuzsakiDiversity2016(root=str(root))
    assert ds.recording_ids == sorted(FILES)
    assert len(set(ds.get_unit_ids())) == 6
    assert len(set(ds.get_channel_ids())) == 2 * N_CHANNELS

    expected = {None: (10, 20), "train": (10, 17), "valid": (17, 18), "test": (18, 20)}
    for split, (start, end) in expected.items():
        for x in ds.get_sampling_intervals(split).values():
            np.testing.assert_allclose([x.start[0], x.end[-1]], [start, end])

    runs = ds.get_sampling_intervals("train", runs_only=True)["buddy_20130627"]
    np.testing.assert_allclose([runs.start[0], runs.end[-1]], [12.5, 17.0], atol=1e-5)
    with pytest.raises(ValueError, match="Invalid split"):
        ds.get_sampling_intervals("val")


def test_parse_filename():
    subject, date = grosmark.parse_filename(
        "sub-Achilles/sub-Achilles_ses-Achilles-10252013_behavior+ecephys.nwb"
    )
    assert (subject, date) == ("achilles", datetime.datetime(2013, 10, 25))
    with pytest.raises(ValueError, match="Unexpected file name"):
        grosmark.parse_filename("sub-Achilles_ses-10252013.nwb")
