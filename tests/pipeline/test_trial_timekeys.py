"""Event times in the trials have to be registered as timekeys. Otherwise they stay in
session time when slicing, while everything else becomes relative to the slice."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _utils import add_pipelines_to_path

from torch_brain.data import Interval

add_pipelines_to_path()
from pei_pandarinath_nlb_2021 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as pei,
)
from perich_miller_population_2018 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as perich,
)

START = np.array([10.0, 14.0, 18.0])


def _nwbfile(**columns):
    table = pd.DataFrame({"start_time": START, "stop_time": START + 3.5, **columns})
    return SimpleNamespace(trials=SimpleNamespace(to_dataframe=table.copy))


def _check_slice(trials, **expected):
    """Slice the second trial, whose events are given relative to its start."""
    for reset_origin, origin in ((True, 0.0), (False, START[1])):
        sliced = trials.slice(START[1], START[1] + 3.5, reset_origin=reset_origin)
        for name, value in expected.items():
            actual = getattr(sliced, name)[-1]
            np.testing.assert_allclose(actual, np.add(value, origin), err_msg=name)


def test_perich_center_out():
    nwbfile = _nwbfile(
        target_on_time=START + 0.5,
        go_cue_time=START + 1.0,
        result="R",
        target_id=[0.0, 1.0, 2.0],
    )
    cursor = SimpleNamespace(domain=Interval(0.0, 30.0))
    trials, phases = perich.extract_center_out_reaching_trials(nwbfile, cursor)
    _check_slice(
        trials, start_time=0, stop_time=3.5, target_on_time=0.5, go_cue_time=1.0
    )
    np.testing.assert_allclose(phases.hold_period.start, START + 0.5)
    np.testing.assert_allclose(phases.hold_period.end, START + 1.0)


def test_perich_random_target():
    # targets that were not reached are NaN
    cues = START[:, None] + np.array([0.5, 1.0, 1.5, np.nan])
    table = pd.DataFrame({"start_time": START, "stop_time": START + 3.5})
    table["result"] = "R"
    table["num_attempted"] = 4.0
    table["go_cue_time_array"] = list(cues)
    nwbfile = SimpleNamespace(trials=SimpleNamespace(to_dataframe=table.copy))
    cursor = SimpleNamespace(domain=Interval(0.0, 30.0))
    trials, _ = perich.extract_random_target_reaching_trials(nwbfile, cursor)
    _check_slice(trials, go_cue_time_array=[0.5, 1.0, 1.5, np.nan])


@pytest.mark.parametrize("test_file", [False, True])
def test_pei(test_file):
    events = {"move_onset_time": 1.5}
    if not test_file:
        events |= {"target_on_time": 0.5, "go_cue_time": 1.0}
    columns = {name: START + offset for name, offset in events.items()}
    trials = pei.extract_trials(_nwbfile(split=["train", "val", "train"], **columns))
    _check_slice(trials, **events)
