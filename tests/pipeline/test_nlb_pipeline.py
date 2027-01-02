from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _utils import add_pipelines_to_path

add_pipelines_to_path()
from pei_pandarinath_nlb_2021 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as nlb,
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


@pytest.mark.parametrize("test_file", [False, True])
def test_event_times_follow_slice(test_file):
    events = {"move_onset_time": 1.5}
    if not test_file:
        events |= {"target_on_time": 0.5, "go_cue_time": 1.0}
    columns = {name: START + offset for name, offset in events.items()}
    trials = nlb.extract_trials(_nwbfile(split=["train", "val", "train"], **columns))
    _check_slice(trials, **events)
