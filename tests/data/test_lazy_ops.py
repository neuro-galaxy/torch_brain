import numpy as np
import pytest

from torch_brain.data._lazy_ops import _LazyOps

# Testing some code-paths that don't easily occur in natural
# use of LazyIrregularTimeseries or LazyInterval


def test_lazy_ops_maybe_first_dim():
    assert _LazyOps().maybe_first_dim() is None
    assert _LazyOps(start_end_idx=(2, 5)).maybe_first_dim() == 3
    mask = np.array([True, False, True])
    assert _LazyOps(start_end_idx=(2, 5), mask=mask).maybe_first_dim() == 2


def test_lazy_ops_narrow_time_after_narrow_index_raises():
    with pytest.raises(RuntimeError):
        _LazyOps(start_end_idx=(0, 3)).narrow_time(0.0, 1.0)
