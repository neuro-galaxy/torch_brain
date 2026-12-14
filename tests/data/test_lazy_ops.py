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


def test_lazy_ops_end_before_start_is_empty():
    # end_idx < start_idx is clamped to an empty selection
    ops = _LazyOps(start_end_idx=(5, 2))
    assert ops.start_end_idx == (5, 5)
    assert ops.maybe_first_dim() == 0
    assert ops.apply(np.arange(10)).shape == (0,)

    assert _LazyOps(start_end_idx=(2, 8)).narrow_index(4, 1).maybe_first_dim() == 0


def test_lazy_ops_narrow_time_after_narrow_index_raises():
    with pytest.raises(RuntimeError):
        _LazyOps(start_end_idx=(0, 3)).narrow_time(0.0, 1.0)


@pytest.mark.parametrize(
    "ops, lo, hi",
    [
        (_LazyOps(), -1, 2),  # negative start
        (_LazyOps(), 2, -1),  # start > end and negative end
        (_LazyOps(), -2, -1),  # negative start and end
        (_LazyOps(start_end_idx=(2, 5)), 0, 4),  # widens past the selection
        (_LazyOps(mask=np.array([True, False, True])), 0, 3),  # widens past mask
    ],
)
def test_lazy_ops_narrow_index_invalid_raises(ops, lo, hi):
    with pytest.raises(ValueError):
        ops.narrow_index(lo, hi)
