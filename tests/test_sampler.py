import numpy as np
import pytest
import torch

from torch_brain.data import Interval
from torch_brain.datasets import DatasetIndex
from torch_brain.samplers import (
    DistributedEvaluationSamplerWrapper,
    DistributedSamplerWrapper,
    RandomFixedWindowSampler,
    SequentialFixedWindowSampler,
    TrialSampler,
)


# helper
def compare_slice_indices(a, b):
    return (
        (a.recording_id == b.recording_id)
        and np.isclose(a.start, b.start)
        and np.isclose(a.end, b.end)
    )


# helper
def samples_in_sampling_intervals(samples, sampling_intervals):
    for s in samples:
        assert s.recording_id in sampling_intervals
        allowed_intervals = sampling_intervals[s.recording_id]
        if not (
            sum(
                [
                    (s.start >= start) and (s.end <= end)
                    for start, end in zip(
                        allowed_intervals.start, allowed_intervals.end, strict=True
                    )
                ]
            )
            == 1
        ):
            return False

    return True


def test_sequential_sampler():
    sampler = SequentialFixedWindowSampler(
        sampling_intervals={
            "session1": Interval(
                start=np.array([0.0, 3.0]),
                end=np.array([2.0, 4.5]),
            ),
            "session2": Interval(
                start=np.array([0.1, 2.5, 15.0]),
                end=np.array([1.25, 5.0, 18.7]),
            ),
            "session3": Interval(
                start=np.array([1000.0]),
                end=np.array([1002.0]),
            ),
        },
        window_length=1.1,
        step=0.75,
    )
    assert len(sampler) == 18

    s_iter = iter(sampler)
    assert compare_slice_indices(next(s_iter), DatasetIndex("session1", 0.0, 1.1))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session1", 0.75, 1.85))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session1", 0.9, 2.0))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session1", 3.0, 4.1))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session1", 3.4, 4.5))
    #
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 0.1, 1.2))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 0.15, 1.25))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 2.5, 3.6))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 3.25, 4.35))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 3.9, 5.0))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 15.0, 16.1))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 15.75, 16.85))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 16.5, 17.6))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 17.25, 18.35))
    assert compare_slice_indices(next(s_iter), DatasetIndex("session2", 17.6, 18.7))
    #
    assert compare_slice_indices(next(s_iter), DatasetIndex("session3", 1000.0, 1001.1))
    assert compare_slice_indices(
        next(s_iter), DatasetIndex("session3", 1000.75, 1001.85)
    )
    assert compare_slice_indices(next(s_iter), DatasetIndex("session3", 1000.9, 1002.0))


def test_random_sampler():

    sampling_intervals = {
        "session1": Interval(
            start=np.array([0.0, 3.0]),
            end=np.array([2.0, 4.5]),
        ),  # 3
        "session2": Interval(
            start=np.array([0.1, 2.5, 15.0]),
            end=np.array([1.25, 5.0, 18.7]),
        ),  # 7
        "session3": Interval(
            start=np.array([1000.0]),
            end=np.array([1002.0]),
        ),  # 2
    }

    sampler = RandomFixedWindowSampler(
        sampling_intervals=sampling_intervals,
        window_length=1.1,
        seed=42,
    )
    assert len(sampler) == 9

    # sample and check that all indices are within the expected range
    samples = list(sampler)
    assert len(samples) == 9
    assert samples_in_sampling_intervals(samples, sampling_intervals)

    # sample again and check that the indices are different this time
    samples2 = list(sampler)
    assert len(samples) == 9
    for s1 in samples:
        for s2 in samples2:
            assert not compare_slice_indices(s1, s2)

    # Test "index in valid range" when step > window_length
    sampler = RandomFixedWindowSampler(
        sampling_intervals=sampling_intervals,
        window_length=1.1,
        seed=42,
    )
    samples = list(sampler)
    assert samples_in_sampling_intervals(samples, sampling_intervals)

    # Having window_length bigger than any interval should raise an error
    with pytest.raises(ValueError):
        sampler = RandomFixedWindowSampler(
            sampling_intervals=sampling_intervals,
            window_length=5,
            seed=42,
        )

        len(sampler)


def test_trial_sampler():
    sampling_intervals = {
        "session1": Interval(
            start=np.array([0.0, 3.0]),
            end=np.array([2.0, 4.5]),
        ),
        "session2": Interval(
            start=np.array([0.1, 2.5, 15.0]),
            end=np.array([1.25, 5.0, 18.7]),
        ),
        "session3": Interval(
            start=np.array([1000.0, 1002.0]),
            end=np.array([1002.0, 1003.0]),
        ),
    }

    sampler = TrialSampler(
        sampling_intervals=sampling_intervals,
        shuffle=True,
    )
    assert len(sampler) == 7

    # Check that the sampled interval is within the expected range
    samples = list(sampler)
    assert len(samples) == 7
    assert samples_in_sampling_intervals(samples, sampling_intervals)

    # With the same seed, the sampler should always give the same outputs.
    sampler1 = TrialSampler(
        sampling_intervals=sampling_intervals,
        seed=42,
        shuffle=True,
    )
    sampler2 = TrialSampler(
        sampling_intervals=sampling_intervals,
        seed=42,
        shuffle=True,
    )
    samples1 = list(sampler1)
    samples2 = list(sampler2)
    assert compare_slice_indices(samples1[0], samples2[0])

    # There should be that specific slice somewhere
    # (though unlikely to be in position 0).
    matches = []
    for sample in samples1:
        matches.append(
            compare_slice_indices(sample, DatasetIndex("session1", 0.0, 2.0))
        )

    assert len([x for x in matches if x]) == 1 and not matches[0]

    # Do this again, with the sequential sampler
    sampler1 = TrialSampler(sampling_intervals=sampling_intervals, shuffle=False)
    samples1 = list(sampler1)
    assert compare_slice_indices(samples1[0], DatasetIndex("session1", 0.0, 2.0))


def _make_random_fixed_window_sampler(**kwargs):
    return RandomFixedWindowSampler(
        sampling_intervals={
            "session1": Interval(0.0, 50.0),
            "session2": Interval(0.0, 30.5),
        },
        window_length=1.0,
        **kwargs,
    )


def _make_shuffled_trial_sampler(**kwargs):
    starts = np.arange(50.0)
    return TrialSampler(
        sampling_intervals={"session1": Interval(start=starts, end=starts + 1.0)},
        shuffle=True,
        **kwargs,
    )


@pytest.mark.parametrize(
    "make_sampler", [_make_random_fixed_window_sampler, _make_shuffled_trial_sampler]
)
class TestSeedAndSetEpoch:
    def test_ending_epoch_early_does_not_repeat_it(self, make_sampler):
        sampler = make_sampler(seed=42)
        epoch0 = list(sampler)
        epoch1 = list(sampler)
        assert epoch0 != epoch1

        sampler.set_epoch(0)
        next(iter(sampler))  # end epoch 0 early
        assert list(sampler) == epoch1

    def test_different_seeds_give_different_samples(self, make_sampler):
        assert list(make_sampler(seed=0)) != list(make_sampler(seed=1))

    def test_resuming_reproduces_epoch(self, make_sampler):
        sampler = make_sampler(seed=42)
        for _ in range(4):
            samples = list(sampler)

        resumed_sampler = make_sampler(seed=42)
        resumed_sampler.set_epoch(3)
        assert list(resumed_sampler) == samples

    def test_seed_is_independent_of_global_rng(self, make_sampler):
        sampler = make_sampler(seed=42)
        samples = list(sampler)
        torch.rand(1)

        sampler.set_epoch(0)
        rng_state = torch.get_rng_state()
        assert list(sampler) == samples
        assert torch.equal(torch.get_rng_state(), rng_state)

    def test_set_epoch_has_no_effect_without_seed(self, make_sampler):
        sampler = make_sampler()
        torch.manual_seed(42)
        samples = list(sampler)
        sampler.set_epoch(5)
        torch.manual_seed(42)
        assert list(sampler) == samples

    def test_generator_is_deprecated(self, make_sampler):
        with pytest.warns(DeprecationWarning, match="Pass `seed` instead"):
            sampler = make_sampler(generator=torch.Generator().manual_seed(42))
        assert list(sampler) == list(make_sampler(seed=42))
        assert list(sampler) != list(make_sampler(seed=42))

    def test_seed_and_generator_raises(self, make_sampler):
        with pytest.raises(ValueError, match="cannot both be set"):
            make_sampler(seed=42, generator=torch.Generator())


class TestDistributedSamplerWrapper:
    @pytest.mark.parametrize("world_size", [1, 2, 3])
    @pytest.mark.parametrize("drop_last", [True, False])
    def test_splits_samples_across_ranks(self, world_size, drop_last):
        expected = list(_make_random_fixed_window_sampler(seed=42))
        if drop_last:
            expected = expected[: len(expected) // world_size * world_size]

        for rank in range(world_size):
            sampler = DistributedSamplerWrapper(
                _make_random_fixed_window_sampler(seed=42),
                world_size,
                rank,
                drop_last=drop_last,
            )
            samples = list(sampler)
            assert samples == expected[rank::world_size]
            assert len(sampler) == len(samples)

    def test_set_epoch_is_forwarded(self):
        base = _make_random_fixed_window_sampler(seed=42)
        sampler = DistributedSamplerWrapper(
            base, num_replicas=2, rank=0, drop_last=False
        )
        sampler.set_epoch(3)
        iter(sampler)  # must not advance the epoch
        samples = list(sampler)

        base.set_epoch(3)
        assert samples == list(base)[::2]

    def test_set_epoch_when_wrapped_sampler_has_none(self):
        base = torch.utils.data.SequentialSampler(range(4))
        DistributedSamplerWrapper(
            base, num_replicas=2, rank=0, drop_last=False
        ).set_epoch(3)

    def test_raises_without_process_group(self):
        with pytest.raises((ValueError, RuntimeError), match="process group"):
            DistributedSamplerWrapper(
                _make_random_fixed_window_sampler(), drop_last=False
            )


def test_distributed_evaluation_sampler_wrapper_is_deprecated():
    with pytest.warns(DeprecationWarning, match="Use `DistributedSamplerWrapper`"):
        DistributedEvaluationSamplerWrapper(_make_random_fixed_window_sampler())
