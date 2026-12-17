import numpy as np
import pytest

from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries
from torch_brain.transforms.bin_spikes import BinSpikes
from torch_brain.utils.binning import bin_spikes


class TestBinSpikes:
    def test_num_bins_pads_or_truncates(
        self, disjoint_domain_spikes_data: Data
    ) -> None:
        spikes = disjoint_domain_spikes_data.spikes
        # The middle bin [13, 16) falls in the gap between recordings.
        counts = [[1, 1], [0, 0], [1, 1]]
        for num_bins, right, expected in [
            (None, True, counts),
            (2, True, counts[-2:]),
            (2, False, counts[:2]),
            (4, True, [[0, 0]] + counts),
            (4, False, counts + [[0, 0]]),
        ]:
            binned = bin_spikes(spikes, 2, 3.0, right=right, num_bins=num_bins)
            np.testing.assert_array_equal(binned, expected)

    @pytest.mark.parametrize("num_bins", [0, -1])
    @pytest.mark.parametrize("empty", [False, True])
    def test_num_bins_must_be_positive(
        self, simple_spikes_data: Data, num_bins: int, empty: bool
    ) -> None:
        spikes = simple_spikes_data.spikes
        if empty:
            spikes = spikes.slice(4.0, 5.0)
            assert len(spikes) == 0

        with pytest.raises(ValueError, match="num_bins"):
            bin_spikes(spikes, 2, 1.0, num_bins=num_bins)

    def test_num_bins_with_no_spikes(self, simple_spikes_data: Data) -> None:
        spikes = simple_spikes_data.spikes.slice(4.0, 5.0)
        assert len(spikes) == 0

        binned = bin_spikes(spikes, 2, 1.0, num_bins=3, dtype=np.dtype(np.int16))
        np.testing.assert_array_equal(binned, np.zeros((3, 2)))
        assert binned.dtype == np.int16

    def test_num_bins_decimal_edges(self) -> None:
        spikes = IrregularTimeSeries(
            timestamps=np.arange(10) / 10, unit_index=[0] * 10, domain=Interval(0, 1)
        )
        for right in (True, False):
            binned = bin_spikes(spikes, 1, 0.1, right=right, num_bins=10)
            np.testing.assert_array_equal(binned[:, 0], [1] * 10)

    def test_num_bins_nonzero_start(self) -> None:
        spikes = IrregularTimeSeries(
            timestamps=[0.3], unit_index=[0], domain=Interval(0.3, 0.4)
        )
        np.testing.assert_array_equal(bin_spikes(spikes, 1, 0.1, num_bins=1), [[1]])

    def test_padding_keeps_spikes_in_last_bin(self) -> None:
        spikes = IrregularTimeSeries(timestamps=[0.9, 1.0], unit_index=[0, 0])
        # Both spikes fall in the last 100 ms, including the inferred end at 1 s.
        for n in (1, 20):
            binned = bin_spikes(spikes, 1, 0.1, num_bins=n)
            np.testing.assert_array_equal(binned[:, 0], [0] * (n - 1) + [2])

    def test_num_bins_after_slice(self) -> None:
        spikes = IrregularTimeSeries(
            timestamps=np.array([0.0, 0.8], dtype=np.float32), unit_index=[0, 0]
        )
        binned = bin_spikes(spikes.slice(0.2, 1.0), 1, 1.0, num_bins=1)
        np.testing.assert_array_equal(binned, [[1]])

    def test_bin_data(self):
        spikes = IrregularTimeSeries(
            timestamps=np.array([0, 0, 1, 1, 2, 3, 4, 4.5, 6, 7, 8, 9]),
            unit_index=np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            domain=Interval(0, 10),
        )
        binned_data = bin_spikes(spikes, num_units=2, bin_size=1.0, right=True)

        expected = np.array(
            [
                [1, 1, 1, 1, 2, 0, 1, 1, 1, 1],  # unit_0
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)
        assert binned_data.dtype == np.int32

        # test with np.float32
        binned_data = bin_spikes(
            spikes, num_units=2, bin_size=1.0, right=True, dtype=np.float32
        )
        assert binned_data.dtype == np.float32

        # larger bin size
        spikes = IrregularTimeSeries(
            timestamps=np.array([0, 0, 0.34, 2, 2.1, 3, 4, 4.1, 6, 7, 8, 9]),
            unit_index=np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            domain=Interval(0, 10),
        )
        binned_data = bin_spikes(spikes, num_units=2, bin_size=3.0, right=True)

        expected = np.array(
            [
                [2, 3, 3],  # unit_0
                [1, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)

        # bin size 2.5
        binned_data = bin_spikes(spikes, num_units=2, bin_size=2.5, right=True)

        expected = np.array(
            [
                [3, 3, 2, 2],  # unit_0
                [2, 0, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)

        # align to the left
        binned_data = bin_spikes(spikes, num_units=2, bin_size=3.0, right=False)
        expected = np.array(
            [
                [3, 3, 3],
                [2, 0, 0],
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)

        # multiple units
        spikes = IrregularTimeSeries(
            timestamps=np.array(
                [0.01, 0.015, 0.1, 0.2, 0.3, 0.35, 0.5, 0.61, 0.7, 0.83, 0.91]
            ),
            unit_index=np.array([0, 1, 2, 3, 2, 2, 1, 0, 0, 1, 2]),
            domain=Interval(0.0, 1.0),
        )
        binned_data = bin_spikes(spikes, num_units=4, bin_size=0.1, right=True)

        expected = np.array(
            [
                [1, 0, 0, 0, 0, 0, 1, 1, 0, 0],  # unit_0
                [1, 0, 0, 0, 0, 1, 0, 0, 1, 0],  # unit_1
                [0, 1, 0, 2, 0, 0, 0, 0, 0, 1],  # unit_2
                [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],  # unit_3
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)

        # test max_spikes
        spikes = IrregularTimeSeries(
            timestamps=np.array(
                [0, 0, 1, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 2, 3, 4, 4.5, 6, 7, 8, 9]
            ),
            unit_index=np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            domain=Interval(0, 10),
        )
        binned_data = bin_spikes(
            spikes, num_units=2, bin_size=1.0, right=True, max_spikes=3
        )

        expected = np.array(
            [
                [1, 1, 1, 1, 2, 0, 1, 1, 1, 1],  # unit_0
                [1, 3, 0, 0, 0, 0, 0, 0, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T
        assert binned_data.shape == expected.shape
        np.testing.assert_allclose(binned_data, expected)
        assert binned_data.dtype == np.int32

        # fix numerical instability
        # Duration is intended to be exactly 1.0, but represented with
        # floating-point error.
        for base in [0.0, 1e3, 1e6]:
            ts = base + np.array(
                [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.9999999]
            )
            spikes = IrregularTimeSeries(
                timestamps=ts, unit_index=np.zeros(10, dtype=int), domain="auto"
            )

            binned_data = bin_spikes(spikes, num_units=1, bin_size=0.1)

            expected = np.array(
                [
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # unit_0
                ],
                dtype=np.int32,
            ).T

            assert binned_data.shape == expected.shape
            np.testing.assert_allclose(binned_data, expected)


@pytest.fixture
def simple_spikes_data():
    """Creates a simple 2-unit dataset for binning verification."""
    timestamps = np.array([0.5, 1.5, 2.5, 0.5, 0.6])
    unit_index = np.array([0, 0, 0, 1, 1])

    data = Data(
        spikes=IrregularTimeSeries(
            timestamps=timestamps,
            unit_index=unit_index,
            domain=Interval(0, 3),
        ),
        units=ArrayDict(
            id=np.array(["unit_a", "unit_b"]),
        ),
        domain=Interval(0, 3),
    )
    return data


@pytest.fixture
def disjoint_domain_spikes_data():
    """Creates a 2-unit dataset with disjoint spike-domain intervals."""
    return Data(
        spikes=IrregularTimeSeries(
            timestamps=np.array([10.2, 10.6, 16.1, 18.9]),
            unit_index=np.array([0, 1, 1, 0]),
            domain=Interval(
                start=np.array([10.0, 16.0]),
                end=np.array([12.0, 19.0]),
            ),
        ),
        units=ArrayDict(id=np.array(["unit_a", "unit_b"])),
        domain=Interval(10.0, 19.0),
    )


class TestBinSpikesTransform:
    def test_binning_transform_basic(self, simple_spikes_data):
        bin_size = 1.0
        transform = BinSpikes(bin_size=bin_size)

        data_t = transform(simple_spikes_data)

        # Check if the new attribute was created
        assert hasattr(data_t, "spikes_binned")

        # Verify the spikes_binned created
        expected_binned = np.array(
            [
                [1, 1, 1],  # unit_0
                [2, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T

        np.testing.assert_array_equal(
            data_t.spikes_binned.binned_counts, expected_binned
        )

    def test_binning_transform_custom_attr_names(self, simple_spikes_data):
        # Test that it respects different attribute names
        # (e.g., if spikes are under 'lfp_spikes' instead of 'spikes')
        simple_spikes_data.lfp_spikes = simple_spikes_data.spikes
        del simple_spikes_data.spikes

        transform = BinSpikes(
            spikes_attribute="lfp_spikes", units_attribute="units", bin_size=1.0
        )

        data_t = transform(simple_spikes_data)

        assert hasattr(data_t, "lfp_spikes_binned")
        assert data_t.lfp_spikes_binned.binned_counts.shape == (3, 2)

    def test_binning_transform_disjoint_domain_keeps_absolute_timestamps(
        self, disjoint_domain_spikes_data
    ):
        data_t = BinSpikes(bin_size=1.0)(disjoint_domain_spikes_data)

        # BinSpikes currently flattens disjoint spike domains to one regular series.
        assert len(data_t.spikes_binned.domain) == 1
        np.testing.assert_allclose(data_t.spikes_binned.domain.start, np.array([10.0]))
        np.testing.assert_allclose(
            data_t.spikes_binned.timestamps, np.arange(10.0, 19.0)
        )

        expected_binned = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0, 1],  # unit_0
                [1, 0, 0, 0, 0, 0, 1, 0, 0],  # unit_1
            ],
            dtype=np.int32,
        ).T
        np.testing.assert_array_equal(
            data_t.spikes_binned.binned_counts, expected_binned
        )
