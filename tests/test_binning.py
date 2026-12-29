import numpy as np
import pytest

from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries
from torch_brain.transforms.bin_spikes import BinSpikes
from torch_brain.utils.binning import bin_spikes


class TestBinSpikes:
    def test_num_bins_pads_or_truncates(self, disjoint_domain_spikes_data):
        spikes = disjoint_domain_spikes_data.spikes
        # The middle bin [13, 16) falls in the gap between recordings.
        counts = [[1, 1], [0, 0], [1, 1]]
        for num_bins, right, expected in [
            (None, True, counts),
            (3, True, counts),
            (3, False, counts),
            (2, True, counts[-2:]),
            (2, False, counts[:2]),
            (4, True, [[0, 0]] + counts),
            (4, False, counts + [[0, 0]]),
        ]:
            binned = bin_spikes(spikes, 2, 3.0, right=right, num_bins=num_bins)
            np.testing.assert_array_equal(binned, expected)

    @pytest.mark.parametrize("num_bins", [0, -1])
    @pytest.mark.parametrize("empty", [False, True])
    def test_num_bins_must_be_positive(self, simple_spikes_data, num_bins, empty):
        spikes = simple_spikes_data.spikes
        if empty:
            spikes = spikes.slice(4.0, 5.0)
            assert len(spikes) == 0

        with pytest.raises(ValueError, match="num_bins"):
            bin_spikes(spikes, 2, 1.0, num_bins=num_bins)

    def test_num_bins_must_be_an_integer(self, simple_spikes_data):
        spikes = simple_spikes_data.spikes
        with pytest.raises(TypeError):
            bin_spikes(spikes, 2, 0.1, num_bins=0.3 / 0.1)

        # np.int8 would overflow at num_bins * num_units
        binned = bin_spikes(spikes, 2, 1.0, num_bins=np.int8(127))
        expected = bin_spikes(spikes, 2, 1.0, num_bins=127)
        np.testing.assert_array_equal(binned, expected)

    def test_num_bins_with_no_spikes(self, simple_spikes_data):
        spikes = simple_spikes_data.spikes.slice(4.0, 5.0)
        assert len(spikes) == 0

        binned = bin_spikes(spikes, 2, 1.0, num_bins=3, dtype=np.int16)
        np.testing.assert_array_equal(binned, np.zeros((3, 2)))
        assert binned.dtype == np.int16

    @pytest.mark.parametrize("num_bins", [None, 1])
    def test_max_spikes_clips_before_cast(self, num_bins):
        spikes = IrregularTimeSeries(
            timestamps=[0.5] * 200, unit_index=[0] * 200, domain=Interval(0, 1)
        )
        # 200 would wrap to -56 in np.int8
        binned = bin_spikes(
            spikes, 1, 1.0, max_spikes=3, num_bins=num_bins, dtype=np.int8
        )
        np.testing.assert_array_equal(binned, [[3]])
        assert binned.dtype == np.int8

    @pytest.mark.parametrize("right, expected", [(True, [1, 1, 1]), (False, [2, 0, 1])])
    def test_num_bins_keeps_partial_bins(self, right, expected):
        spikes = IrregularTimeSeries(
            timestamps=[0.2, 0.7, 2.2], unit_index=[0] * 3, domain=Interval(0, 2.5)
        )
        binned = bin_spikes(spikes, 1, 1.0, num_bins=3, right=right)
        np.testing.assert_array_equal(binned[:, 0], expected)

    @pytest.mark.parametrize("right", [True, False])
    @pytest.mark.parametrize("first, rate", [(0, 3), (3, 10), (300_000, 30)])
    def test_num_bins_spikes_on_edges(self, first, rate, right):
        edges = np.arange(first, first + 11) / rate
        spikes = IrregularTimeSeries(
            timestamps=edges[:-1],
            unit_index=[0] * 10,
            domain=Interval(edges[0], edges[-1]),
        )
        binned = bin_spikes(spikes, 1, 1 / rate, num_bins=10, right=right)
        np.testing.assert_array_equal(binned[:, 0], [1] * 10)

    @pytest.mark.parametrize("right", [True, False])
    def test_num_bins_float32_spike_on_edge(self, right):
        # In float32, 100 - 99.9 is just below 0.1
        spikes = IrregularTimeSeries(
            timestamps=np.array([100.0], dtype=np.float32),
            unit_index=[0],
            domain=Interval(99.9, 100.1),
        )
        binned = bin_spikes(spikes, 1, 0.1, num_bins=2, right=right)
        np.testing.assert_array_equal(binned, [[0], [1]])

    @pytest.mark.parametrize("right", [True, False])
    def test_num_bins_spike_just_before_edge(self, right):
        spikes = IrregularTimeSeries(
            timestamps=[0.02 - 1e-6], unit_index=[0], domain=Interval(0, 0.04)
        )
        binned = bin_spikes(spikes, 1, 0.02, num_bins=2, right=right)
        np.testing.assert_array_equal(binned, [[1], [0]])

    @pytest.mark.parametrize("right, expected", [(True, [0, 0, 2]), (False, [2, 0, 0])])
    @pytest.mark.parametrize("timestamps", [[0.0, 1.0], [1.0, 1.0]])
    def test_padding_keeps_spike_at_domain_end(self, timestamps, right, expected):
        # By default, the domain ends at the last spike
        spikes = IrregularTimeSeries(timestamps=timestamps, unit_index=[0, 0])
        binned = bin_spikes(spikes, 1, 1.0, num_bins=3, right=right)
        np.testing.assert_array_equal(binned[:, 0], expected)

    def test_num_bins_domain_end_roundoff(self):
        # (0.4 - 0.1) / 0.1 is just above 3, but the domain only has three bins
        spikes = IrregularTimeSeries(timestamps=[0.1, 0.4], unit_index=[0, 0])
        binned = bin_spikes(spikes, 1, 0.1, num_bins=4, right=False)
        np.testing.assert_array_equal(binned[:, 0], [1, 0, 1, 0])

    @pytest.mark.parametrize("right, expected", [(True, [0, 1]), (False, [1, 0])])
    @pytest.mark.parametrize("bin_size, gap", [(1.0, 0.01), (0.001, 0.0001)])
    def test_num_bins_ignores_spikes_outside_domain(
        self, bin_size, gap, right, expected
    ):
        spikes = IrregularTimeSeries(
            timestamps=[-gap, 0.75 * bin_size, 1.5 * bin_size + gap],
            unit_index=[0] * 3,
            domain=Interval(0, 1.5 * bin_size),
        )
        binned = bin_spikes(spikes, 1, bin_size, num_bins=2, right=right)
        np.testing.assert_array_equal(binned[:, 0], expected)

    @pytest.mark.parametrize(
        "num_bins, expected", [(None, [1, 0]), (2, [1, 0]), (4, [1, 0, 1, 0])]
    )
    def test_bins_start_at_domain_start_by_default(self, num_bins, expected):
        spikes = IrregularTimeSeries(
            timestamps=[0.2, 2.2], unit_index=[0, 0], domain=Interval(0, 2.5)
        )
        binned = bin_spikes(spikes, 1, 1.0, num_bins=num_bins)
        np.testing.assert_array_equal(binned[:, 0], expected)

    def test_num_bins_float32_bin_size(self):
        spikes = IrregularTimeSeries(
            timestamps=np.arange(10) / 10, unit_index=[0] * 10, domain=Interval(0, 1)
        )
        binned = bin_spikes(spikes, 1, np.float32(0.1), num_bins=10, right=True)
        np.testing.assert_array_equal(binned[:, 0], np.ones(10))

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

    @pytest.mark.parametrize(
        "kwargs, expected, expected_start",
        [
            ({}, [2, 1], 10.0),
            ({"right": True}, [2, 1], 10.5),
            ({"num_bins": 4}, [2, 1, 1, 0], 10.0),
            ({"num_bins": 4, "right": True}, [0, 1, 2, 1], 8.5),
            ({"num_bins": 1, "right": True}, [1], 11.5),
        ],
    )
    def test_binning_transform_bin_times(self, kwargs, expected, expected_start):
        data = Data(
            spikes=IrregularTimeSeries(
                timestamps=[10.2, 10.7, 11.2, 12.2],
                unit_index=[0] * 4,
                domain=Interval(10, 12.5),
            ),
            units=ArrayDict(id=np.array(["unit_a"])),
            domain=Interval(10, 12.5),
        )
        binned = BinSpikes(bin_size=1.0, **kwargs)(data).spikes_binned

        np.testing.assert_array_equal(binned.binned_counts[:, 0], expected)
        np.testing.assert_allclose(
            binned.timestamps, expected_start + np.arange(len(expected))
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
