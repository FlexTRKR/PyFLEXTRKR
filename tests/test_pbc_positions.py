"""
Tests of the positions at a periodic boundary: the continuity of the mean position along a track (trackstats_driver) and the PF positions on
the side of the mean position of their cloud (ftfunctions.anchor_to_reference, matchtbpf_rows).

The bug these tests are for (fixed 2026-12): an hour without a PF hid the crossing back over the date line, the +-360 degrees of the crossing
before it stayed on and the next ones were added (pf_lon of -545 to 555 degrees in SCREAM Cess2, -900 to 918 in the global IMERG data set).
"""
import numpy as np
import pytest
import xarray as xr

from pyflextrkr.ftfunctions import anchor_to_reference, fill_reference_gaps, periodic_domain_size
from pyflextrkr.matchtbpf_rows import pbc_periods
from pyflextrkr.trackstats_driver import adjust_position_continuous_simple, adjust_sparse_positions

NAN = np.nan


def wrap(x, low, period):
    """Positions in [low, low + period)."""
    return (np.asarray(x) - low) % period + low


# ---------------------------------------------------------------------------
# adjust_position_continuous_simple (meanlon, meanlat)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("low, period", [(-180.0, 360.0), (0.0, 360.0), (0.0, 12.8)])
def test_a_track_that_meanders_over_the_boundary_is_continuous_also_with_gaps(low, period):
    rng = np.random.default_rng(1)
    # A random walk around the boundary (steps much smaller than the domain), wrapped into the domain, with missing hours
    true = low + period + np.cumsum(rng.normal(0, 0.02 * period, 200)) * 0.5
    raw = wrap(true, low, period)
    raw[rng.random(200) < 0.4] = NAN
    out, adjusted = adjust_position_continuous_simple(raw, 0.5 * period, 0.5)
    ok = np.isfinite(raw)
    assert adjusted and np.array_equal(np.isfinite(out), ok)
    offset = (out - true)[ok]
    np.testing.assert_allclose(offset, offset[0], atol=1e-9 * period)        # the same whole period for the whole track


def test_the_offset_is_taken_back_when_the_crossing_back_is_hidden_by_a_gap():
    out, _ = adjust_position_continuous_simple(np.array([179.0, -179.0, NAN, 179.0, NAN, -179.0]), 180.0, 0.5)
    np.testing.assert_allclose(out, [179.0, 181.0, NAN, 179.0, NAN, 181.0])


def test_a_series_without_a_crossing_is_returned_bit_for_bit():
    raw = np.array([10.1, NAN, 10.3, 9.9], dtype=np.float32)
    out, adjusted = adjust_position_continuous_simple(raw, 180.0, 0.5)
    assert not adjusted and out.dtype == np.float32 and np.array_equal(out, raw, equal_nan=True)


def test_a_position_of_exactly_zero_is_a_position():
    data = np.array([0.9, 0.0, -0.4, 0.0], dtype=np.float32)
    flags = adjust_sparse_positions(data, np.array([0, 3, 3, 4]), 180.0, 0.5)
    assert np.array_equal(data, np.array([0.9, 0.0, -0.4, 0.0], dtype=np.float32)) and not flags.any()


# ---------------------------------------------------------------------------
# The helpers of the PF positions
# ---------------------------------------------------------------------------
def test_the_period_is_the_number_of_cells_times_the_cell_size():
    assert periodic_domain_size(-179.95, 179.95, 3600) == pytest.approx(360.0)
    assert periodic_domain_size(0.05, 12.75, 128) == pytest.approx(12.8)
    assert periodic_domain_size(3.0, 3.0, 1) == 0.0


@pytest.mark.parametrize("low, period", [(-180.0, 360.0), (0.0, 360.0), (0.0, 12.8)])
def test_every_value_is_within_half_a_period_of_its_reference_and_the_same_position(low, period):
    rng = np.random.default_rng(2)
    reference = low + period * rng.uniform(-1.5, 2.5, 500)                  # tracks that went around the domain
    true = reference + period * rng.uniform(-0.3, 0.3, 500)
    raw = wrap(true, low, period)
    raw[::7] = NAN
    out = anchor_to_reference(raw, reference, period)
    ok = np.isfinite(raw)
    np.testing.assert_allclose(out[ok], true[ok], atol=1e-9 * period)
    assert np.array_equal(np.isfinite(out), ok)


def test_values_on_the_right_side_and_values_without_a_reference_are_not_touched():
    values = np.array([[179.3, NAN], [-12.345678, 5.0]], dtype=np.float32)
    out = anchor_to_reference(values, np.array([175.0, NAN])[:, None], 360.0)
    assert out.dtype == np.float32 and np.array_equal(out, values, equal_nan=True)


def test_the_gaps_of_the_reference_are_filled_inside_each_track():
    filled = fill_reference_gaps(np.array([NAN, 1.0, NAN, 3.0, NAN, NAN, 7.0]), np.array([0, 4, 6, 6, 7]))
    np.testing.assert_array_equal(filled, [1.0, 1.0, 1.0, 3.0, NAN, NAN, 7.0])


@pytest.mark.parametrize("direction, keys", [("x", {"lon"}), ("y", {"lat"}), ("both", {"lon", "lat"}), ("none", set())])
def test_only_the_periodic_directions_have_a_period(tmp_path, direction, keys):
    # float32 coordinates as in a file: rounded from exact values (np.arange in float32 would accumulate the error of the step)
    lon, lat = np.meshgrid((-179.95 + 0.1 * np.arange(3600)).astype(np.float32), (0.05 + 0.1 * np.arange(128)).astype(np.float32))
    name = str(tmp_path / "cloudid.nc")
    xr.Dataset({"longitude": (["lat", "lon"], lon), "latitude": (["lat", "lon"], lat)}).to_netcdf(name)
    periods = pbc_periods(name, direction)
    assert set(periods) == keys
    for key, value in periods.items():
        assert value == pytest.approx({"lon": 360.0, "lat": 12.8}[key], rel=1e-6)
