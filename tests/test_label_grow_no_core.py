"""
Clouds of a field without any smoothed core (label_and_grow_features).

When no core is left after the smoothing, the features are the connected areas within the secondary threshold. The pixels beyond the core
threshold belong to them too. Before 2026-12-19 they were left out: a hole in the cloud, and no cloud at all where most of it is that cold.
"""
import numpy as np
import pytest

from pyflextrkr.label_and_grow_features import label_and_grow_features

TB = [225.0, 241.0, 261.0, 261.0]


def run(field, thresholds=TB, pbc="none", **kwargs):
    """Features of a field with 4-km pixels, at least 4 pixels, smoothing over 10 pixels; kwargs: other arguments of the function."""
    config = {"pbc_direction": pbc, "area_method": "fixed", "pixel_radius": 4.0, "pbc_extended_fraction": 0.5, "area_thresh": 64.0}
    return label_and_grow_features(field, 4.0, thresholds, 64.0, 4, 10, 0, config, **kwargs)


def small_cloud(shape=(60, 80), y=20, x=30):
    """Clear sky (290 K) with a cloud of 6 x 6 pixels at 235 K and 2 x 2 pixels at 215 K in its middle: too small for a smoothed core."""
    tb = np.full(shape, 290.0)
    tb[y:y + 6, x:x + 6] = 235.0
    tb[y + 2:y + 4, x + 2:x + 4] = 215.0
    return tb


@pytest.mark.parametrize("growth_method", ["bfs", "edt"])
def test_cold_pixels_are_in_the_cloud(growth_method):
    """The cloud has no hole where Tb is below the core threshold, and its pixel counts are complete."""
    tb = small_cloud()
    out = run(tb, growth_method=growth_method)
    assert out["final_nFeature"] == 1
    np.testing.assert_array_equal(out["final_CoreSecondary_Number"] > 0, tb < 241)
    assert out["final_Core_npix"][0] == 4 and out["final_Secondary_npix"][0] == 32 and out["final_CoreSecondary_npix"][0] == 36


def test_cloud_of_core_pixels_only():
    """A small cloud with every pixel below the core threshold is a cloud."""
    tb = np.full((60, 80), 290.0)
    tb[20:23, 30:33] = 210.0
    out = run(tb)
    assert out["final_nFeature"] == 1 and np.count_nonzero(out["final_CoreSecondary_Number"]) == 9


def test_same_cloud_with_and_without_a_core_elsewhere():
    """A cloud does not depend on whether there is a storm with a core far away in the domain."""
    tb = small_cloud()
    alone = run(tb)["final_CoreSecondary_Number"] > 0
    tb[35:58, 50:78] = 205.0
    with_core = run(tb)["final_CoreSecondary_Number"] > 0
    np.testing.assert_array_equal(alone[:30], with_core[:30])


def test_reflectivity():
    """The same for a field whose core has the high values."""
    dbz = np.zeros((60, 80))
    dbz[20:26, 30:36] = 20.0
    dbz[22:24, 32:34] = 45.0
    out = run(dbz, thresholds=[40.0, 10.0, 5.0, 5.0], core_operator="gt")
    np.testing.assert_array_equal(out["final_CoreSecondary_Number"] > 0, dbz > 10)


@pytest.mark.parametrize("x", [30, 77])
def test_periodic_boundary(x):
    """With a periodic boundary in x the cloud stays at its place, also across the boundary."""
    tb = np.roll(small_cloud(), x - 30, axis=1)
    out = run(tb, pbc="x")
    np.testing.assert_array_equal(out["final_CoreSecondary_Number"] > 0, tb < 241)
    assert out["final_nFeature"] == 1
