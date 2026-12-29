"""Tests of fill_missing_median (pyflextrkr/idclouds_tbpf.py): the filling of missing Tb pixels."""
import numpy as np
import pytest

from pyflextrkr.idclouds_tbpf import fill_missing_median


def test_equals_nanmedian_of_the_window():
    """Every missing pixel gets the median of the valid pixels of its window, also at the domain edges; valid pixels do not change."""
    rng = np.random.default_rng(0)
    field = rng.uniform(190, 320, (40, 50)).astype(np.float32)
    field[rng.random(field.shape) < 0.4] = np.nan
    filled = fill_missing_median(field, 5, chunk=37)
    valid = ~np.isnan(field)
    np.testing.assert_array_equal(filled[valid], field[valid])
    # Loop over the missing pixels: brute-force median of the window, cut at the edges
    for y, x in np.argwhere(~valid):
        box = field[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
        assert filled[y, x] == pytest.approx(np.nanmedian(box), abs=1e-3)
    assert filled.dtype == field.dtype


def test_large_gap_stays_missing_inside():
    """A pixel without any valid pixel in the window stays missing; a field without gaps and an empty field work."""
    field = np.full((20, 20), 250.0)
    field[5:14, 5:14] = np.nan
    filled = fill_missing_median(field, 5)
    # The outer two pixels of the 9 x 9 gap are filled, its 5 x 5 center is not
    assert np.isnan(filled).sum() == 25 and np.isnan(filled[7:12, 7:12]).all()
    np.testing.assert_array_equal(fill_missing_median(np.ones((4, 4)), 5), np.ones((4, 4)))
    assert np.isnan(fill_missing_median(np.full((6, 6), np.nan), 5)).all()
