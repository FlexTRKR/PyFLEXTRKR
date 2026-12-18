"""
Tests of the minimum feature sizes and km boxes on lat/lon grids (area_method 'latlon').

Covers:
  - ft_utilities.local_min_npix / remove_features_below_local_min: minimum pixel count of each feature from its own mean
    pixel area (matchtbpf_func / matchtbradar_func PFs and convective cores);
  - steiner_func.remove_small_regions / mod_steiner_classification with pixel_area (min_corearea, min_cellarea);
  - trackpcp_func: km boxes from the local grid steps (local_box_sizes, local_box_mean_max with (sy, sx) boxes), local PF
    minimum area in precip_features, cluster area / volume from the area of each pixel (trackpcp_metrics_block).

With a uniform pixel area every new path must give the result of the old one (backward compatibility of 'fixed').
"""
import numpy as np
import pytest
from scipy import ndimage

from pyflextrkr.ft_utilities import (
    local_min_npix, remove_features_below_local_min, compute_grid_area, compute_grid_step_vectors,
)
from pyflextrkr.ftfunctions import sort_renumber
from pyflextrkr.steiner_func import remove_small_regions, mod_steiner_classification, make_dilation_step_func
from pyflextrkr import trackpcp_func as F
from pyflextrkr.trackpcp_driver import grid_step_lengths


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def regular_latlon(lat0, lat1, lon0, lon1, step):
    """
    2D latitude and longitude of a regular grid (lat increasing along y).

    Args:
        lat0, lat1, lon0, lon1: float
            Bounds of the grid centres [degrees] (inclusive of lat0/lon0).
        step: float
            Grid spacing [degrees].

    Returns:
        lat2d, lon2d: np.ndarray (2D)
    """
    lat = np.arange(lat0, lat1, step)
    lon = np.arange(lon0, lon1, step)
    lon2d, lat2d = np.meshgrid(lon, lat)
    return lat2d, lon2d


def square_blob(shape, y, x, h, w, value=1):
    """
    Field of zeros with one h x w rectangle of value at (y, x).

    Args:
        shape: tuple
            Field shape.
        y, x: int
            Origin of the rectangle.
        h, w: int
            Size of the rectangle.
        value: int, default=1
            Value of the rectangle.

    Returns:
        field: np.ndarray (int)
    """
    f = np.zeros(shape, dtype=int)
    f[y:y + h, x:x + w] = value
    return f


# ----------------------------------------------------------------------------------------------------------------------
# ft_utilities.local_min_npix / remove_features_below_local_min
# ----------------------------------------------------------------------------------------------------------------------
class TestLocalMinNpix:
    """Minimum pixel count per feature from its own mean pixel area."""

    def test_uniform_area_equals_one_conversion(self):
        """Uniform area: every label gets ceil / trunc of min_area / A."""
        labels = np.zeros((20, 20), dtype=int)
        labels[1:4, 1:4] = 1
        labels[10:15, 10:12] = 3            # label 2 missing (gap)
        area = np.full(labels.shape, 7.3)
        for rounding, conv in (("ceil", np.ceil), ("floor", np.trunc)):
            min_npix, npix = local_min_npix(labels, area, 50.0, rounding=rounding)
            assert min_npix[0] == 0
            assert min_npix[1] == min_npix[3] == int(conv(50.0 / 7.3))
            assert npix[1] == 9 and npix[2] == 0 and npix[3] == 10

    def test_each_label_uses_its_own_area(self):
        """Two labels on pixels of 10 and 5 km^2: 100 km^2 is 10 and 20 pixels."""
        labels = np.zeros((10, 10), dtype=int)
        labels[0:2, 0:2] = 1
        labels[6:8, 6:8] = 2
        area = np.full(labels.shape, 10.0)
        area[5:, :] = 5.0
        min_npix, _ = local_min_npix(labels, area, 100.0)
        assert min_npix[1] == 10 and min_npix[2] == 20

    def test_nan_area_left_out(self):
        """NaN pixel areas are left out of the mean; a label of only NaN areas uses the map mean."""
        labels = np.zeros((6, 6), dtype=int)
        labels[0, 0:3] = 1
        labels[5, 5] = 2
        area = np.full(labels.shape, 4.0)
        area[0, 0] = np.nan
        area[5, 5] = np.nan
        min_npix, _ = local_min_npix(labels, area, 10.0)
        assert min_npix[1] == 3                     # ceil(10 / 4)
        assert min_npix[2] == 3                     # map nanmean is 4

    def test_bad_rounding(self):
        """Unknown rounding raises."""
        with pytest.raises(ValueError):
            local_min_npix(np.ones((2, 2), int), np.ones((2, 2)), 1.0, rounding="round")

    def test_remove_matches_sort_renumber_on_uniform_area(self):
        """Uniform area: removal then sort_renumber(min 0) keeps the labels of sort_renumber(ceil(min_area / A))."""
        rng = np.random.default_rng(0)
        labels, _ = ndimage.label(rng.random((80, 80)) > 0.6)
        area = np.full(labels.shape, 100.0)
        thresh = 648.0
        ref, ref_npix = sort_renumber(labels, int(np.ceil(thresh / 100.0)))
        filt = remove_features_below_local_min(labels, area, thresh, rounding="ceil", strict=True)
        new, new_npix = sort_renumber(filt, 0)
        np.testing.assert_array_equal(new, ref)
        np.testing.assert_array_equal(new_npix, ref_npix)

    def test_strict_and_not_strict(self):
        """A feature of exactly the minimum pixel count is removed with strict=True, kept with strict=False."""
        labels = square_blob((10, 10), 2, 2, 2, 3)      # 6 pixels
        area = np.full(labels.shape, 10.0)               # 60 km^2 -> min 6 pixels
        assert remove_features_below_local_min(labels, area, 60.0, strict=True).max() == 0
        assert remove_features_below_local_min(labels, area, 60.0, strict=False).max() == 1

    def test_input_not_changed(self):
        """The label map passed in is not changed."""
        labels = square_blob((10, 10), 2, 2, 2, 2)
        before = labels.copy()
        remove_features_below_local_min(labels, np.ones(labels.shape), 100.0)
        np.testing.assert_array_equal(labels, before)

    def test_latitude_dependence_on_imerg_grid(self):
        """0.1 deg grid: a 7 pixel PF passes 648 km^2 (> ceil) near the equator but not at 50 N."""
        lat2d, lon2d = regular_latlon(-5.0, 60.0, 0.0, 2.0, 0.1)
        area = compute_grid_area(lat2d, lon2d)
        labels = np.zeros(lat2d.shape, dtype=int)
        iy_eq = int(np.argmin(np.abs(lat2d[:, 0] - 0.0)))
        iy_50 = int(np.argmin(np.abs(lat2d[:, 0] - 50.0)))
        labels[iy_eq, 2:9] = 1                           # 7 pixels at the equator (~123 km^2 each)
        labels[iy_50, 2:9] = 2                           # 7 pixels at 50 N (~79 km^2 each)
        min_npix, npix = local_min_npix(labels, area, 648.0)
        assert min_npix[1] == 6 and min_npix[2] == 9
        out = remove_features_below_local_min(labels, area, 648.0)
        assert set(np.unique(out)) == {0, 1}


# ----------------------------------------------------------------------------------------------------------------------
# steiner_func: minimum core / cell areas with pixel_area
# ----------------------------------------------------------------------------------------------------------------------
class TestSteinerLocalArea:
    """remove_small_regions and mod_steiner_classification with a 2D pixel area."""

    def test_remove_small_regions_uniform_equals_npix(self):
        """Uniform area dx*dy: the area path removes the same regions as min_npix = int(min_area / A)."""
        rng = np.random.default_rng(1)
        field = (rng.random((60, 60)) > 0.55).astype(int)
        a = field.copy()
        b = field.copy()
        remove_small_regions(a, int(20.0 / 9.0))
        remove_small_regions(b, 999, pixel_area=np.full(field.shape, 9.0), min_area=20.0)
        np.testing.assert_array_equal(a, b)

    def test_remove_small_regions_local(self):
        """Two 9-pixel cores, min 81 km^2: kept on 9 km^2 pixels (9 needed), removed on 8 km^2 pixels (int(81 / 8) = 10 needed)."""
        field = square_blob((20, 20), 1, 1, 3, 3) + square_blob((20, 20), 12, 12, 3, 3)
        area = np.full(field.shape, 9.0)
        area[10:, :] = 8.0                                # int(81 / 8) = 10 pixels needed
        remove_small_regions(field, 0, pixel_area=area, min_area=81.0)
        assert field[1:4, 1:4].all() and not field[12:15, 12:15].any()

    def test_mod_steiner_pixel_area_none_and_uniform_identical(self):
        """mod_steiner_classification: pixel_area None and uniform dx*dy give identical outputs."""
        rng = np.random.default_rng(2)
        refl = ndimage.gaussian_filter(rng.random((80, 90)) * 60.0, 1.5) + 10.0
        refl[20:26, 30:36] = 55.0
        refl[50:52, 60:62] = 52.0
        good = np.ones(refl.shape, dtype=int)
        types = {'NO_SURF_ECHO': 1, 'WEAK_ECHO': 2, 'STRATIFORM': 3, 'CONVECTIVE': 4}
        bkg_bin, conv_rad_bin = make_dilation_step_func(25, 40, 5, 1, 1, 5)
        kw = dict(bkg_rad=11000, minZdiff=8, absConvThres=40, truncZconvThres=45, weakEchoThres=15,
                  bkg_bin=bkg_bin, conv_rad_bin=conv_rad_bin, min_corearea=6.0, min_cellarea=20.0,
                  remove_smallcores=True, remove_smallcells=True)
        r0 = mod_steiner_classification(types, refl, good, 1000.0, 1000.0, **kw)
        r1 = mod_steiner_classification(types, refl, good, 1000.0, 1000.0, pixel_area=np.full(refl.shape, 1.0), **kw)
        for key in ("sclass", "score", "score_dilate"):
            np.testing.assert_array_equal(r0[key], r1[key])

    def test_mod_steiner_small_pixels_remove_more(self):
        """Pixels of 0.8 km^2 (dx*dy says 1 km^2): a 6-pixel core (4.8 km^2) fails min_corearea 6 only with pixel_area."""
        refl = np.full((60, 60), 20.0)
        refl[20:22, 20:23] = 55.0                          # 6-pixel core
        good = np.ones(refl.shape, dtype=int)
        types = {'NO_SURF_ECHO': 1, 'WEAK_ECHO': 2, 'STRATIFORM': 3, 'CONVECTIVE': 4}
        bkg_bin, conv_rad_bin = make_dilation_step_func(25, 40, 5, 1, 1, 5)
        kw = dict(bkg_rad=11000, minZdiff=8, absConvThres=40, truncZconvThres=45, weakEchoThres=15,
                  bkg_bin=bkg_bin, conv_rad_bin=conv_rad_bin, min_corearea=6.0, remove_smallcores=True)
        r0 = mod_steiner_classification(types, refl, good, 1000.0, 1000.0, **kw)
        r1 = mod_steiner_classification(types, refl, good, 1000.0, 1000.0, pixel_area=np.full(refl.shape, 0.8), **kw)
        assert r0["score"].sum() == 6
        assert r1["score"].sum() == 0


# ----------------------------------------------------------------------------------------------------------------------
# trackpcp_func: km boxes, PF minimum area, cluster area
# ----------------------------------------------------------------------------------------------------------------------
class TestTrackpcpLatlon:
    """Local metrics of trackpcp on lat/lon grids."""

    def test_odd_box_pixels(self):
        """Odd pixel count closest to L / step, at least 1."""
        assert F.odd_box_pixels(45.0, 3.0) == 15
        assert F.odd_box_pixels(15.0, 3.0) == 5
        assert F.odd_box_pixels(99.0, 10.0) == 11          # round(9.9) = 10 -> 11
        assert F.odd_box_pixels(1.0, 10.0) == 1

    def test_local_box_sizes_uniform(self):
        """No step_len: the square sizes of static['boxes']."""
        static = {"boxes": [("15km", 5), ("45km", 15)]}
        assert F.local_box_sizes(static, np.array([3]), np.array([4])) == [5, 15]

    def test_local_box_sizes_latlon(self):
        """0.1 deg grid at 60 N: a 99 km box is ~9 pixels in y and ~17-19 in x (x step ~5.6 km)."""
        lat2d, lon2d = regular_latlon(55.0, 65.0, 0.0, 5.0, 0.1)
        static = {"boxes": [("99km", 11)], "box_km": [("99km", 99.0)], "step_len": grid_step_lengths(lat2d, lon2d)}
        iy = np.array([50, 50]); ix = np.array([20, 22])
        (sy, sx), = F.local_box_sizes(static, iy, ix)
        lx = static["step_len"][0][50, 21]; ly = static["step_len"][1][50, 21]
        assert sy == F.odd_box_pixels(99.0, ly) and sx == F.odd_box_pixels(99.0, lx)
        assert sy == 9 and sx in (17, 19)

    def test_grid_step_lengths_match_area(self):
        """lx * ly equals the grid area of a regular lat/lon grid (no rotation)."""
        lat2d, lon2d = regular_latlon(-60.0, 60.0, 10.0, 12.0, 0.5)
        lx, ly = grid_step_lengths(lat2d, lon2d)
        np.testing.assert_allclose(lx * ly, compute_grid_area(lat2d, lon2d), rtol=1e-5)

    def test_local_box_mean_max_tuple_equals_int(self):
        """A (s, s) box gives the same result as s."""
        rng = np.random.default_rng(3)
        patch = rng.random((30, 41)).astype(np.float32)
        assert F.local_box_mean_max(patch, [7]) == F.local_box_mean_max(patch, [(7, 7)])

    def test_local_box_mean_max_rectangle(self):
        """A 3 x 9 block of ones: the (3, 9) box mean max is 1, the 9 x 9 box is 1/3."""
        patch = np.zeros((20, 30), dtype=np.float32)
        patch[5:8, 10:19] = 1.0
        rect, sq = F.local_box_mean_max(patch, [(3, 9), 9])
        assert rect == pytest.approx(1.0) and sq == pytest.approx(1.0 / 3.0)

    def test_precip_features_local_min_area(self):
        """PF of 7 pixels at 50 N on a 0.1 deg grid: kept with min_npix 7, removed with min_area 648 km^2 (9 pixels)."""
        lat2d, lon2d = regular_latlon(45.0, 55.0, 0.0, 3.0, 0.1)
        area = compute_grid_area(lat2d, lon2d)
        iy = int(np.argmin(np.abs(lat2d[:, 0] - 50.0)))
        y0, x0, h, w = iy - 2, 2, 5, 12
        rain = np.zeros((h, w), dtype=np.float32)
        rain[2, 2:9] = 5.0
        swath = np.ones((h, w), dtype=bool)
        conv = np.zeros((h, w), dtype=bool)
        common = (rain, swath, conv, y0, x0, lon2d, lat2d, area, 10.0, 1.0, 10.0, 3)
        kept = F.precip_features(*common, 7, shape_km=True)
        removed = F.precip_features(*common, 7, shape_km=True, min_area=648.0)
        assert kept["pf_npf"][0] == 1 and removed["pf_npf"][0] == 0
        # scalar pixel area: min_area is ignored, min_npix decides (old behaviour)
        scalar = F.precip_features(rain, swath, conv, y0, x0, lon2d, lat2d, 100.0, 10.0, 1.0, 10.0, 3, 7,
                                   min_area=648.0)
        assert scalar["pf_npf"][0] == 1

    def _metrics(self, area, step_len, lat2d):
        """
        trackpcp_metrics_block of one track: a 4 x 4 cluster of 20 mm at 50 N plus 1 mm around it.

        Args:
            area: float or np.ndarray
                Pixel area [km^2].
            step_len: tuple or None
                Grid-step lengths (lat/lon grid) or None.
            lat2d: np.ndarray
                Latitude of the grid (for the grid shape).

        Returns:
            metrics: dict of arrays (one value per metric).
        """
        ny, nx = lat2d.shape
        iy = int(np.argmin(np.abs(lat2d[:, 0] - 50.0)))
        yy, xx = np.meshgrid(np.arange(iy - 4, iy + 4), np.arange(3, 11), indexing="ij")
        accum = np.ones(yy.shape, dtype=np.float32)
        accum[2:6, 2:6] = 20.0
        pix = (yy * nx + xx).ravel().astype(np.int32)
        task = {"tracks": np.array([1], np.int32), "offsets": np.array([0, pix.size]), "pix": pix,
                "accum": accum.ravel()}
        static = {"nx": nx, "pixel_area": area, "boxes": [("45km", 5)], "accum_thresholds": [10.0],
                  "cluster_thresh": 10.0, "box_km": [("45km", 45.0)], "step_len": step_len}
        return F.trackpcp_metrics_block(task, static)["metrics"]

    def test_cluster_area_exact_on_latlon(self):
        """Lat/lon grid: cluster area is the sum of the 16 pixel areas, volume the sum of depth x area."""
        lat2d, lon2d = regular_latlon(45.0, 55.0, 0.0, 3.0, 0.1)
        area = compute_grid_area(lat2d, lon2d)
        m = self._metrics(area, grid_step_lengths(lat2d, lon2d), lat2d)
        iy = int(np.argmin(np.abs(lat2d[:, 0] - 50.0)))
        a16 = area[iy - 2:iy + 2, 5:9]
        assert m["cluster_area_km2"][0] == pytest.approx(a16.sum(), rel=1e-6)
        assert m["cluster_vol_1e6m3"][0] == pytest.approx((20.0 * a16).sum() * 1e-3, rel=1e-6)
        assert m["area_ge10mm_km2"][0] == pytest.approx(a16.sum(), rel=1e-6)

    def test_cluster_area_uniform_unchanged(self):
        """Scalar area: cluster area is npix x area (old formula)."""
        lat2d, _ = regular_latlon(45.0, 55.0, 0.0, 3.0, 0.1)
        m = self._metrics(100.0, None, lat2d)
        assert m["cluster_area_km2"][0] == pytest.approx(1600.0)
        assert m["cluster_vol_1e6m3"][0] == pytest.approx(16 * 20.0 * 100.0 * 1e-3)

    def test_local_depth_box_latlon_vs_square(self):
        """At 50 N a 45 km box is 5 x 7 pixels: the 4 x 4 cluster fills less of it than of the 5 x 5 square box."""
        lat2d, lon2d = regular_latlon(45.0, 55.0, 0.0, 3.0, 0.1)
        area = compute_grid_area(lat2d, lon2d)
        m_ll = self._metrics(area, grid_step_lengths(lat2d, lon2d), lat2d)
        m_sq = self._metrics(area, None, lat2d)
        assert m_ll["local_depth_mm_45km"][0] < m_sq["local_depth_mm_45km"][0]


# ----------------------------------------------------------------------------------------------------------------------
# trackpcp_func.reduce_by_track with a 2D pixel area (flat pixel indices)
# ----------------------------------------------------------------------------------------------------------------------
def test_reduce_by_track_2d_area_flat_indices():
    """Swath pixels are flat indices: a 2D area must be indexed flat (failed with IndexError before the fix)."""
    ny, nx = 30, 40
    area2d = np.full((ny, nx), 9.0)
    area2d[15:, :] = 8.0
    field = np.ones(ny * nx)
    # one track of 4 pixels in the north (8 km^2) and 2 in the south (9 km^2)
    pix = np.array([20 * nx + 5, 20 * nx + 6, 21 * nx + 5, 21 * nx + 6, 2 * nx + 3, 2 * nx + 4])
    trk = np.ones(pix.size, dtype=np.int32)
    conv = np.zeros(pix.size, dtype=bool)
    trk_s, pix_s, conv_s, starts, ends = F.group_by_track(trk, pix, conv)
    out = F.reduce_by_track(trk_s, pix_s, conv_s, starts, ends, field, area2d, ["area", "sum"], False)
    assert out[("", "area")][0] == pytest.approx(4 * 8.0 + 2 * 9.0)
    out_s = F.reduce_by_track(trk_s, pix_s, conv_s, starts, ends, field, 9.0, ["area"], False)
    assert out_s[("", "area")][0] == pytest.approx(6 * 9.0)
