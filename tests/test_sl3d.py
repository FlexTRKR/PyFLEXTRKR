"""Tests of the SL3D classification (pyflextrkr/sl3d_func.py) with synthetic 3D reflectivity."""
import importlib.util
import os
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pyflextrkr.idclouds_tbpf import linkpf_field
from pyflextrkr.sl3d_func import background_halfwidth, gridrad_sl3d, layer_thickness, nanmedian_at_echo, run_sl3d, sl3d_params


def make_dataset(heights=np.arange(1, 16), seed=0, missing=False):
    """
    Synthetic radar volume: stratiform echo with two convective cells on a 0.04 degree grid.

    Args:
        heights: np.array [z] (default: 1 to 15 km)
            Levels [km].
        seed: int (default: 0)
            Seed of the noise.
        missing: bool (default: False)
            Set the echo above 12 km and 70 % of the pixels in the left part of the domain to NaN.

    Returns:
        ds: Xarray Dataset
    """
    ny, nx = 60, 70
    lat, lon = 35 + 0.04 * np.arange(ny), -100 + 0.04 * np.arange(nx)
    z = np.asarray(heights, dtype=float)
    yy, xx = np.mgrid[:ny, :nx]
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (ny, nx))
    # Stratiform echo that decreases with height, and cells that are strong up to 12 km
    refl = np.repeat((30 + noise)[None], len(z), axis=0) - 2.0 * np.maximum(z - 4, 0)[:, None, None]
    for y0, x0 in ((20, 45), (42, 55)):
        refl += 25 * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / 8.0) * (z < 12)[:, None, None]
    if missing:
        refl[z > 12] = np.nan
        # (scattered echo: most of the pixels around an echo have none)
        refl[:, (xx < 20) & (rng.random((ny, nx)) < 0.7)] = np.nan
    return xr.Dataset({"refl": (("time", "z", "lat", "lon"), refl[None].astype(np.float32)),
                       "zmelt": (("time", "lat", "lon"), np.full((1, ny, nx), 4.2, np.float32))},
                      coords={"time": [pd.Timestamp("2021-07-01")], "z": z, "lat": lat, "lon": lon})


CONFIG = dict(x_dimname="lon", y_dimname="lat", z_dimname="z", x_coordname="lon", y_coordname="lat", z_coordname="z",
              reflectivity_varname="refl", meltlevel_varname="zmelt", pixel_radius=4.0, area_method="latlon", background_Box=12.0)


def classify(ds, **keys):
    """SL3D classes of a Dataset with the test config and the additional keys."""
    return run_sl3d(ds, dict(CONFIG, **keys))[0]["sl3d"]


def test_original_code_is_reproduced_without_missing_data():
    """For data without missing values the 'uniform' box and the 'scipy' median give the classes of the code before the change."""
    path = os.path.join(os.path.dirname(__file__), "reference", "sl3d_func_main.py")
    spec = importlib.util.spec_from_file_location("sl3d_func_main", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    ds = make_dataset()
    config = dict(CONFIG, radardatasource="gridrad", sl3d_window="uniform", sl3d_background_method="scipy")
    new_class = run_sl3d(ds.copy(deep=True), config)[0]["sl3d"]
    old_class = old.run_sl3d(ds.copy(deep=True), config)[0]["sl3d"]
    assert np.isin(new_class, (1, 2)).sum() > 10
    np.testing.assert_array_equal(new_class, old_class)


def test_median_ignores_missing_data():
    """The background is the median of the valid pixels of a box that can change with latitude."""
    rng = np.random.default_rng(1)
    field = rng.uniform(0, 50, (30, 40)).astype(np.float32)
    field[rng.random(field.shape) < 0.5] = np.nan
    hy, hx = np.full(30, 2), np.where(np.arange(30) < 15, 3, 4)
    result = nanmedian_at_echo(field, hy, hx, chunk=50)
    # Loop over the pixels: brute force
    for y, x in np.ndindex(field.shape):
        if np.isnan(field[y, x]):
            assert np.isnan(result[y, x])
        else:
            box = field[max(y - hy[y], 0):y + hy[y] + 1, max(x - hx[y], 0):x + hx[y] + 1]
            assert result[y, x] == pytest.approx(np.nanmedian(box), abs=1e-4)


def test_box_follows_the_grid_spacing():
    """The 12 km box has more pixels where the longitude spacing is smaller (high latitude) and on a finer grid."""
    lon2d, lat2d = np.meshgrid(np.arange(0, 2, 0.04), np.arange(0, 70, 0.04))
    config = dict(area_method="latlon")
    hy, hx = background_halfwidth(lon2d, lat2d, config, sl3d_params(config))
    assert hx[0] == 3 and hx[-1] == round(12 / (0.04 * 111.195 * np.cos(np.radians(lat2d[-1, 0]))))
    assert (hy == 3).all()
    config = dict(area_method="fixed", pixel_radius=1.0)
    assert (background_halfwidth(lon2d, lat2d, config, sl3d_params(config))[0] == 12).all()


def test_uneven_levels_give_the_classes_of_even_levels():
    """The column fraction is weighted by the layer thickness: levels at 0.5 km below 5 km change few classes."""
    np.testing.assert_allclose(layer_thickness(np.array([1.0, 2.0, 3.0])), 1)
    fine = np.concatenate([np.arange(1, 5, 0.5), np.arange(5, 16)])
    even, uneven = classify(make_dataset()), classify(make_dataset(fine))
    assert np.mean(even != uneven) < 0.02
    # The selected 1 km levels of the uneven data are exactly the even data
    selected = classify(make_dataset(fine), sl3d_heights=list(range(1, 16)))
    np.testing.assert_array_equal(selected, even)
    with pytest.raises(ValueError, match="sl3d_heights"):
        classify(make_dataset(), sl3d_heights=[1.5])


def test_no_echo_flag_and_minimum_reflectivity():
    """The no-echo flag is missing data; only the comparison option classifies with it. Weak echo can be left out."""
    ds = make_dataset(missing=True)
    flagged = ds.copy(deep=True)
    flagged["refl"] = flagged["refl"].fillna(-99)
    expected = classify(ds)
    np.testing.assert_array_equal(classify(flagged, reflectivity_noecho_values=[-99.0]), expected)
    out = run_sl3d(flagged, dict(CONFIG, reflectivity_noecho_values=[-99.0], sl3d_noecho_as_value=True))[0]
    assert (out["sl3d"] != expected).any() and np.nanmin(out["reflectivity_comp"]) > -99
    assert (classify(ds, sl3d_min_reflectivity=-50) == expected).all()
    # A volume with only weak echo is no echo if it is below the minimum; the output reflectivity does not change
    weak = ds.copy(deep=True)
    weak["refl"] = weak["refl"] * 0 - 10
    out = run_sl3d(weak, dict(CONFIG, sl3d_min_reflectivity=0))[0]
    assert (out["sl3d"] == 0).all() and np.nanmax(out["reflectivity_comp"]) == -10


def test_input_is_not_changed():
    """The classification does not change the input Dataset (the gap filling works on a copy)."""
    ds = make_dataset(missing=True)
    ds["zmelt"][0, 0, 0] = np.nan
    before = ds.copy(deep=True)
    classify(ds)
    xr.testing.assert_identical(ds, before)


def test_lowlevel_reflectivity_is_filled_only_where_not_observed():
    """A level below the terrain takes the next observed level up to the fill height; a no-echo flag is an observation."""
    ds = make_dataset()
    ds["refl"][0, 1, 0, :3] = np.nan          # 2 km is not observed ...
    ds["refl"][0, 2, 0, 1] = np.nan           # ... nor is 3 km here
    ds["refl"][0, 2, 0, 2] = -99              # ... and 3 km has no echo here
    ds["refl"][0, 1, 0, 3] = -99              # 2 km has no echo
    low = lambda **keys: run_sl3d(ds, dict(CONFIG, reflectivity_noecho_values=[-99.0], **keys))[0]["reflectivity_lowlevel"][0, :5]
    value = ds["refl"].values[0, :, 0]
    np.testing.assert_array_equal(low(), [np.nan, np.nan, np.nan, np.nan, value[1, 4]])
    np.testing.assert_array_equal(low(dbz_lowlevel_fill_height=3), [value[2, 0], np.nan, np.nan, np.nan, value[1, 4]])
    np.testing.assert_array_equal(low(dbz_lowlevel_fill_height=4), [value[2, 0], value[3, 1], np.nan, np.nan, value[1, 4]])


def test_no_echo_fill_changes_only_the_background():
    """No echo as 0 dBZ in the background: hand-calculated median, no echo stays no echo, and unobserved pixels are not filled."""
    # One echo pixel of 12 dBZ with 4 other echo pixels of 12 dBZ in a box of 9; the other 4 have no echo, or are not observed
    field = np.full((3, 3), np.nan, np.float32)
    field[1] = 12
    field[0, :2] = 12
    ones = np.ones(3, int)
    assert nanmedian_at_echo(field, ones, ones)[1, 1] == 12
    filled = np.where(np.isfinite(field), field, 0).astype(np.float32)
    filled[0, 0] = 0
    assert nanmedian_at_echo(field, ones, ones, box_field=filled)[1, 1] == 0 and np.isnan(nanmedian_at_echo(field, ones, ones, box_field=filled)[2, 2])
    # A volume with scattered echo and the no-echo flag: more pixels stand out, and nothing without echo gets a class
    ds = make_dataset(missing=True)
    flagged = ds.copy(deep=True)
    flagged["refl"] = flagged["refl"].fillna(-99)
    keys = dict(reflectivity_noecho_values=[-99.0], sl3d_min_reflectivity=0)
    left_out, zero = classify(flagged, **keys), classify(flagged, sl3d_noecho_fill=0, **keys)
    conv = lambda c: np.isin(c, (1, 2))
    assert conv(zero).sum() > conv(left_out).sum()
    no_echo = ~np.isfinite(ds["refl"].values[0]).any(axis=0)
    assert (zero[no_echo] == 0).all()
    # Without the flag the pixels are not observed, the option changes nothing
    np.testing.assert_array_equal(classify(ds, sl3d_noecho_fill=0, **keys), left_out)
    # The flag may be equal to the fill value of the code (-9999 in the regridded GridRad files): the same result as with -99
    same = flagged.copy(deep=True)
    same[CONFIG["reflectivity_varname"]] = same[CONFIG["reflectivity_varname"]].where(same[CONFIG["reflectivity_varname"]] != -99, -9999.0)
    np.testing.assert_array_equal(classify(same, **dict(keys, reflectivity_noecho_values=[-9999.0], sl3d_noecho_fill=0)), zero)
    with pytest.raises(ValueError, match="exclude each other"):
        classify(flagged, sl3d_noecho_fill=0, sl3d_noecho_as_value=True, **keys)


def test_observed_masks_and_the_field_of_the_pf_step():
    """Clear air is 0 in the PF field and pixels without radar data stay missing; the output reflectivity is missing in both."""
    ds = make_dataset()
    refl = ds["refl"].values
    refl[0, :, :, :10] = -99.0                         # clear air in the whole column
    refl[0, :, :, 10:15] = np.nan                      # no radar data
    refl[0, :4, :, 15:20] = np.nan                     # no data below 5 km, echo above
    refl[0, :2, :, 20:25] = -99.0                      # clear air at 1-2 km, echo above
    out, attrs = run_sl3d(ds, dict(CONFIG, reflectivity_noecho_values=[-99.0]))
    row = lambda name: [bool(out[name][30, i]) for i in (5, 12, 17, 22, 40)]
    assert row("observed_comp") == [True, False, True, True, True] and row("observed_lowlevel") == [True, False, False, True, True]
    assert set(out) - set(attrs) == {"observed_comp", "observed_lowlevel"}
    comp, field = out["reflectivity_comp"], linkpf_field(out["reflectivity_comp"], out["observed_comp"])
    assert np.isnan(comp[:, :15]).all() and (field[:, :10] == 0).all() and np.isnan(field[:, 10:15]).all()
    np.testing.assert_array_equal(field[:, 15:], np.maximum(comp[:, 15:], 0))
    low = linkpf_field(out["reflectivity_lowlevel"], out["observed_lowlevel"])
    assert (low[:, 20:25] == 0).all() and np.isnan(low[:, 15:20]).all()
    # With the low level filled from above up to 5 km, it is observed there
    filled = run_sl3d(ds, dict(CONFIG, reflectivity_noecho_values=[-99.0], dbz_lowlevel_fill_height=5.0))[0]
    assert filled["observed_lowlevel"][:, 15:20].all() and not filled["observed_lowlevel"][:, 10:15].any()
    # Without the mask the missing pixels stay missing
    np.testing.assert_array_equal(np.isnan(linkpf_field(comp)), np.isnan(comp))


def test_melting_level_climatology_only_without_any_data(caplog):
    """A field without any value gives the climatology; missing pixels in a field with values are below freezing (-2 km)."""
    # A wide area of 46 dBZ up to 4 km (July, 35 N): convective only if it is above the melting level
    ds = make_dataset()
    ds["refl"][:] = np.where(ds["z"] <= 4, 46.0, np.nan)[None, :, None, None]
    levels = {}
    # The classification with the melting level that it gets
    def spy(data, config, zmelt=None):
        levels["zmelt"] = zmelt
        return gridrad_sl3d(data, config, zmelt=zmelt)
    with mock.patch("pyflextrkr.sl3d_func.gridrad_sl3d", side_effect=spy):
        ds["zmelt"][0, :, :30] = np.nan
        classify(ds)
        assert (levels["zmelt"][:, :30] == -2).all() and (levels["zmelt"][:, 30:] > 4).all() and "climatology" not in caplog.text
        ds["zmelt"][:] = np.nan
        no_data = classify(ds)
        assert levels["zmelt"] is None and "climatology" in caplog.text
        # The value of the config is used if there is one
        fixed = classify(ds, sl3d_meltlevel_fill=-2.0)
        assert (levels["zmelt"] == -2).all()
    # (without the edge of the domain, which has no class)
    inner = (slice(5, -5), slice(5, -5))
    assert np.isin(fixed[inner], (1, 2)).all() and (no_data[inner] == 3).all()
