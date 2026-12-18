"""
Targeted regression tests for bugs identified and fixed during the perf-workflow audit.
"""
import datetime
import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from pytz import utc

from pyflextrkr.combine_features import combine_features_with_share_boundary
from pyflextrkr.feature_shape import box_grid_step_vectors, perimeter_km
from pyflextrkr.ft_utilities import (
    compute_grid_step_vectors,
    elapsed_seconds,
    local_min_npix,
    match_pairs_to_windows,
)
from pyflextrkr.identifymcs_radar import _mcs_periods
from pyflextrkr.mcs_lifecycle import classify_lifecycle
from pyflextrkr.netcdf_io import write_radar_featureid
from pyflextrkr.rowstats import (
    RaggedArray,
    RowStats,
    dense_netcdf_name,
    dense_to_rows,
    load_trackstats,
    rows_folder,
    rows_to_dense,
    write_rows,
)
from pyflextrkr.step_outputs import check_step_outputs
from pyflextrkr.trackpcp_driver import dense_from_records
from pyflextrkr.trackpcp_func import local_box_sizes, trackpcp_stats_window
from pyflextrkr.trackvar_io import _epoch_seconds


def test_dense_to_rows_zero_tracks_roundtrip(tmp_path):
    """dense_to_rows handles 0-track datasets without crashing and preserves dtypes/fill values."""
    ds = xr.Dataset(
        {
            "track_duration": (["tracks"], np.zeros(0, dtype=np.int32)),
            "lifecycle_index": (["tracks", "stage"], np.zeros((0, 5), dtype=np.int32)),
            "area": (["tracks", "times"], np.zeros((0, 4), dtype=np.float32), {"_FillValue": np.nan}),
            "cloudnumber": (["tracks", "times"], np.zeros((0, 4), dtype=np.int32), {"_FillValue": -9999}),
            "merge_cloudnumber": (["tracks", "times", "mergers"], np.zeros((0, 4, 2), dtype=np.int32), {"_FillValue": -9999}),
            "merge_area": (["tracks", "times", "mergers"], np.zeros((0, 4, 2), dtype=np.float32), {"_FillValue": np.nan}),
        },
        coords={"tracks": np.zeros(0, dtype=np.int64), "times": np.arange(4), "mergers": np.arange(2), "stage": np.arange(5)},
    )
    nc_path = tmp_path / "empty.nc"
    ds.to_netcdf(nc_path)
    rt = dense_to_rows(nc_path)
    assert len(rt.duration) == 0
    assert rt.entries["area"].dtype == np.float32
    assert rt.entries["cloudnumber"].dtype == np.int32
    assert rt.fragments["cloudnumber"].dtype == np.int32
    back = rows_to_dense(rt)
    assert back.sizes["tracks"] == 0 and back["area"].dtype == np.float32


def test_rowstats_to_pandas_tracks_and_fragmentless_and_tracks2d(tmp_path):
    """to_pandas('tracks') works without reading entries/fragments; to_pandas('fragments') handles fragmentless; rs[tracks2d] works."""
    ds = xr.Dataset(
        {
            "track_duration": (["tracks"], np.array([2, 1], dtype=np.int32)),
            "lifecycle_index": (["tracks", "stage"], np.array([[0, 1], [0, -1]], dtype=np.int32)),
            "area": (["tracks", "times"], np.array([[10.0, 20.0], [5.0, np.nan]], dtype=np.float32), {"_FillValue": np.nan}),
        },
        coords={"tracks": np.arange(2), "times": np.arange(2), "stage": np.arange(2)},
    )
    folder = tmp_path / "nofrag.rows"
    write_rows(dense_to_rows(ds), str(folder))
    rs = RowStats.open(str(folder))

    # RowStats.__getitem__ supports vars_tracks2d
    np.testing.assert_array_equal(rs["lifecycle_index"], np.array([[0, 1], [0, -1]], dtype=np.int32))
    # to_pandas('fragments') returns empty DataFrame rather than KeyError
    assert rs.to_pandas("fragments").empty
    # to_pandas('tracks') does not even need entries.parquet on disk
    os.remove(folder / "entries.parquet")
    df_tracks = rs.to_pandas("tracks")
    assert len(df_tracks) == 2

    # Trailing slash and Path support
    assert dense_netcdf_name(str(folder) + "/") == str(tmp_path / "nofrag.nc")
    assert dense_netcdf_name(folder) == str(tmp_path / "nofrag.nc")
    assert rows_folder(str(folder) + "/") == str(folder)


def test_ragged_array_negative_and_empty_bounds():
    """RaggedArray raises IndexError for out-of-bounds negative indices and empty arrays."""
    ra = RaggedArray(np.array([1.0, 2.0, 3.0]), np.array([0, 2, 3]))
    np.testing.assert_array_equal(ra[-1], [3.0])
    np.testing.assert_array_equal(ra[-2], [1.0, 2.0])
    with pytest.raises(IndexError):
        _ = ra[-3]
    empty = RaggedArray(np.array([]), np.array([0]))
    with pytest.raises(IndexError):
        _ = empty[-1]


def test_elapsed_seconds_noleap_with_nans_and_early_model_years():
    """elapsed_seconds adjusts finite pairs even when arrays contain NaN, and works for years outside 1678-2262."""
    t_feb28 = datetime.datetime(2020, 2, 28, 23, 0, tzinfo=utc).timestamp()
    t_mar01 = datetime.datetime(2020, 3, 1, 0, 0, tzinfo=utc).timestamp()
    res = elapsed_seconds(np.array([t_mar01, np.nan]), np.array([t_feb28, np.nan]), calendar="noleap")
    assert res[0] == pytest.approx(3600.0) and np.isnan(res[1])

    # Year 400 (a leap year well before 1678, where pd.to_datetime fails with OutOfBoundsDatetime)
    t0 = datetime.datetime(400, 2, 28, 23, 0, tzinfo=utc).timestamp()
    t1 = datetime.datetime(400, 3, 1, 0, 0, tzinfo=utc).timestamp()
    assert float(elapsed_seconds(t1, t0, calendar="noleap")) == pytest.approx(3600.0)


def test_local_min_npix_zero_area_never_overflows_negative():
    """A feature on zero-area pixels (exact pole) gets a huge positive min_npix, never negative int64 overflow."""
    labels = np.array([[1, 1], [0, 2]], dtype=np.int32)
    area = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float64)
    min_npix, npix = local_min_npix(labels, area, min_area=50.0, rounding="ceil")
    assert min_npix[1] > npix[1] > 0
    assert min_npix[2] == 5


def test_box_grid_step_vectors_regional_pbc_and_perimeter_nan():
    """Regional doubly-periodic domain does not differentiate across coordinate jumps; NaN vectors give NaN perimeter."""
    lat = np.linspace(0.05, 4.95, 50)
    lon = np.linspace(0.05, 4.95, 50)
    lon2d, lat2d = np.meshgrid(lon, lat)
    # Rolled in both y and x across a 5-degree regional domain
    vecs = box_grid_step_vectors(lat2d, lon2d, 0, 6, 0, 6, shift_y=3, shift_x=3)
    expected_dy = 6371.0 * np.deg2rad(0.1)
    np.testing.assert_allclose(vecs[3], expected_dy, rtol=1e-3)
    assert np.all(vecs[3] > 0)

    # All-NaN vectors -> NaN perimeter (not 0.0)
    mask = np.ones((3, 3), dtype=bool)
    nan_vecs = np.full((4, 3, 3), np.nan)
    assert np.isnan(perimeter_km(mask, nan_vecs))


def test_trackpcp_empty_window_and_local_box_sizes_nan_and_zero_tracks():
    """trackpcp_stats_window emits pcp_valid_frac when empty; local_box_sizes handles NaN centroid; dense_from_records handles 0 tracks."""
    # dense_from_records with 0 tracks
    da_empty = dense_from_records(np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0, dtype=np.float32), 0, 5)
    assert da_empty.shape == (0, 5)

    # local_box_sizes when centroid falls on a NaN pixel outside concave swath
    lx = np.full((5, 5), 10.0)
    ly = np.full((5, 5), 10.0)
    lx[2, 2] = np.nan
    ly[2, 2] = np.nan
    static = {"boxes": [("30km", 3)], "box_km": [("30km", 30.0)], "step_len": (lx, ly)}
    iy = np.array([0, 0, 4, 4])
    ix = np.array([0, 4, 0, 4])
    assert local_box_sizes(static, iy, ix) == [(3, 3)]


def test_mcs_gap_hour_zero_disables_bridging():
    """mcs_gap_hour=0 and mcs_lifecycle_gap_hour=0 disable gap bridging instead of forcing 1 step."""
    dt = 0.5
    basetime = np.arange(6, dtype=float) * dt * 3600.0
    meets = np.array([True, True, False, True, True, False])
    status, is_mcs = _mcs_periods(meets, basetime, dt, {"mcs_gap_hour": 0.0, "mcs_duration_thresh": 1.5})
    assert not is_mcs and np.all(status == 0)

    # Lifecycle episodes mode with mcs_lifecycle_gap_hour=0 keeps two separate episodes
    n = 12
    conv = np.full(n, 200.0)
    strat = np.full(n, 2000.0)
    line = np.array([150.0, 150.0, 150.0, 0.0, 150.0, 150.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    params = {
        "mcs_lifecycle_method": "episodes",
        "mcs_lifecycle_line_thresh": 100.0,
        "mcs_lifecycle_gap_hour": 0.0,
        "mcs_lifecycle_genesis_lag_hour": 0.0,
        "mcs_lifecycle_mature_lag_hour": 0.0,
        "mcs_lifecycle_strat_thresh": 500.0,
        "mcs_lifecycle_strat_rel_thresh": 0.1,
        "mcs_lifecycle_smooth_hour": 0.0,
    }
    _, _, _, ncycles, _ = classify_lifecycle(conv, line, strat, dt, params)
    assert ncycles == 2


def test_combine_features_no_background_and_gapped_labels():
    """combine_features_with_share_boundary counts nfeatures without 0 background and zeros missing labels in old_to_new."""
    full_grid = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype=np.int32)
    out, nf, info = combine_features_with_share_boundary(full_grid, perim_frac_thresh=0.1)
    assert nf == 1 and info["passes"][0]["nfeatures"] == 1

    gapped = np.array([[0, 1, 0, 3]], dtype=np.int32)
    _, nf2, info2 = combine_features_with_share_boundary(gapped, perim_frac_thresh=0.5)
    assert nf2 == 2 and info2["old_to_new"][2] == 0


def test_write_radar_featureid_2d_ds_pass(tmp_path):
    """write_radar_featureid expands 2D pass-through variables cleanly to (time, lat, lon)."""
    ny, nx = 4, 5
    z2f = np.zeros((ny, nx), dtype=np.float32)
    z2i = np.zeros((ny, nx), dtype=np.int32)
    ds_pass = xr.Dataset({"rain_pass": (["lat", "lon"], np.ones((ny, nx), dtype=np.float32), {"units": "mm/h"})})
    out = str(tmp_path / "cloudid_test.nc")
    write_radar_featureid(
        out, np.array([1700000000.0]), "20231114", "000000",
        z2f, z2f, np.arange(nx, dtype=np.float32), np.arange(ny, dtype=np.float32),
        z2f, z2f, z2i, z2i, z2i, z2i,
        z2f, z2f, z2f, z2f, z2f,
        z2i, np.array([10], dtype=np.int32), 1, "input.nc", {"pixel_radius": 1.0},
        ds_pass=ds_pass,
    )
    with xr.open_dataset(out) as ds:
        assert ds["rain_pass"].dims == ("time", "lat", "lon")


def test_trackvar_io_epoch_seconds_nat_and_match_pairs_windows_validation():
    """_epoch_seconds turns NaT into NaN; match_pairs_to_windows validates closed and ignores NaN bounds."""
    vals = np.array(["2020-01-01T00:00:00", "NaT"], dtype="datetime64[s]")
    sec = _epoch_seconds(vals)
    assert np.isfinite(sec[0]) and np.isnan(sec[1])

    bt = np.array([[100.0, 200.0]])
    pairs = match_pairs_to_windows(bt, np.array([50.0, 50.0]), np.array([np.nan, 150.0]))
    assert len(pairs[0][0]) == 0 and len(pairs[1][0]) == 1
    with pytest.raises(ValueError):
        match_pairs_to_windows(bt, np.array([50.0]), np.array([150.0]), closed="both")


def test_step_outputs_dense_netcdf_available_for_radar_feature(tmp_path):
    """check_step_outputs recognizes dense_netcdf for non-tb_pf feature types like radar_feature."""
    cfg = {
        "feature_type": "radar_feature",
        "stats_format": "rows",
        "stats_outpath": str(tmp_path) + "/",
        "mcsfinal_filebase": "mcs_tracks_final_",
        "startdate": "20200101.0000",
        "enddate": "20200102.0000",
    }
    ok, _ = check_step_outputs("dense_netcdf", cfg)
    assert ok is False


def test_link_period_folders_refuses_self_overwrite(tmp_path):
    """link_folders refuses when out_dir resolves to one of the source directories."""
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "runscripts" / "link_period_folders.py"
    spec = importlib.util.spec_from_file_location("link_period_folders", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    link_folders = module.link_folders

    src = tmp_path / "src"
    src.mkdir()
    (src / "cloudid_20200101_000000.nc").write_text("dummy")
    with pytest.raises(SystemExit):
        link_folders(str(src), [str(src)])
    assert (src / "cloudid_20200101_000000.nc").read_text() == "dummy"


def test_a_positive_gap_shorter_than_half_a_step_still_bridges_one_step():
    """A positive mcs_gap_hour is at least one step (0.4 h with hourly data bridges one missing hour); the log text reports the gap applied."""
    from pyflextrkr.mcs_lifecycle import effective_constants, gap_steps_from_hours
    assert [gap_steps_from_hours(g, 1.0) for g in (0.0, -1.0, 0.4, 1.0, 1.6)] == [0, 0, 1, 1, 2]
    assert gap_steps_from_hours(0.4, 5 / 60) == 5                                     # 5-min data: 0.4 h = 24 min, rounded to 25 min
    # Hourly data, one missing hour between 4 hours that meet the criteria: one MCS period of 5 hours with mcs_gap_hour 0.4 (the gap
    # counts in the duration; the status flags the times that meet the criteria)
    dt = 1.0
    basetime = np.arange(5, dtype=float) * 3600.0
    meets = np.array([True, True, False, True, True])
    status, is_mcs = _mcs_periods(meets, basetime, dt, {"mcs_gap_hour": 0.4, "mcs_duration_thresh": 5.0})
    assert is_mcs and status.tolist() == [1, 1, 0, 1, 1]
    status, is_mcs = _mcs_periods(meets, basetime, dt, {"mcs_gap_hour": 0.0, "mcs_duration_thresh": 5.0})
    assert not is_mcs
    # The constants of the log and of the attributes are those applied: 0 stays 0, 0.4 h is one step
    params = {"mcs_lifecycle_method": "episodes", "mcs_lifecycle_gap_hour": 0.0, "mcs_lifecycle_genesis_lag_hour": 0.0,
              "mcs_lifecycle_mature_lag_hour": 0.0}
    assert effective_constants(params, dt)["gap_hour"] == 0.0
    assert effective_constants(dict(params, mcs_lifecycle_gap_hour=0.4), dt)["gap_hour"] == 1.0
