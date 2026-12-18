"""
Tests of row-based statistics (stats_format: rows) for generic feature tracking and cold pool tracking:
  - trackstats_driver (write_trackstats_rows vs dense_to_rows(write_trackstats_dense))
  - link_mergesplit_tracks_rows vs dense_to_rows(link_mergesplit_tracks), including PBC and cold pool settings
  - mapfeature_driver_rows vs mapfeature_driver on the resulting outputs
  - visualization.trackstats readers (get_generic_track_stats, get_cartesian_track_stats) on .rows outputs
  - rowsdump.config_files for generic, coldpool, radar_cells, and tb_only configs

Synthetic data only; no external datasets needed.
"""
import os
import datetime

import numpy as np
import pytest
import xarray as xr
from pytz import utc

from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.link_mergesplit_tracks import link_mergesplit_tracks
from pyflextrkr.link_mergesplit_tracks_rows import link_mergesplit_tracks_rows
from pyflextrkr.mapfeature_driver import mapfeature_driver
from pyflextrkr.mapfeature_rows import mapfeature_driver_rows
from pyflextrkr.rowsdump import config_files
from pyflextrkr.rowstats import (
    RowStats,
    dense_to_rows,
    load_trackstats,
    table_differences,
    write_dense_netcdf,
)
from pyflextrkr.tracksingle_driver import tracksingle_driver
from pyflextrkr.trackstats_driver import trackstats_driver
from pyflextrkr.visualization.trackstats import get_cartesian_track_stats, get_generic_track_stats


def _make_synthetic_cloudids(root, feature_type="generic", ntimes=6, ny=32, nx=32, pbc_direction="none"):
    """
    Create synthetic cloudid_*.nc files with a main feature plus short merge and split fragments,
    suitable for generic or coldpool tracking end-to-end.
    """
    tracking_dir = os.path.join(root, "tracking")
    stats_dir = os.path.join(root, "stats")
    pixel_dir = os.path.join(root, "pixel")
    os.makedirs(tracking_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(pixel_dir, exist_ok=True)

    t0 = datetime.datetime(2020, 1, 1, 0, 0, tzinfo=utc)
    dt_hr = 1.0 if feature_type == "generic" else 0.5
    lat1d = np.linspace(10.0, 41.0, ny, dtype=np.float32) if feature_type == "generic" else np.arange(ny, dtype=np.float32) * 1000.0
    lon1d = np.linspace(100.0, 131.0, nx, dtype=np.float32) if feature_type == "generic" else np.arange(nx, dtype=np.float32) * 1000.0
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    for it in range(ntimes):
        ts = t0 + datetime.timedelta(hours=it * dt_hr)
        bt = np.array([ts.timestamp()], dtype=np.float64)
        fmap = np.zeros((ny, nx), dtype=np.int32)
        field = np.zeros((ny, nx), dtype=np.float32)

        # Feature 1: persistent main track spanning all ntimes (moves 1 px/step; wraps if pbc)
        y1 = (10 + it) % ny
        x1 = (8 + it) % nx
        for dy in range(6):
            for dx in range(6):
                yy, xx = (y1 + dy) % ny, (x1 + dx) % nx
                fmap[yy, xx] = 1
                field[yy, xx] = 5.0

        # Feature 2: short track (t=0,1) that merges into Feature 1 at t=2
        if it in (0, 1):
            fmap[10:13, 15:18] = 2
            field[10:13, 15:18] = 3.0
        elif it == 2:
            # Expand Feature 1 slightly at t=2 to overlap Feature 2's t=1 position (triggers merge)
            fmap[10:16, 10:18] = 1
            field[10:16, 10:18] = 5.0

        # Feature 3: short track splitting from Feature 1 at t=3 (lives at t=3,4)
        if it == 2:
            fmap[16:19, 10:13] = 1
            field[16:19, 10:13] = 5.0
        elif it in (3, 4):
            lbl = int(fmap.max()) + 1
            fmap[16:19, 10:13] = lbl
            field[16:19, 10:13] = 3.5

        # Feature 4: second main track (t=1..5)
        if it >= 1:
            lbl = int(fmap.max()) + 1
            fmap[22:28, 20:26] = lbl
            field[22:28, 20:26] = 4.0

        nfeat = int(fmap.max())
        npix = np.array([int(np.count_nonzero(fmap == k)) for k in range(1, nfeat + 1)], dtype=np.int32)
        ds_vars = {
            "base_time": (["time"], bt, {"units": "seconds since 1970-01-01 00:00:00"}),
            "latitude": (["lat", "lon"], lat2d),
            "longitude": (["lat", "lon"], lon2d),
            "feature_number": (["time", "lat", "lon"], fmap[None, :, :]),
            "nfeatures": (["time"], np.array([nfeat], dtype=np.int32)),
            "npix_feature": (["nfeatures"], npix if nfeat > 0 else np.zeros(1, dtype=np.int32)),
        }
        if feature_type == "coldpool":
            ds_vars["cp_intensity"] = (["time", "lat", "lon"], field[None, :, :])
            ds_vars["cp_depth"] = (["time", "lat", "lon"], (field * 100.0)[None, :, :])
            ds_vars["buoyancy"] = (["time", "lat", "lon"], (-0.01 * field)[None, :, :])
        else:
            ds_vars["z500_anom"] = (["time", "lat", "lon"], field[None, :, :])

        ds = xr.Dataset(
            ds_vars,
            coords={
                "time": np.array([0]),
                "lat": np.arange(ny),
                "lon": np.arange(nx),
            },
        )
        fname = os.path.join(tracking_dir, f"cloudid_{ts.strftime('%Y%m%d_%H%M%S')}.nc")
        ds.to_netcdf(fname)

    t_end = t0 + datetime.timedelta(hours=(ntimes - 1) * dt_hr)
    config = {
        "feature_type": feature_type,
        "field_varname": "cp_intensity" if feature_type == "coldpool" else "z500_anom",
        "startdate": t0.strftime("%Y%m%d.%H%M"),
        "enddate": t_end.strftime("%Y%m%d.%H%M"),
        "start_basetime": t0.timestamp(),
        "end_basetime": t_end.timestamp(),
        "root_path": root + "/",
        "tracking_outpath": tracking_dir + "/",
        "stats_outpath": stats_dir + "/",
        "pixeltracking_outpath": pixel_dir + "/",
        "cloudid_filebase": "cloudid_",
        "singletrack_filebase": "track_",
        "tracknumbers_filebase": "tracknumbers_",
        "trackstats_filebase": "trackstats_",
        "trackstats_sparse_filebase": "trackstats_sparse_",
        "finalstats_filebase": "trackstats_final_",
        "pixeltracking_filebase": "cptracks_" if feature_type == "coldpool" else "gentracks_",
        "feature_varname": "feature_number",
        "nfeature_varname": "nfeatures",
        "featuresize_varname": "npix_feature",
        "tracks_dimname": "tracks",
        "times_dimname": "times",
        "datatimeresolution": dt_hr,
        "pixel_radius": 1.0 if feature_type == "coldpool" else 10.0,
        "area_method": "fixed",
        "timegap": dt_hr * 2.0,
        "othresh": 0.2,
        "maxnclouds": 50,
        "nmaxlinks": 10,
        "duration_range": [2, 20],
        "duration_range_auto_update": True,
        "duration_range_round_base": 10,
        "remove_shorttracks": 1,
        "trackstats_dense_netcdf": 1,
        "match_pixel_dt_thresh": 60.0,
        "pbc_direction": pbc_direction,
        "pbc_max_domain_fraction": 0.5,
        "maintrack_area_thresh": 10.0,
        "maintrack_lifetime_thresh": dt_hr * 3.0,
        "merge_duration": dt_hr * 3.0,
        "split_duration": dt_hr * 3.0,
        "fillval": -9999,
        "run_parallel": 0,
        "nprocesses": 1,
    }
    tracksingle_driver(config)
    gettracknumbers(config)
    return config


@pytest.mark.parametrize("feature_type,pbc_direction", [
    ("generic", "none"),
    ("coldpool", "both"),
])
def test_trackstats_and_link_mergesplit_rows_equal_dense(tmp_path, feature_type, pbc_direction):
    """
    For both generic and coldpool (with PBC) tracking, trackstats_driver(rows) and
    link_mergesplit_tracks_rows produce tables bit-for-bit identical to dense_to_rows()
    of their dense netCDF counterparts, and mapfeature_driver_rows produces identical pixel files.
    """
    config_dense = _make_synthetic_cloudids(str(tmp_path / "run"), feature_type=feature_type, pbc_direction=pbc_direction)
    config_rows = dict(config_dense, stats_format="rows")

    # 1. trackstats_driver: dense vs rows
    dense_ts = trackstats_driver(config_dense)
    rows_ts = trackstats_driver(config_rows)
    assert os.path.isfile(dense_ts) and os.path.isdir(rows_ts)
    assert table_differences(dense_to_rows(dense_ts), RowStats.open(rows_ts).tables()) == []

    # 2. link_mergesplit_tracks: dense vs rows
    dense_final = link_mergesplit_tracks(config_dense)
    rows_final = link_mergesplit_tracks_rows(config_rows)
    assert os.path.isfile(dense_final) and os.path.isdir(rows_final)
    want_final = dense_to_rows(dense_final)
    got_final = RowStats.open(rows_final).tables()
    assert table_differences(want_final, got_final) == []
    # Verify merge/split fragments were actually exercised
    assert len(got_final.fragments["track"]) > 0

    # 3. Round-trip write_dense_netcdf from rows_final matches dense_final
    rebuilt_nc = str(tmp_path / "rebuilt_final.nc")
    write_dense_netcdf(rows_final, outfile=rebuilt_nc, block_tracks=1)
    assert table_differences(want_final, dense_to_rows(rebuilt_nc)) == []

    # 4. mapfeature_driver vs mapfeature_driver_rows produce identical pixel files
    pix_dense = str(tmp_path / "pix_dense") + "/"
    pix_rows = str(tmp_path / "pix_rows") + "/"
    mapfeature_driver(dict(config_dense, pixeltracking_outpath=pix_dense), trackstats_filebase=config_dense["finalstats_filebase"])
    mapfeature_driver_rows(dict(config_rows, pixeltracking_outpath=pix_rows), trackstats_filebase=config_rows["finalstats_filebase"])

    dense_files = sorted(os.listdir(pix_dense))
    rows_files = sorted(os.listdir(pix_rows))
    assert dense_files == rows_files and len(dense_files) == 6
    for fname in dense_files:
        with xr.open_dataset(os.path.join(pix_dense, fname)) as a, xr.open_dataset(os.path.join(pix_rows, fname)) as b:
            assert set(a.data_vars) == set(b.data_vars)
            for v in a.data_vars:
                np.testing.assert_array_equal(a[v].values, b[v].values)

    # 5. Visualization trackstats readers transparently read .rows (and .nc path fallback when .nc is absent)
    os.remove(dense_final)
    dt_thres = datetime.timedelta(minutes=60)
    if feature_type == "generic":
        td = get_generic_track_stats(dense_final, "2020-01-01T00", "2020-01-02T00", dt_thres)
        assert td["ntracks"] == len(got_final.duration)
    else:
        td = get_cartesian_track_stats(dense_final, "2020-01-01T00", "2020-01-02T00", dt_thres, xscale=1e-3, yscale=1e-3, with_pf=False)
        assert td["ntracks"] == len(got_final.duration)


def test_rowsdump_config_files_supports_generic_coldpool_cell_and_tb_only(tmp_path):
    """rowsdump config_files() discovers statistics files for generic, coldpool, radar_cells, and tb_only configs."""
    import yaml

    cases = [
        ("generic", {"finalstats_filebase": "trackstats_final_"}, ["trackstats", "mergesplit"]),
        ("coldpool", {"finalstats_filebase": "trackstats_final_"}, ["trackstats", "mergesplit"]),
        ("radar_cells", {"run_cellpcp": True, "cellpcp_out_filebase": "trackstats_rain_"}, ["trackstats", "cellpcp"]),
        ("tb_only", {"mcstbstats_filebase": "mcs_tracks_", "mcsfinal_filebase": "mcs_tracks_final_"}, ["identifymcs", "speed"]),
    ]
    for ftype, extra, expected_steps in cases:
        cfg_path = tmp_path / f"cfg_{ftype}.yml"
        cfg = {
            "root_path": str(tmp_path / ftype),
            "stats_path_name": "stats",
            "startdate": "20200101.0000",
            "enddate": "20200102.0000",
            "feature_type": ftype,
            **extra,
        }
        cfg_path.write_text(yaml.safe_dump(cfg))
        entries = config_files(str(cfg_path))
        assert [e["step"] for e in entries] == expected_steps
