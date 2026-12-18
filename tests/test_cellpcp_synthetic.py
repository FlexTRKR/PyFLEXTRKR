"""
Synthetic tests of the cell rain-matching step (cellpcp_driver): expected values are computed with plain loops over the tracks,
independent of the vectorized code.
"""
import calendar
import datetime

import numpy as np
import pytest
import xarray as xr

from pyflextrkr import cellpcp_driver as C
from pyflextrkr.rowstats import load_trackstats

NY, NX, NSTEP, NTRACK = 20, 24, 6, 3
T0 = calendar.timegm(datetime.datetime(2025, 5, 18, 0, 0, 0).timetuple())
DT = 300


def tstr(t, fmt="%Y%m%d_%H%M%S"):
    """Epoch seconds -> string."""
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(fmt)


def track_steps(track):
    """Time steps at which a track (1-3) exists."""
    return {1: range(0, 6), 2: range(1, 4), 3: range(4, 6)}[track]


@pytest.fixture()
def run(tmp_path):
    """A finished three-track cell tracking (statistics and pixel files) with 5-minute rain files in day folders."""
    pix, stats, rain_dir = tmp_path / "pix", tmp_path / "stats", tmp_path / "rain"
    for d in (pix, stats, rain_dir / "20250518"):
        d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    numbers = np.zeros((NSTEP, NY, NX), dtype=np.int64)
    core = np.zeros_like(numbers)
    rain = np.where(rng.random((NSTEP, NY, NX)) < 0.6, rng.gamma(1.0, 8.0, (NSTEP, NY, NX)), 0.0).astype(np.float32)
    rain[2, 3:5, 2:4] = -3.0                       # special value = missing, inside track 1
    rain[3, :, :12] = np.nan                       # no data at all for track 1 at step 3
    base_time = np.full((NTRACK, 10), np.nan)
    # Loop over tracks and their steps: a 7 x 7 expanded mask around a 3 x 3 cell
    for tr, (y, x) in zip((1, 2, 3), ((2, 1), (10, 14), (9, 2))):
        for k, s in enumerate(track_steps(tr)):
            numbers[s, y:y + 7, x + s % 2:x + 7 + s % 2] = tr
            core[s, y + 2:y + 5, x + 2:x + 5] = tr
            base_time[tr - 1, k] = T0 + DT * s
    lat, lon = np.meshgrid(30 + 0.03 * np.arange(NY), 260 + 0.03 * np.arange(NX), indexing="ij")
    for s in range(NSTEP):
        t = T0 + DT * s
        xr.Dataset({"tracknumber": (("time", "lat", "lon"), numbers[s][None]), "conv_mask_inflated": (("time", "lat", "lon"), numbers[s][None]),
                    "conv_mask": (("time", "lat", "lon"), core[s][None]), "latitude": (("lat", "lon"), lat),
                    "longitude": (("lat", "lon"), lon)}).to_netcdf(pix / f"celltracks_{tstr(t)}.nc")
        xr.Dataset({"PrecipRate": (("time", "y", "x"), rain[s][None])}).to_netcdf(rain_dir / "20250518" / f"MRMS_HRRR_{tstr(t)}.nc")
    start, end = "20250518.0000", "20250518.0025"
    duration = np.isfinite(base_time).sum(axis=1).astype(np.int32)
    xr.Dataset({"base_time": (("tracks", "times"), base_time), "track_duration": ("tracks", duration)}).to_netcdf(
        stats / f"trackstats_{start}_{end}.nc")
    config = {
        "stats_outpath": f"{stats}/", "pixeltracking_outpath": f"{pix}/", "pixeltracking_filebase": "celltracks_",
        "startdate": start, "enddate": end, "start_basetime": T0, "end_basetime": T0 + DT * (NSTEP - 1), "datatimeresolution": DT / 3600,
        "pixel_radius": 3.0, "run_parallel": 0, "clouddata_path": f"{rain_dir}/", "databasename": "MRMS_HRRR_",
        "time_format": "yyyymodd_hhmmss", "clouddata_subdir_format": "%Y%m%d",
    }
    return {"config": config, "numbers": numbers, "core": core, "rain": rain, "dir": rain_dir}


@pytest.mark.parametrize("mask_varname, thresh", [(None, None), ("conv_mask", 5.0)])
def test_values(run, mask_varname, thresh):
    """Every statistic of every (track, time) equals a plain computation, for the default and the unexpanded mask."""
    config = dict(run["config"])
    if mask_varname:
        config.update(cellpcp_mask_varname=mask_varname, cellpcp_rain_thresh=thresh)
    thresh = thresh or 0.1
    masks = run["core"] if mask_varname else run["numbers"]
    ds = load_trackstats(C.cellpcp_driver(config))
    for tr in (1, 2, 3):
        volume = 0.0
        for k, s in enumerate(track_steps(tr)):
            r = run["rain"][s][(run["numbers"][s] == tr) & (masks[s] > 0)].astype(float)
            good = r[np.isfinite(r) & (r >= 0)]
            got = {v: float(ds[v].values[tr - 1, k]) for v in ds.data_vars if v.startswith("rain_")}
            assert got["rain_mask_area"] == pytest.approx(9.0 * r.size)
            assert got["rain_valid_frac"] == pytest.approx(good.size / r.size)
            if good.size == 0:
                assert all(np.isnan(got[v]) for v in ("rain_mean", "rain_max", "rain_p95", "rain_p99", "rain_volume", "rain_area"))
                continue
            assert got["rain_mean"] == pytest.approx(good.mean(), rel=1e-5)
            assert got["rain_max"] == pytest.approx(good.max(), rel=1e-5)
            assert got["rain_p95"] == pytest.approx(np.percentile(good, 95), rel=1e-5)
            assert got["rain_p99"] == pytest.approx(np.percentile(good, 99), rel=1e-5)
            assert got["rain_volume"] == pytest.approx(good.sum() * 9.0, rel=1e-5)
            assert got["rain_area"] == pytest.approx((good > thresh).sum() * 9.0)
            volume += good.sum() * 9.0 * DT / 3600 * 1e-3
        assert float(ds["track_rain_volume"].values[tr - 1]) == pytest.approx(volume, rel=1e-5)
        # Nothing after the end of the track
        assert np.isnan(ds["rain_mean"].values[tr - 1, len(track_steps(tr)):]).all()


def test_one_missing_time_is_nan_and_many_stop_the_run(run):
    """A missing rain file gives NaN only below the allowed fraction; here 1 of 6 is above it, so the run stops."""
    (run["dir"] / "20250518" / f"MRMS_HRRR_{tstr(T0 + DT)}.nc").unlink()
    with pytest.raises(SystemExit):
        C.cellpcp_driver(run["config"])
    old, C.MAX_BAD_FRACTION = C.MAX_BAD_FRACTION, 0.5
    try:
        ds = load_trackstats(C.cellpcp_driver(run["config"]))
    finally:
        C.MAX_BAD_FRACTION = old
    assert np.isnan(ds["rain_mean"].values[1, 0]) and np.isfinite(ds["rain_mean"].values[1, 1])


def test_unknown_statistic_is_refused(run):
    """A typo in cellpcp_stats stops before any work."""
    with pytest.raises(ValueError):
        C.settings(dict(run["config"], cellpcp_stats=["mean", "q95"]))
