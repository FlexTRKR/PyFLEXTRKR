"""
Tests of the Zarr (HEALPix) input of idfeature for Tb+PF: a local store that is not in a catalog (healpix_path, healpix_basename), the name of the
HEALPix pixel dimension, the frames without data (manifest) and the output check that counts the time steps of the store.

The stores are small synthetic HEALPix stores (nside 64, about 0.9 degree) with one cold cloud and rain below it; no downloads, no Dask cluster.
"""
import glob
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

hp = pytest.importorskip("healpix")
pytest.importorskip("zarr")

from pyflextrkr.idfeature_driver import count_input_frames, find_zarr_store, idfeature_driver, open_zarr_input
from pyflextrkr.step_outputs import check_step_outputs, read_idfeature_manifest

NSIDE = 64                                                  # HEALPix resolution of the synthetic stores
TIMES = pd.date_range("2020-02-01", periods=6, freq="h")    # times of the stores
N_PERIOD = 4                                                # times in the period of the config (the first four)


def _write_store(path, cell_dimname, nan_time=None):
    """
    Write a synthetic HEALPix store (nested): OLR with a cold cloud centered at 5N, 20E and precipitation below it.

    Args:
        path: string
            Path of the store.
        cell_dimname: string
            Name of the HEALPix pixel dimension.
        nan_time: int (default: None)
            Index of a time with missing OLR (the last hour of the UM stores is like that); None: no missing data.

    Returns:
        None
    """
    npix = hp.nside2npix(NSIDE)
    lon, lat = hp.pix2ang(NSIDE, np.arange(npix), nest=True, lonlat=True)
    cloud = np.hypot(lon - 20, lat - 5) < 6
    olr = np.where(cloud, 100.0, 280.0)[None, :].repeat(len(TIMES), axis=0).astype("f4")        # 100 W/m2 is a Tb of about 210 K
    pcp = np.where(cloud, 5.0 / 3600, 0.0)[None, :].repeat(len(TIMES), axis=0).astype("f4")     # 5 mm/h in kg m-2 s-1
    if nan_time is not None:
        olr[nan_time] = np.nan
    dims = ("time", cell_dimname)
    ds = xr.Dataset({"rlut": (dims, olr), "pr": (dims, pcp), "tas": (dims, np.zeros_like(olr))},
                    coords={"time": TIMES, cell_dimname: np.arange(npix), "crs": ((), 0, {"healpix_nside": NSIDE, "healpix_order": "nest"})})
    ds.chunk({"time": 1}).to_zarr(path, consolidated=True)


def _config(tmp_path, store, **overrides):
    """
    The config of idfeature for a synthetic store: the thresholds of the global Tb+PF templates.

    Args:
        tmp_path: pathlib.Path
            Folder of the store, the land mask and the outputs.
        store: string
            healpix_basename.
        **overrides:
            Keys to change or add.

    Returns:
        config: dictionary
    """
    # The target grid (0.5 degree) comes from the land mask file
    mask = str(tmp_path / "landmask.nc")
    if not os.path.isfile(mask):
        lat, lon = np.arange(-19.75, 20, 0.5), np.arange(0.25, 60, 0.5)
        xr.Dataset({"landseamask": (("lat", "lon"), np.zeros((lat.size, lon.size)))}, coords={"lat": lat, "lon": lon}).to_netcdf(mask)
    out = str(tmp_path / "tracking") + "/"
    os.makedirs(out, exist_ok=True)
    start, end = TIMES[0], TIMES[N_PERIOD - 1]
    config = {
        "feature_type": "tb_pf", "input_format": "zarr", "healpix_path": str(tmp_path) + "/", "healpix_basename": store,
        "olr2tb": True, "olr_varname": "rlut", "pcp_varname": "pr", "pcp_convert_factor": 3600.0,
        "startdate": start.strftime("%Y%m%d.%H%M"), "enddate": end.strftime("%Y%m%d.%H%M"),
        "start_basetime": start.timestamp(), "end_basetime": end.timestamp(),
        "run_parallel": 0, "clouddata_path": "", "databasename": "", "time_format": "yyyymoddhh", "clouddatasource": "model",
        "landmask_filename": mask, "time_dimname": "time", "x_dimname": "lon", "y_dimname": "lat",
        "time_coordname": "time", "x_coordname": "lon", "y_coordname": "lat",
        "tracking_outpath": out, "cloudid_filebase": "cloudid_", "pixel_radius": 50.0, "area_method": "fixed", "datatimeresolution": 1.0,
        "mincoldcorepix": 4, "smoothwindowdimensions": 3, "medfiltsize": 5, "geolimits": [-60, -360, 60, 360], "area_thresh": 800,
        "miss_thresh": 0.4, "cloudtb_core": 225.0, "cloudtb_cold": 241.0, "cloudtb_warm": 261.0, "cloudtb_cloud": 261.0,
        "absolutetb_threshs": [160, 330], "warmanvilexpansion": 0, "cloudidmethod": "label_grow", "linkpf": 1, "pf_smooth_window": 3,
        "pf_dbz_thresh": 3, "pf_link_area_thresh": 648.0, "fillval": -9999,
        "feature_varname": "feature_number", "nfeature_varname": "nfeatures", "featuresize_varname": "npix_feature",
    }
    config.update(overrides)
    return config


@pytest.mark.parametrize("cell_dimname", ["cell", "healpix_index"])
def test_local_store_any_pixel_dimension(tmp_path, cell_dimname):
    """A local store is tracked whatever its pixel dimension is called: one cloudid file per time of the period, with the cloud and its rain."""
    _write_store(str(tmp_path / "um.PT1H.hp_z6.zarr"), cell_dimname)
    config = _config(tmp_path, "um.PT1H.hp_z6")
    idfeature_driver(config)
    files = sorted(glob.glob(config["tracking_outpath"] + "cloudid_*.nc"))
    assert len(files) == N_PERIOD
    with xr.open_dataset(files[0]) as ds:
        assert int(ds["nfeatures"].squeeze()) == 1
        cloud = ds["feature_number"].squeeze().values > 0
        pcp = ds["pr"].squeeze().values if "pr" in ds else ds["precipitation"].squeeze().values
        # The cloud is at 5N, 20E and its rain is 5 mm/h
        lat2d, lon2d = np.broadcast_arrays(ds["latitude"].squeeze().values, ds["longitude"].squeeze().values)
        assert abs(lat2d[cloud].mean() - 5) < 0.5 and abs(lon2d[cloud].mean() - 20) < 0.5
        assert np.nanmax(pcp) == pytest.approx(5.0, rel=1e-3)
    # The step check counts the time steps of the store
    ok, message = check_step_outputs("idfeature", config, strict=True)
    assert ok and f"{N_PERIOD} time steps of the zarr input" in message


def test_frame_without_data_is_counted(tmp_path):
    """A frame with missing OLR has no cloudid file; the manifest counts it, and the outputs are complete for the check."""
    _write_store(str(tmp_path / "store.zarr"), "healpix_index", nan_time=N_PERIOD - 1)
    config = _config(tmp_path, "store")
    idfeature_driver(config)
    assert len(glob.glob(config["tracking_outpath"] + "cloudid_*.nc")) == N_PERIOD - 1
    assert read_idfeature_manifest(config, N_PERIOD)["n_calls_skipped"] == 1
    assert check_step_outputs("idfeature", config, strict=True)[0]
    # A lost file is still found
    os.remove(sorted(glob.glob(config["tracking_outpath"] + "cloudid_*.nc"))[0])
    assert not check_step_outputs("idfeature", config, strict=True)[0]


def test_open_zarr_input_variables_and_period(tmp_path):
    """Only the variables of the config are kept, and pass_varname adds to them; a wrong name is an error that lists the variables."""
    _write_store(str(tmp_path / "store.zarr"), "cell")
    config = _config(tmp_path, "store")
    ds = open_zarr_input(config)
    assert sorted(ds.data_vars) == ["pr", "rlut"] and sorted(ds.coords) == ["crs", "time"]       # not the index of the pixels
    assert ds.sizes["time"] == N_PERIOD == count_input_frames(config)
    assert "tas" in open_zarr_input(dict(config, pass_varname=["tas"]))
    with pytest.raises(KeyError, match="OLR not found.*rlut"):
        open_zarr_input(dict(config, olr_varname="OLR"))


def test_find_zarr_store(tmp_path):
    """The exact name wins (z1 is not z10), the beginning of a name works if one store fits, and none or several are errors."""
    for name in ("data.z1", "data.z10", "other.z9"):
        os.makedirs(tmp_path / f"{name}.zarr")
    find = lambda name: os.path.basename(find_zarr_store({"healpix_path": str(tmp_path), "healpix_basename": name}))
    assert find("data.z1") == "data.z1.zarr" and find("data.z10.zarr") == "data.z10.zarr" and find("other") == "other.z9.zarr"
    with pytest.raises(ValueError, match="2 zarr stores"):
        find("data")
    with pytest.raises(FileNotFoundError):
        find("nothing")
