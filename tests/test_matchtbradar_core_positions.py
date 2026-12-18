"""
Regression test of the convective-core positions written by matchtbradar_func.matchtbpf_singlefile (Tb + 3-D radar MCS tracking).

Until 2026-12 the output dictionary had "pf_corelat": pf_corelon (a copy-paste error from PR #42), so every core latitude in the
radar3d MCS statistics was the core longitude. The test builds one synthetic cloudid file whose latitudes and longitudes cannot be
confused (30-34 N, 100-95 W), runs the function on it and checks that every pf_core lat/lon output holds the position it is named for.
No real data is needed.
"""

import logging

import numpy as np
import pytest
import xarray as xr

from pyflextrkr.matchtbradar_func import matchtbpf_singlefile

NY, NX = 40, 50                      # grid size of the synthetic cloudid file
LAT0, LAT1 = 30.0, 34.0              # latitude range [degrees N]
LON0, LON1 = -100.0, -95.0           # longitude range [degrees E]


def _write_cloudid(path):
    """
    Write a cloudid file with one cloud (feature number 1), a rain area inside it and one convective core inside the rain.

    Args:
        path: pathlib.Path
            File to write.

    Returns:
        core_lat, core_lon: float
            Mean latitude and longitude of the core pixels (the expected core position).
    """
    # The 2-D coordinates of a regular lat-lon grid
    lat1d = np.linspace(LAT0, LAT1, NY)
    lon1d = np.linspace(LON0, LON1, NX)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    # One cloud, a rain area inside it (10 mm/h) and a convective core (sl3d = 2: convective) inside the rain
    feature = np.zeros((NY, NX), dtype=np.int32)
    feature[5:35, 5:45] = 1
    rain = np.zeros((NY, NX), dtype=np.float32)
    rain[10:30, 10:40] = 10.0
    sl3d = np.zeros((NY, NX), dtype=np.float32)
    sl3d[10:30, 10:40] = 3                    # stratiform around the core
    sl3d[18:24, 20:28] = 2                    # the core
    core = sl3d == 2

    # Reflectivity and echo tops: values inside the rain area, zero outside
    refl = np.where(rain > 0, 30.0, 0.0).astype(np.float32)
    refl[core] = 50.0
    echotop = np.where(rain > 0, 8.0, np.nan).astype(np.float32)

    # The variables that matchtbpf_singlefile reads, with a time dimension of 1
    data_vars = {
        "feature_number": (("time", "lat", "lon"), feature[None]),
        "precipitation": (("time", "lat", "lon"), rain[None]),
        "longitude": (("lat", "lon"), lon2d),
        "latitude": (("lat", "lon"), lat2d),
        "reflectivity_comp": (("time", "lat", "lon"), refl[None]),
        "sl3d": (("time", "lat", "lon"), sl3d[None]),
        "base_time": (("time",), np.array([1.6e9])),
    }
    # The echo-top heights of every threshold (the same field is enough here)
    for level in (10, 20, 30, 40, 45, 50):
        data_vars[f"echotop{level}"] = (("time", "lat", "lon"), echotop[None])
    xr.Dataset(data_vars).to_netcdf(path)
    return float(lat2d[core].mean()), float(lon2d[core].mean())


def _config():
    """The config keys that matchtbpf_singlefile needs (a flat 10 km grid, no land mask, no periodic boundary)."""
    return {
        "feature_varname": "feature_number",
        "pf_rr_thres": 2.0,
        "pf_link_area_thresh": 648.0,
        "heavy_rainrate_thresh": 10.0,
        "pixel_radius": 10.0,
        "area_method": "fixed",
        "pbc_direction": "none",
        "nmaxpf": 3,
        "mcs_core_min_area": 0,
        "fillval": -9999,
        "landmask_filename": "",
    }


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    """Run the function once on the synthetic file; returns (out_dict, expected core latitude, expected core longitude)."""
    path = tmp_path_factory.mktemp("radar_match") / "cloudid_20200101_000000.nc"
    core_lat, core_lon = _write_cloudid(path)
    # The cloud has no merging or splitting clouds: one row of merge / split cloud numbers per matched cloud, all 0
    no_merge_split = np.zeros((1, 5), dtype=int)
    out = matchtbpf_singlefile(str(path), np.array([1]), no_merge_split, no_merge_split, _config())
    assert out is not None, "the function returned nothing for a file with one matched cloud"
    return out[0], core_lat, core_lon


def test_one_core_is_found(result):
    """The synthetic cloud has exactly one convective core."""
    out_dict, _, _ = result
    assert int(out_dict["pf_ncore"][0]) == 1


@pytest.mark.parametrize("suffix", ["", "_centroid", "_weightedcentroid"])
def test_core_latitude_is_a_latitude(result, suffix):
    """pf_corelat* lies in the latitude range of the grid, at the core (the old code returned the longitude)."""
    out_dict, core_lat, _ = result
    value = float(out_dict[f"pf_corelat{suffix}"][0, 0])
    assert LAT0 <= value <= LAT1
    assert value == pytest.approx(core_lat, abs=0.2)


@pytest.mark.parametrize("suffix", ["", "_centroid", "_weightedcentroid"])
def test_core_longitude_is_a_longitude(result, suffix):
    """pf_corelon* lies in the longitude range of the grid, at the core."""
    out_dict, _, core_lon = result
    value = float(out_dict[f"pf_corelon{suffix}"][0, 0])
    assert LON0 <= value <= LON1
    assert value == pytest.approx(core_lon, abs=0.2)


def test_every_core_position_name_holds_its_own_array(result):
    """No two pf_core lat/lon names share one array (the old dictionary gave pf_corelat the pf_corelon array)."""
    out_dict, _, _ = result
    names = [k for k in out_dict if k.startswith(("pf_corelat", "pf_corelon"))]
    assert len(names) == 6
    ids = {id(out_dict[k]) for k in names}
    assert len(ids) == len(names), "two core position names point to the same array"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pytest.main([__file__, "-v"])
