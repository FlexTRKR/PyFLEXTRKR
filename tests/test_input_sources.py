"""Tests of the reader of combined and separate input files (pyflextrkr/input_sources.py)."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pyflextrkr.input_sources import (add_input_sources, check_input_variables, fill_missing_variables, minutes_apart, select_pass_variables,
                                      warn_unchecked_sources)

LAT, LON = np.arange(30, 32, 0.5), np.arange(-100, -97, 0.5)
T0 = pd.Timestamp("2021-07-01 00:00")


def field(value):
    """2D field with a different value at every pixel."""
    return (value + np.arange(len(LAT) * len(LON)).reshape(len(LAT), len(LON)) / 100).astype(np.float32)


@pytest.fixture
def setup(tmp_path):
    """Main Dataset with two times, files of two sources (one without coordinates, one with a time coordinate) and the config."""
    main = xr.Dataset({"Tb": (("time", "lat", "lon"), np.stack([field(250), field(260)]))},
                      coords={"time": [T0, T0 + pd.Timedelta("30min")], "lat": LAT, "lon": LON})
    (tmp_path / "rain" / "2021").mkdir(parents=True)
    (tmp_path / "melt").mkdir()
    xr.Dataset({"P": (("lat", "lon"), field(1))}).to_netcdf(tmp_path / "rain" / "2021" / "ST4.2021070100.nc")
    xr.Dataset({"Z0": (("time", "lat", "lon"), field(4000)[None])}, coords={"time": [T0 + pd.Timedelta("1min")], "lat": LAT, "lon": LON}
               ).to_netcdf(tmp_path / "melt" / "m_20210701T00.nc")
    config = dict(time_dimname="time", y_dimname="lat", x_dimname="lon", tb_varname="Tb", pcp_varname="rain", meltlevel_varname="melt",
                  feature_type="tb_pf_radar3d", idclouds_hourly=1, idclouds_minute=0, input_convert={"melt": 0.001}, input_sources={
                      "stageiv": dict(path=str(tmp_path / "rain"), subdir_format="%Y", filename_format="ST4.%Y%m%d%H.nc",
                                      variables=["P"], rename={"P": "rain"}),
                      "era5": dict(path=str(tmp_path / "melt"), filename_format="m_%Y%m%dT%H.nc", variables=["Z0"], rename={"Z0": "melt"})})
    return main, config


def test_separate_files_give_the_combined_dataset(setup):
    """The variables of the separate files are added at the selected time with their new names and units."""
    main, config = setup
    ds = add_input_sources(main, config)
    assert dict(ds.sizes) == {"time": 1, "lat": len(LAT), "lon": len(LON)} and ds.attrs["missing_sources"] == ""
    np.testing.assert_array_equal(ds["Tb"][0], field(250))
    np.testing.assert_array_equal(ds["rain"][0], field(1))
    np.testing.assert_allclose(ds["melt"][0], field(4000) / 1000, rtol=1e-6)
    # The other half hour selects the other Tb; the melting level of another time is an error
    with pytest.raises(ValueError, match="No time within"):
        add_input_sources(main.assign_coords(time=main["time"] + np.timedelta64(20, "m")), dict(config, idclouds_minute=20))


def test_missing_file_is_missing_data_and_wrong_path_is_an_error(setup):
    """A gap of one source gives NaN and is recorded; a folder without any file of the source stops the run."""
    main, config = setup
    later = main.assign_coords(time=main["time"] + np.timedelta64(1, "h"))
    ds = add_input_sources(later, config)
    assert ds.attrs["missing_sources"] == "stageiv,era5" and np.isnan(ds["rain"]).all() and np.isfinite(ds["Tb"]).all()
    config["input_sources"]["era5"]["path"] += "_wrong"
    with pytest.raises(FileNotFoundError, match="era5|m_"):
        add_input_sources(main, config)


def test_grid_and_name_checks(setup):
    """Another grid and a variable that exists already are errors."""
    main, config = setup
    with pytest.raises(ValueError, match="not that of the main file"):
        add_input_sources(main.assign_coords(lat=LAT + 1), config)
    with pytest.raises(ValueError, match="already in the main file"):
        add_input_sources(main.assign(rain=main["Tb"]), config)


def test_fill_missing_variables_and_check(setup, tmp_path):
    """Absent variables are filled and recorded; a name that is in no file is an error."""
    main, config = setup
    config = dict(config, input_sources=None, pass_varname={"qpe": "q"}, input_fill_missing=True)
    ds = fill_missing_variables(add_input_sources(main, config), config)
    assert ds.attrs["missing_sources"] == "rain,melt,qpe" and all(np.isnan(ds[v]).all() for v in ("rain", "melt", "qpe"))
    files = [str(tmp_path / f"{i}.nc") for i in range(3)]
    # Only the last file has the additional variables
    for i, f in enumerate(files):
        (main if i < 2 else main.assign({v: main["Tb"] for v in ("rain", "melt", "qpe")})).to_netcdf(f)
    check_input_variables(files, config)
    with pytest.raises(ValueError, match="qpe"):
        check_input_variables(files[:2], config)


def test_pass_variables(setup):
    """The additional variables get their output names; 3D fields and unknown names are errors."""
    main, _ = setup
    config = dict(pass_varname={"Tb": "tb_in"}, time_dimname="time", y_dimname="lat", x_dimname="lon")
    out = select_pass_variables(main, config, 1)
    assert list(out.data_vars) == ["tb_in"]
    np.testing.assert_array_equal(out["tb_in"], field(260))
    assert select_pass_variables(main, {}) is None
    with pytest.raises(ValueError, match="not variables"):
        select_pass_variables(main, dict(config, pass_varname=["x"]))
    with pytest.raises(ValueError, match="2D field"):
        select_pass_variables(main.expand_dims(z=2), config)


def test_grid_and_time_of_2d_coordinates_and_base_time(setup, tmp_path):
    """Radar files with 2D latitude / longitude and base_time are compared with the main file; files without any give one warning."""
    main, config = setup
    lon2d, lat2d = np.meshgrid(LON, LAT)
    seconds = int(T0.timestamp())

    def radar(lat=lat2d, lon=lon2d, time=seconds):
        """Write a radar file like those of GridRad and MRMS, and add it to the main Dataset."""
        xr.Dataset({"Z": (("time", "lat", "lon"), field(20)[None]), "latitude": (("lat", "lon"), lat.astype(np.float32)),
                    "longitude": (("lat", "lon"), lon.astype(np.float32)), "base_time": (("time",), [time], {"units": "seconds"})}
                   ).to_netcdf(tmp_path / "radar_2021070100.nc")
        return add_input_sources(main.copy(), dict(config, input_sources={"radar": source}, input_convert=None))

    source = dict(path=str(tmp_path), filename_format="radar_%Y%m%d%H.nc", variables=["Z"])
    ds = radar()
    np.testing.assert_array_equal(ds["Z"][0], field(20))
    assert "latitude" not in ds.variables and "base_time" not in ds.variables
    # Upside down, shifted by half a pixel, and of another hour (the names and the sizes of the files are the same)
    with pytest.raises(ValueError, match="latitude .latitude. is not that of the main file"):
        radar(lat=lat2d[::-1])
    with pytest.raises(ValueError, match="longitude .longitude. is not that of the main file"):
        radar(lon=lon2d + 0.25)
    with pytest.raises(ValueError, match="base_time is 2021-07-01 01:00"):
        radar(time=seconds + 3600)
    radar(time=seconds + 120)                          # within input_time_tolerance


def test_one_warning_for_sources_without_coordinates(setup, caplog):
    """The rain file has only its variable; the melting level file has all the coordinates."""
    _, config = setup
    assert warn_unchecked_sources(config, T0) == {"stageiv": ["latitude", "longitude", "time"]}
    assert "stageiv: the files have no latitude, longitude, time" in caplog.text and "era5" not in caplog.text
    assert warn_unchecked_sources(dict(config, input_sources=None), T0) == {}


def test_minutes_apart_goes_around_the_hour():
    """Minute 58 is 2 minutes from the full hour (idclouds_hourly: 1 skipped such times)."""
    assert [int(minutes_apart(m, 0)) for m in (0, 2, 30, 58)] == [0, 2, 30, 2] and minutes_apart(1, 59) == 2 and minutes_apart(29, 30) == 1
