"""
Tests of the remap step (pyflextrkr/remap_driver.py): the settings, the times of the input files (both conventions of the SCREAM files, the file of one hour
between them, missing, double and truncated input, noleap), the tasks, the packing, the output files and their names, the output check, the weights
job of the campaign generator, the check of the raw files before a submission (check_input, RAW_DIR / --raw-dir of the generator, the command
check-input), and the whole step with the real NCO programs on a small grid (skipped where they are not installed).
"""
import datetime
import json
import os
import shutil
import sys

import cftime
import numpy as np
import pytest
import xarray as xr
import yaml
from netCDF4 import Dataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "config"))
import generate_tbpf_mcstracking_scripts as G  # noqa: E402

from pyflextrkr import remap_driver as R  # noqa: E402
from pyflextrkr.ft_utilities import get_basetime_from_string, subset_files_timerange  # noqa: E402

TEMPLATE = os.path.join(REPO, "config", "config_mcs_tbpf_e3sm_0p1deg_template.yml")
HAVE_NCO = all((R.DEFAULT_NCO_BIN and os.path.exists(os.path.join(R.DEFAULT_NCO_BIN, p))) or shutil.which(p) for p in ("ncremap", "ncks", "ncap2", "ncrcat", "ESMF_RegridWeightGen"))
OLR = {"out": "OLR", "expr": "OLR", "scale_factor": 0.01}
PCP = {"out": "PRECT", "expr": "PRECC+PRECL", "scale_factor": 1.0e-10}
T = get_basetime_from_string


def _block(tmp_path, **kwargs):
    block = {"input_path": str(tmp_path / "raw"), "input_pattern": "raw.%Y-%m-%d-*.nc", "src_name": "src", "dst_grid_file": str(tmp_path / "dst.nc"),
             "dst_name": "dst", "map_dir": str(tmp_path / "maps"), "variables": [dict(OLR), dict(PCP)]}
    block.update(kwargs)
    return block


def _config(tmp_path, start, end, **kwargs):
    os.makedirs(tmp_path / "tracking", exist_ok=True)
    return {"startdate": start, "enddate": end, "start_basetime": T(start), "end_basetime": T(end), "datatimeresolution": 1.0,
            "clouddata_path": str(tmp_path / "remapped") + "/", "clouddata_subdir_format": "%Y%m", "databasename": "olr_pcp_",
            "time_format": "yyyymoddhh", "tracking_outpath": str(tmp_path / "tracking") + "/", "remap": _block(tmp_path, **kwargs)}


def _raw_file(tmp_path, first, hours, calendar="noleap", lat=None, lon=None, values=None, fmt="NETCDF3_64BIT_OFFSET"):
    """A raw file raw.<date>-<seconds>.nc with `hours` hourly times from `first` (year, month, day, hour)."""
    os.makedirs(tmp_path / "raw", exist_ok=True)
    start = cftime.datetime(*first, calendar=calendar)
    path = str(tmp_path / "raw" / f"raw.{start.strftime('%Y-%m-%d')}-{first[3] * 3600:05d}.nc")
    lat, lon = (np.arange(-85.0, 90, 10), np.arange(5.0, 360, 10)) if lat is None else (lat, lon)
    with Dataset(path, "w", format=fmt) as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)
        var = ds.createVariable("time", "f8", ("time",))
        var.units, var.calendar = "days since 2019-08-01 00:00:00", calendar
        numbers = cftime.date2num(start, var.units, calendar) + np.arange(hours) / 24.0
        for name, axis, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            v = ds.createVariable(name, "f8", (name,))
            v.units = units
            v[:] = axis
        for name in ("OLR", "PRECC", "PRECL"):
            v = ds.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=np.float32(3.402824e33))
            v.units, v.long_name = ("W/m2" if name == "OLR" else "m/s"), name
            v[:] = np.zeros((hours, lat.size, lon.size)) if values is None else values[name]
        var[:] = numbers
    return path


def _infos(tmp_path):
    return [R.scan_file(str(p), "time") for p in sorted((tmp_path / "raw").glob("*.nc"))]


########################################################################################################################
# Settings
########################################################################################################################
def test_settings_have_defaults_and_wrong_values_are_refused(tmp_path):
    s = R.remap_settings({"remap": _block(tmp_path)})
    assert (s["pack"], s["output_hours"], s["deflate"], s["default_method"]) == ("int32", 1, 1, "conserve")
    assert s["variables"][1]["sources"] == ["PRECC", "PRECL"] and R.map_paths(s) == {"conserve": str(tmp_path / "maps" / "map_src_to_dst_conserve.nc")}
    two = R.remap_settings({"remap": _block(tmp_path, variables=[dict(OLR, method="bilinear"), dict(PCP)])})
    assert list(R.map_paths(two)) == ["bilinear", "conserve"]
    for change, text in (({"pack": "int8"}, "pack"), ({"output_hours": 5}, "output_hours"), ({"typo": 1}, "unknown"), ({"workers": 0}, "workers"),
                         ({"src_name": None}, "src_name"), ({"variables": [dict(OLR, expr="OLR*2")]}, "expr"), ({"map_dir": None}, "map_dir"),
                         ({"variables": [dict(OLR), dict(OLR)]}, "twice"), ({"variables": [{"out": "OLR"}]}, "scale_factor")):
        with pytest.raises(ValueError, match=text):
            R.remap_settings({"remap": _block(tmp_path, **change)})
    R.remap_settings({"remap": _block(tmp_path, variables=[{"out": "OLR"}], pack="float32")})
    assert R.grid_name("/a/ne1024pg2_scrip_20221011.nc") == "ne1024pg2_20221011" and R.grid_name("SCRIP_IMERG.nc") == "IMERG"


########################################################################################################################
# Times
########################################################################################################################
def test_the_time_coordinate_decides_not_the_name_of_the_file(tmp_path):
    # the SCREAM files: 00:00-23:00, a file of one hour, then 01:00-24:00
    _raw_file(tmp_path, (2019, 9, 28, 0), 24)
    _raw_file(tmp_path, (2019, 9, 29, 0), 24)
    one = _raw_file(tmp_path, (2019, 9, 30, 0), 1)
    _raw_file(tmp_path, (2019, 9, 30, 1), 24)
    _raw_file(tmp_path, (2019, 10, 1, 1), 24)
    index = R.find_times(_infos(tmp_path), T("20190929.0000"), T("20191001.0000"), 3600)
    assert [t for t, _, _ in index] == list(range(T("20190929.0000"), T("20191001.0000") + 1, 3600)) and len(index) == 49
    assert index[24] == (T("20190930.0000"), one, 0)
    # the seam hour is the last of the file of the day before
    assert index[-1][1].endswith("raw.2019-09-30-03600.nc") and index[-1][2] == 23
    # the files that are opened are those near the period: the days of the period, two days more before it and one day more after it
    _raw_file(tmp_path, (2019, 9, 26, 0), 24)
    s = R.remap_settings({"remap": _block(tmp_path)})
    assert len(R.input_files(s, T("20190930.0000"), T("20190930.0600"))) == 5
    assert len(R.input_files(dict(s, input_pattern="raw.*.nc"), T("20190930.0000"), T("20190930.0600"))) == 6


def test_a_noleap_run_finds_the_first_hour_of_march_in_the_file_of_28_february(tmp_path):
    # SCREAM files after a restart hold 01:00 to 24:00 of their day; the model calendar (noleap) has no 29 February 2020, so the hour
    # 1 March 00:00 is the last of the file of 28 February (the P4K track job of March 2020 failed on this, 2026-12-04)
    for day in ((2020, 2, 25), (2020, 2, 27), (2020, 2, 28), (2020, 3, 1), (2020, 3, 2)):
        _raw_file(tmp_path, (*day, 1), 24)
    s = R.remap_settings({"remap": _block(tmp_path)})
    files = R.input_files(s, T("20200301.0000"), T("20200302.0000"))
    # the Gregorian days 28 February .. 3 March: the file of 28 February, not those of 25 and 27 February
    assert [os.path.basename(f) for f in files] == ["raw.2020-02-28-03600.nc", "raw.2020-03-01-03600.nc", "raw.2020-03-02-03600.nc"]
    # every hour of the period once; the first is the last hour of the file of 28 February
    index = R.find_times([R.scan_file(f, "time") for f in files], T("20200301.0000"), T("20200302.0000"), 3600)
    assert len(index) == 25 and index[0][1].endswith("raw.2020-02-28-03600.nc") and index[0][2] == 23


def test_missing_double_and_truncated_input_stops_with_the_list(tmp_path):
    _raw_file(tmp_path, (2019, 9, 1, 0), 24)
    cut = _raw_file(tmp_path, (2019, 9, 3, 0), 24)
    with pytest.raises(ValueError, match=r"missing: 2019-09-02 00:00, 2019-09-02 01:00.*\(24 in all\)|missing: 2019-09-02 00:00"):
        R.find_times(_infos(tmp_path), T("20190901.0000"), T("20190903.2300"), 3600)
    # a copy that has not finished
    _raw_file(tmp_path, (2019, 9, 2, 0), 24)
    with open(cut, "r+b") as f:
        f.truncate(os.path.getsize(cut) // 2)
    with pytest.raises(ValueError, match="truncated"):
        R.find_times(_infos(tmp_path), T("20190901.0000"), T("20190903.2300"), 3600)
    # it does not matter for a period that it is not in
    assert len(R.find_times(_infos(tmp_path), T("20190901.0000"), T("20190902.2300"), 3600)) == 48
    # one hour twice
    _raw_file(tmp_path, (2019, 9, 2, 23), 2)
    with pytest.raises(ValueError, match="twice: 2019-09-02 23:00"):
        R.find_times(_infos(tmp_path), T("20190901.0000"), T("20190902.2300"), 3600)


def test_a_noleap_year_has_no_29_february_and_a_standard_one_has(tmp_path):
    start, end = T("20200228.0000"), T("20200301.0000")
    assert len(R.expected_times(start, end, 3600, noleap=True)) == 25 and len(R.expected_times(start, end, 3600)) == 49
    _raw_file(tmp_path, (2020, 2, 28, 0), 24)
    _raw_file(tmp_path, (2020, 3, 1, 0), 24)
    assert len(R.find_times(_infos(tmp_path), start, end, 3600)) == 25
    for p in (tmp_path / "raw").glob("*.nc"):
        p.unlink()
    _raw_file(tmp_path, (2020, 2, 28, 0), 24, calendar="standard")
    _raw_file(tmp_path, (2020, 3, 1, 0), 24, calendar="standard")
    with pytest.raises(ValueError, match="missing: 2020-02-29 00:00"):
        R.find_times(_infos(tmp_path), start, end, 3600)


def test_times_between_the_full_hours_keep_their_phase():
    half = [{"path": "a", "times": [T("20190901.0030") + 3600 * h for h in range(24)], "calendar": "noleap", "units": "", "problem": ""}]
    assert [e[0] % 3600 for e in R.find_times(half, T("20190901.0000"), T("20190901.0600"), 3600)] == [1800] * 6


########################################################################################################################
# Output files, tasks, packing
########################################################################################################################
def test_the_names_are_those_that_idfeature_reads(tmp_path):
    config = _config(tmp_path, "20190930.2200", "20191001.0100")
    for fmt in ("yyyymoddhh", "yyyymodd_hhmmss", "yyyy-mo-dd_hh-mm-ss"):
        config["time_format"] = fmt
        paths = [R.output_path(config, T("20190930.2200") + 3600 * h) for h in range(4)]
        for p in paths:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").close()
        files, times, _, _ = subset_files_timerange(config["clouddata_path"], config["databasename"], config["start_basetime"], config["end_basetime"],
                                                    time_format=fmt, subdir_format=config["clouddata_subdir_format"])
        assert [os.path.normpath(f) for f in files] == [os.path.normpath(p) for p in paths]
        assert list(times) == [T("20190930.2200") + 3600 * h for h in range(4)]
        shutil.rmtree(config["clouddata_path"])


def test_tasks_follow_the_input_files_and_long_output_files_take_two_of_them(tmp_path):
    config = _config(tmp_path, "20191001.0000", "20191002.2300")
    # files of 01:00 to 24:00
    index = [(T("20191001.0000") + 3600 * h, f"file{(h - 1) // 24}", (h - 1) % 24) for h in range(48)]
    hourly = R.make_tasks(R.output_blocks(config, index, 1))
    assert [len(t) for t in hourly] == [1, 24, 23]
    daily = R.output_blocks(config, index, 24)
    assert [len(b["entries"]) for b in daily] == [24, 24] and [len(t) for t in R.make_tasks(daily)] == [1, 1]
    assert {e[1] for e in daily[0]["entries"]} == {"file-1", "file0"} and daily[0]["path"].endswith("olr_pcp_2019100100.nc")
    # a file of a month is split into tasks of at most 24 times
    month = [(T("20191001.0000") + 3600 * h, "month", h) for h in range(50)]
    assert [len(t) for t in R.make_tasks(R.output_blocks(config, month, 1))] == [24, 24, 2]


@pytest.mark.parametrize("pack", ["int32", "int16", "float32"])
def test_packing_keeps_the_values_to_half_a_scale_factor_and_never_clips(pack):
    var = {"out": "x", "scale_factor": 0.01, "add_offset": 200.0}
    x = np.array([[90.123, 340.456], [1.0e20, np.nan]])
    stored = R.pack_field(x, var, pack)
    assert stored.dtype == R.PACK_TYPES[pack] and np.all(stored[1] == R.FILL_VALUES[pack])
    back = stored[0] if pack == "float32" else stored[0] * 0.01 + 200.0
    np.testing.assert_allclose(back, x[0], atol=0.00501)
    if pack != "float32":
        with pytest.raises(OverflowError, match="do not fit"):
            R.pack_field(np.array([1.0e9]), var, pack)
    # 3-km rain of 700 mm/h in m/s fits int32
    assert R.pack_field(np.array([700 / 3.6e6]), {"out": "p", "scale_factor": 1e-10, "add_offset": 0.0}, "int32")[0] == round(700 / 3.6e6 / 1e-10)


def test_scrip_file_of_a_grid_and_back(tmp_path):
    lat, lon = np.arange(-59.5, 60, 1.0), np.arange(-179.5, 180, 1.0)
    R.write_scrip(str(tmp_path / "s.nc"), lat, lon, "t")
    la, lo, is_scrip = R.read_destination(str(tmp_path / "s.nc"))
    assert is_scrip and np.array_equal(la, lat) and np.array_equal(lo, lon)
    with Dataset(tmp_path / "s.nc") as ds:
        assert ds["grid_corner_lat"][0].tolist() == [-60, -60, -59, -59] and ds["grid_corner_lon"][0].tolist() == [-180, -179, -179, -180]
    # centres at the poles: the cells end there
    assert R.axis_edges(np.array([-90.0, 0.0, 90.0]), 90.0).tolist() == [-90, -45, 45, 90]


########################################################################################################################
# The generator
########################################################################################################################
def _template_with_remap(tmp_path, **kwargs):
    with open(TEMPLATE) as f:
        text = G.set_key(f.read(), "run_remap", True)
    config = yaml.safe_load(text)
    if "remap" in config:
        # The block of the template, replaced by the one of the test
        text = text[:text.index("\nremap:")] + "\n" + "\n".join(
            line for line in text[text.index("\nremap:") + 1:].splitlines()[1:] if line and not line.startswith((" ", "#")))
    path = tmp_path / "template.yml"
    path.write_text(text + "\n" + yaml.safe_dump({"remap": _block(tmp_path, **kwargs)}))
    return str(path)


def _campaign(tmp_path, template, **kwargs):
    return G.build_campaign(G.month_range("2009-01", "2009-03"), template, str(tmp_path / "out"), str(tmp_path / "in"), str(tmp_path / "root"),
                            account="m9999", **kwargs)


def test_the_weights_are_a_job_of_their_own_only_if_they_do_not_exist(tmp_path):
    template = _template_with_remap(tmp_path)
    jobs = _campaign(tmp_path, template)
    assert [j["name"] for j in jobs] == ["weights", "track200901", "track200902", "track200903", "stats200901_200903"]
    assert all(j["needs"] == ["weights"] for j in jobs[1:4]) and jobs[4]["needs"] == [j["name"] for j in jobs[1:4]]
    with open(jobs[0]["script"]) as f:
        assert f"python -m pyflextrkr.remap_driver make-weights {jobs[0]['config']}" in f.read()
    # the step is on in the track jobs and off in the stats job
    flags = [yaml.safe_load(open(j["config"]))["run_remap"] for j in jobs[1:]]
    assert flags == [True, True, True, False]
    os.makedirs(tmp_path / "maps")
    (tmp_path / "maps" / "map_src_to_dst_conserve.nc").write_text("")
    assert [j["name"] for j in _campaign(tmp_path, template)][0] == "track200901" and _campaign(tmp_path, template)[0]["needs"] == []


def test_the_generator_refuses_a_wrong_block_and_long_files_for_stitched_months(tmp_path):
    with pytest.raises(SystemExit, match="pack"):
        _campaign(tmp_path, _template_with_remap(tmp_path, pack="int8"))
    long = _template_with_remap(tmp_path, output_hours=24)
    with pytest.raises(SystemExit, match="output_hours"):
        _campaign(tmp_path, long)
    assert [j["kind"] for j in _campaign(tmp_path, long, chunk_size=1)] == ["weights", "month", "month", "month"]


def test_the_template_without_the_step_makes_the_same_jobs_as_before(tmp_path):
    jobs = _campaign(tmp_path, TEMPLATE)
    assert [j["kind"] for j in jobs] == ["track"] * 3 + ["stats"] and not any(yaml.safe_load(open(j["config"])).get("run_remap") for j in jobs)


########################################################################################################################
# The check of the input before a submission (check_input, the generator, the command check-input)
########################################################################################################################
def _raw_days(tmp_path, first_day, n_days, skip=()):
    """Raw files of n_days days of 24 hours (00:00-23:00) from first_day (year, month, day), without the days in skip; returns the paths."""
    first = cftime.datetime(*first_day, calendar="noleap")
    days = [first + datetime.timedelta(days=d) for d in range(n_days)]
    # Loop over the days: one raw file of 24 hours each, except the days that are left out
    return [_raw_file(tmp_path, (d.year, d.month, d.day, 0), 24) for d in days if (d.month, d.day) not in skip]


def test_check_input_counts_the_hours_and_finds_missing_double_and_unwritten_files(tmp_path):
    files = _raw_days(tmp_path, (2019, 9, 1), 3)
    config = _config(tmp_path, "20190901.0000", "20190903.2300")
    # complete: the hours of the period and the files that hold them; a shorter period of the same files
    assert R.check_input(config, workers=2) == (72, 3)
    assert R.check_input(config, T("20190902.0000"), T("20190902.0500"), workers=2) == (6, 1)
    # one hour twice
    extra = _raw_file(tmp_path, (2019, 9, 2, 23), 2)
    with pytest.raises(ValueError, match="twice: 2019-09-02 23:00"):
        R.check_input(config, workers=2)
    os.remove(extra)
    # a day missing
    os.remove(files[1])
    with pytest.raises(ValueError, match="missing: 2019-09-02 00:00"):
        R.check_input(config, workers=2)
    # no file at all for the period
    with pytest.raises(ValueError, match="no input file"):
        R.check_input(config, T("20191001.0000"), T("20191001.2300"), workers=2)
    # a file with holes: its final size, but its blocks not written (as a parallel copy that has not finished); the netCDF header is complete,
    # so only the blocks on disk show it
    _raw_file(tmp_path, (2019, 9, 2, 0), 24)
    with open(files[2], "r+b") as f:
        f.truncate(os.path.getsize(files[2]) * 20)
    if os.stat(files[2]).st_blocks * 512 >= 0.95 * os.path.getsize(files[2]):
        pytest.skip("the file system of tmp_path has no sparse files")
    with pytest.raises(ValueError, match="holes"):
        R.check_input(config, workers=2)


def test_raw_dir_fills_the_template_and_the_generator_checks_the_raw_files_of_every_job(tmp_path, monkeypatch, capsys):
    template = _template_with_remap(tmp_path, input_path="RAW_DIR/")
    periods = G.month_range("2009-01", "2009-02")
    # without --raw-dir the placeholder is left: refused before a file is written
    with pytest.raises(SystemExit, match="RAW_DIR"):
        G.build_campaign(periods, template, str(tmp_path / "out"), str(tmp_path / "in"), str(tmp_path / "root"), account="m9999")
    jobs = G.build_campaign(periods, template, str(tmp_path / "out"), str(tmp_path / "in"), str(tmp_path / "root"), account="m9999",
                            raw_dir=str(tmp_path / "raw") + "/")
    assert [j["name"] for j in jobs] == ["weights", "track200901", "track200902", "stats200901_200902"]
    assert all(yaml.safe_load(open(j["config"]))["remap"]["input_path"] == str(tmp_path / "raw") + "/" for j in jobs)
    # the raw files of 1 January to 1 March (the shared seam hour) without 10 February: the February job is not complete
    _raw_days(tmp_path, (2009, 1, 1), 60, skip=[(2, 10)])
    n_checked, problems = G.check_raw_input(jobs, workers=2)
    assert n_checked == 2 and len(problems) == 1 and problems[0].startswith("track200902: ") and "missing: 2009-02-10 00:00" in problems[0]
    # only the listed jobs are checked (--jobs)
    assert G.check_raw_input(jobs, names=["track200901", "stats200901_200902"], workers=2) == (1, [])
    # the command line of the step: the period of one config
    assert R.main(["check-input", jobs[1]["config"]]) == 0
    assert "check-input: 745 times of 20090101.0000 to 20090201.0000 in 32 files, complete" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="missing: 2009-02-10 00:00"):
        R.main(["check-input", jobs[2]["config"]])

    # main of the generator: with --submit nothing is submitted while the raw files are not complete (the submission is replaced, so that a
    # failure of the check cannot reach sbatch)
    def no_submit(*args, **kwargs):
        raise AssertionError("submit was called")
    monkeypatch.setattr(G, "submit", no_submit)
    argv = ["generate", "-s", "2009-01", "-e", "2009-02", "-c", template, "-o", str(tmp_path / "out"), "--account", "m9999",
            "--input-dir", str(tmp_path / "in"), "--root-path", str(tmp_path / "root"), "--raw-dir", str(tmp_path / "raw")]
    monkeypatch.setattr(sys, "argv", argv + ["--submit"])
    with pytest.raises(SystemExit, match="nothing submitted"):
        G.main()
    # without --submit the same check is a warning
    monkeypatch.setattr(sys, "argv", argv)
    assert G.main() == 0
    out = capsys.readouterr().out
    assert "The model output of 1 of 2 jobs that remap is not complete" in out and "WARNING" in out and "Nothing submitted" in out


########################################################################################################################
# The whole step with NCO
########################################################################################################################
@pytest.mark.skipif(not HAVE_NCO, reason="NCO and ESMF are not installed")
@pytest.mark.parametrize("output_hours, pack", [(1, "int32"), (24, "int16")])
def test_the_whole_step_on_a_small_grid(tmp_path, output_hours, pack):
    rng = np.random.default_rng(1)
    lat, lon = np.arange(-87.5, 90, 5.0), np.arange(2.5, 360, 5.0)
    shape = (24, lat.size, lon.size)
    truth = {}
    # two files of 01:00 to 24:00 and one hour before them
    for first, hours in (((2019, 9, 30, 0), 1), ((2019, 9, 30, 1), 24), ((2019, 10, 1, 1), 24)):
        v = {"OLR": rng.uniform(90, 330, shape)[:hours], "PRECC": rng.uniform(0, 1e-5, shape)[:hours], "PRECL": rng.uniform(0, 1e-5, shape)[:hours]}
        _raw_file(tmp_path, first, hours, lat=lat, lon=lon, values=v)
        t0 = T(f"{first[0]}{first[1]:02d}{first[2]:02d}.{first[3]:02d}00")
        truth.update({t0 + 3600 * h: (v["OLR"][h], v["PRECC"][h] + v["PRECL"][h]) for h in range(hours)})
    # destination: 2 x 2 source cells per cell, 60S to 60N, -180 to 180: the conservative means are known
    dlat, dlon = np.arange(-55.0, 60, 10), np.arange(-175.0, 180, 10)
    xr.Dataset(coords={"lat": dlat, "lon": dlon}).to_netcdf(tmp_path / "dst.nc")
    scale = [dict(OLR, scale_factor=0.01, add_offset=200.0), dict(PCP, scale_factor=1.0e-9)]
    config = _config(tmp_path, "20190930.0000", "20191001.2300", output_hours=output_hours, pack=pack, variables=scale, workers=2)
    report = R.remap_driver(config)
    assert report["n_times"] == 48 and report["n_files_written"] == 48 // output_hours and len(report["maps_made"]) == 1
    assert R.check_outputs(config)[0]
    files, _, _, _ = subset_files_timerange(config["clouddata_path"], "olr_pcp_", config["start_basetime"], config["end_basetime"],
                                            time_format="yyyymoddhh", subdir_format="%Y%m")
    assert len(files) == 48 // output_hours
    # the mean of the 2 x 2 cells, weighted with their areas
    w = np.sin(np.radians(lat + 2.5)) - np.sin(np.radians(lat - 2.5))

    def coarse(a):
        a = np.roll(a, 36, axis=1)[6:30]
        ww = np.broadcast_to(w[6:30, None], a.shape)
        block = lambda x: x.reshape(12, 2, 36, 2).sum((1, 3))
        return block(a * ww) / block(ww)

    # the weights applied with numpy: the strict reference (the cell edges of ESMF are great circles, the area means above are not exact for 10 degree cells)
    with Dataset(report["maps_made"][0]["path"]) as ds:
        ds.set_auto_mask(False)
        row, col, weight = ds["row"][:] - 1, ds["col"][:] - 1, ds["S"][:]
    apply = lambda a: np.bincount(row, weights=weight * a.astype(np.float32).ravel()[col], minlength=432).reshape(12, 36)
    half = {"OLR": 0.5 * 0.01, "PRECT": 0.5 * 1.0e-9}

    n = 0
    for f in files:
        with xr.open_dataset(f) as ds:
            np.testing.assert_allclose(ds.lat, dlat)
            for k, t in enumerate(ds.time.values):
                olr, pcp = truth[T(t.strftime("%Y%m%d.%H%M"))]
                for name, native in (("OLR", olr), ("PRECT", pcp)):
                    np.testing.assert_allclose(ds[name].values[k], apply(native), rtol=1e-6, atol=1.001 * half[name])
                    np.testing.assert_allclose(ds[name].values[k], coarse(native), rtol=0.02, atol=half[name])
                n += 1
            assert ds.PRECT.attrs["units"] == "m/s" and ds.OLR.attrs["source_variable"] == "OLR"
    assert n == 48
    # a second run has nothing to do; a file that was lost is made again; files of other settings are not taken
    assert R.remap_driver(config)["n_tasks"] == 0
    os.remove(files[0])
    assert not R.check_outputs(config)[0]
    again = R.remap_driver(config)
    assert again["n_files_written"] == 1 and R.check_outputs(config)[0]
    config["remap"]["variables"][0]["scale_factor"] = 0.02
    assert not R.check_outputs(config)[0]
    with pytest.raises(SystemExit, match="other settings"):
        R.remap_driver(config)
    # nothing is left behind
    assert not os.path.exists(os.path.join(config["clouddata_path"], "_tmp_remap")) and json.load(open(R.report_path(config)))["n_times"] == 48


@pytest.mark.skipif(not HAVE_NCO, reason="NCO and ESMF are not installed")
def test_missing_input_stops_the_step_before_any_work(tmp_path):
    _raw_file(tmp_path, (2019, 9, 30, 0), 24)
    xr.Dataset(coords={"lat": np.arange(-55.0, 60, 10), "lon": np.arange(-175.0, 180, 10)}).to_netcdf(tmp_path / "dst.nc")
    config = _config(tmp_path, "20190930.0000", "20191001.2300")
    with pytest.raises(SystemExit, match="missing: 2019-10-01 00:00"):
        R.remap_driver(config)
    assert not os.path.exists(tmp_path / "maps") and not os.path.exists(tmp_path / "remapped")
