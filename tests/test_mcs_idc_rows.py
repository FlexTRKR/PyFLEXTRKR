"""Tests of the MCS / IDC identification (row tables, definition radar) and of the monthly maps with small synthetic data."""
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from pyflextrkr.ft_utilities import time_steps
from pyflextrkr.identifymcs_tb_rows import fold_tb_fragments, idc_candidates, tb_fragment_links
from pyflextrkr.mapfeature_func import map_feature
from pyflextrkr.monthly_stats_driver import (CCS_STATS, PF_STATS, accumulate_files, add_results, map_coordinates, monthly_stats_driver,
                                             read_track_statistics, stats_level, swath_maps)
from pyflextrkr.robustmcs_rows import define_robust_mcs_pf_rows, idc_periods, lifecycle_params, radar_lifecycle, radar_mcs_periods
from pyflextrkr.rowstats import TableBuilder, read_tables, write_rows
from synthetic_tbpf import random_pf_stats_file, tb_config

TYPES = {1: "mcs", 2: "idc"}


def test_idc_candidates():
    """A cloud of any size for one time step is a candidate; MCS, their fragments and tracks without a cloud are not."""
    ccs = np.array([10.0, 0, 0, 5, 5, np.nan, 100, 100])
    offsets = np.array([0, 2, 3, 5, 6, 8, 8])
    excluded = np.array([False, False, False, False, True, False])
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 0, 1, excluded), [True, False, True, False, False, False])
    # Larger than 6 km^2, and for two hours
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 6, 1, excluded), [True, False, False, False, False, False])
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 0, 2, excluded), [False, False, True, False, False, False])


def test_fragment_links():
    """Only short tracks that link to an MCS are fragments."""
    link, life = np.array([np.nan, 1, 1, 2, np.nan]), np.array([10.0, 3, 8, 2, 5])
    tracks, roots = tb_fragment_links(link, life, 6, np.array([True, False, False, False, False]))
    assert tracks.tolist() == [1] and roots.tolist() == [0]


def test_only_tracks_within_the_main_track_are_folded():
    """The rule of the radar MCS tracking: a partial overlap stays a track; a chain goes to its main track; IDC only with durations."""
    # Start hour, duration, merges into, splits from (track index, -1 none)
    tracks = [(0, 10, -1, -1),   # 0: an MCS
              (3, 4, 0, -1),     # 1: merges, within the MCS: folded
              (8, 4, -1, 0),     # 2: splits and outlives the MCS by 2 h: stays a track
              (4, 2, 1, -1),     # 3: merges into 1, which is folded: goes to the MCS
              (2, 7, 0, -1),     # 4: too long to be folded
              (20, 6, -1, -1),   # 5: an IDC that lives 6 h
              (22, 5, -1, 5),    # 6: splits from the IDC after 2 h and outlives it by 1 h: stays a track
              (21, 2, -1, 5),    # 7: splits, within the IDC: folded
              (25, 1, -1, 6)]    # 8: splits from 6, which stays a track: folded into 6
    start, hours, merge, split = (np.array(v) for v in zip(*tracks))
    offsets = np.concatenate([[0], np.cumsum(hours)])
    basetime = 3600.0 * np.concatenate([np.arange(a, a + n) + 100 for a, n in zip(start, hours)])
    link = lambda v: np.where(v >= 0, v + 1.0, np.nan)
    is_mcs = np.arange(9) == 0
    args = (link(merge), link(split), hours.astype(float), is_mcs, ~is_mcs, (6, 6))
    merging, splitting, n_released = fold_tb_fragments(*args, (6, 6), basetime, offsets)
    assert [v.tolist() for v in merging] == [[1, 3], [0, 0]] and [v.tolist() for v in splitting] == [[7, 8], [5, 6]] and n_released == 2
    # Without folding into IDC: the cloud that merges into track 1 is a track too, since 1 is not an MCS
    merging, splitting, n_released = fold_tb_fragments(*args, (0, 0), basetime, offsets)
    assert [v.tolist() for v in merging] == [[1], [0]] and splitting[0].size == 0 and n_released == 1


def test_radar_mcs_periods():
    """A period of at least 6 h, periods split at gaps of more than one time step."""
    params = dict(mcs_pf_majoraxis_thresh=100, mcs_pf_durationthresh=6, mcs_pf_gap=1)
    axis = np.array([50, 120, 120, 120, 120, 120, 120, 30], dtype=float)
    echo = np.ones(8)
    np.testing.assert_array_equal(radar_mcs_periods(axis, echo, 1.0, params), axis > 100)
    # Five hours are too short; without 45-dBZ echo there is no MCS
    assert not radar_mcs_periods(axis[:6], echo[:6], 1.0, params).any()
    assert not radar_mcs_periods(axis, echo * 0, 1.0, params).any()
    # Two periods of 3 h: long enough in total, but neither is one MCS period
    assert not radar_mcs_periods(np.array([120, 120, 120, 0, 0, 120, 120, 120.0]), echo, 1.0, params).any()
    # Six hours in total as 5 h + 1 h: not an MCS. With a gap of 2 time steps it is one period of 7 h
    split = np.array([0, 120, 120, 120, 120, 120, 0, 120.0])
    assert not radar_mcs_periods(split, echo, 1.0, params).any()
    np.testing.assert_array_equal(radar_mcs_periods(split, echo, 1.0, dict(params, mcs_pf_gap=2)), split > 100)
    # Six samples in a row with an hour without data after the fifth: also 5 h + 1 h
    six = np.full(6, 120.0)
    assert radar_mcs_periods(six, echo[:6], 1.0, params).all()
    assert not radar_mcs_periods(six, echo[:6], 1.0, params, np.array([0, 1, 2, 3, 4, 6])).any()


def test_time_steps():
    """Missing hours count, files a few minutes off do not, and a noleap year has no 29 February."""
    hour = 3600.0
    np.testing.assert_array_equal(time_steps(1e9 + hour * np.array([0, 1, 2, 5, 6]), 1.0), [0, 1, 2, 5, 6])
    # 5-minute data with irregular times: 4 to 6 minutes are one step, 10 minutes are two
    np.testing.assert_array_equal(time_steps(1e9 + 60.0 * np.array([0, 6, 12, 16, 26]), 5 / 60), [0, 1, 2, 3, 5])
    # 28 February 23:00 and 1 March 00:00 of a leap year
    leap = np.array([np.datetime64("2020-02-28T23:00"), np.datetime64("2020-03-01T00:00")]).astype("datetime64[s]").astype(float)
    np.testing.assert_array_equal(time_steps(leap, 1.0), [0, 25])
    np.testing.assert_array_equal(time_steps(leap, 1.0, "noleap"), [0, 1])
    # Times before 1970 are negative, and valid
    np.testing.assert_array_equal(time_steps(-6.3e8 + hour * np.array([0, 1, 4, 5]), 1.0), [0, 1, 4, 5])
    assert len(time_steps([], 1.0)) == 0


@pytest.mark.parametrize("times", [
    [np.nan, 1e9, 2e9], [1e9, 1e9 + 3600, 0.0],                             # not finite, 0
    [1e9, -9999.0, 1e9 + 3600], [-9999.0, 1e9, 1e9 + 3600],                 # the fill value inside and at the start
    [1e9, 1e9 + 7200, 1e9 + 3600]])                                        # out of order
def test_time_steps_without_all_the_times(times):
    """A track with an unknown time has the index as time step, and there is a warning."""
    with pytest.warns(RuntimeWarning, match="missing or out of order"):
        np.testing.assert_array_equal(time_steps(times, 1.0), [0, 1, 2])


def test_idc_periods():
    """A core and a PF must exist at the same time."""
    core, pf = np.array([16, np.nan, 16, 16.0]), np.array([np.nan, 32, 32, 32.0])
    params = dict(idc_core_area_thresh=0, idc_pf_area_thresh=0, idc_pf_durationthresh=1)
    status, is_idc = idc_periods(core, pf, np.array([0, 2, 4]), 1.0, params)
    assert is_idc.tolist() == [False, True] and status.tolist() == [False, False, True, True]


def test_mcs_number(tmp_path):
    """mcs_number counts the final MCS in the order of the tracks, also when some Tb MCS fail the radar test; 0 for IDC."""
    stats = str(tmp_path) + "/"
    config = tb_config(stats, feature_type="tb_pf_radar3d", robustmcs_definition="radar", track_idc=True, mcs_pf_majoraxis_thresh=30)
    _, folder = random_pf_stats_file(stats, 3, config)
    tables = read_tables(folder)
    # Add the radar variables of the largest PF (echo everywhere) and the type of the tracks from the Tb (every third is IDC)
    builder = TableBuilder.from_tables(tables)
    ntb, nentries = len(tables.duration), int(tables.offsets[-1])
    builder.add_track_var("track_type", np.where(np.arange(ntb) % 3 == 0, 2, 1).astype(np.int16), {"units": "unitless"})
    # Convective and stratiform areas of the PFs (lifecycle staging): 50 km^2 in the largest PF
    npf, pf_dim = tables.meta["vars_entry3d"]["pf_area"], tables.meta["dims_of"]["pf_area"][-1]
    for name in ("pf_ccarea", "pf_sfarea"):
        values = np.full((nentries, npf), np.nan, dtype=np.float32)
        values[:, 0] = 50.0
        builder.add_entry3d_var(name, values, pf_dim, {"units": "km^2"}, fill=np.nan)
    tables = builder.build()
    for name in ("pf_cc45area__0", "pf_corearea__0"):
        tables.entries[name] = np.full(nentries, 100.0, dtype=np.float32)
    # Inputs of the lifecycle staging: a convective line of 150 km at every time
    tables.entries["pf_coremajoraxis__0"] = np.full(nentries, 150.0, dtype=np.float32)
    with mock.patch("pyflextrkr.robustmcs_rows.read_tables", return_value=tables):
        out = read_tables(define_robust_mcs_pf_rows(config))
    number, kind, source = (np.asarray(out.tracks[k]) for k in ("mcs_number", "track_type", "idc_source"))
    # There are MCS, IDC from Tb and MCS from Tb that failed the radar test
    assert (kind == 1).sum() > 1 and set(source.tolist()) == {0, 1, 2}
    assert number.dtype == np.int32 and (number[kind != 1] == 0).all()
    np.testing.assert_array_equal(number[kind == 1], np.arange(1, (kind == 1).sum() + 1))
    # pf_lifetime: every hour with a PF for the IDC (idc_pf_majoraxis_for_lifetime: 0), PFs of at least 20 km for the MCS
    axis = np.stack([out.entries[f"pf_majoraxis__{j}"] for j in range(npf)], axis=1)
    largest = np.nanmax(np.where(np.isnan(axis), -1, axis), axis=1)
    hours = lambda smallest: np.add.reduceat(largest >= smallest, out.offsets[:-1], dtype=int)
    np.testing.assert_array_equal(out.tracks["pf_lifetime"], np.where(kind == 1, hours(20), hours(0)))
    assert (hours(0) > hours(20))[kind == 2].any()
    # Every MCS is staged, no IDC; the stages of an IDC are the fill value
    evaluated, stage = np.asarray(out.tracks["lifecycle_evaluated"]), np.asarray(out.entries["lifecycle_stage"])
    np.testing.assert_array_equal(evaluated, (kind == 1).astype(np.int16))
    idc_entries = np.repeat(kind != 1, out.duration)
    assert (stage[idc_entries] < 0).all() and np.isin(stage[~idc_entries], [3, 4, 5, 6]).all()


def test_radar_lifecycle_of_an_hourly_mcs():
    """A made-up hourly MCS: cloud, unorganized cores, a line, a stratiform region, decay; and a track that is not staged."""
    params = lifecycle_params({})
    # Track 1: 10 hours; track 2 (not an MCS): 3 hours
    conv = np.array([0, 20, 50, 80, 90, 90, 80, 40, 20, 10, 30, 30, 30], dtype=float)
    line = np.array([0, 30, 60, 120, 130, 140, 120, 60, 40, 20, 50, 50, 50], dtype=float)
    strat = np.array([0, 0, 50, 100, 400, 600, 500, 300, 100, 50, 0, 0, 0], dtype=float)
    offsets = np.array([0, 10, 13])
    basetime = 3600.0 * np.r_[np.arange(10), np.arange(3)]
    entry_vars, track_vars = radar_lifecycle(conv, line, strat, basetime, offsets, np.array([True, False]), 1.0, params, -9999)
    # Cloud only, unorganized, genesis while the stratiform area is below its median (300 km^2 of the positive values), mature, decay
    np.testing.assert_array_equal(entry_vars["lifecycle_stage"][:10], [1, 2, 2, 3, 4, 4, 4, 5, 5, 5])
    assert (entry_vars["lifecycle_stage"][10:] == -9999).all()
    np.testing.assert_array_equal(track_vars["lifecycle_evaluated"], [1, 0])
    assert track_vars["lifecycle_complete_flag"][0] == 1 and track_vars["lifecycle_nmature"][0] == 1
    # Starts unorganized, genesis, mature, mature 4 h after the start: all four requirements of the upscale flag
    assert track_vars["lifecycle_upscale_flag"][0] & 15 == 15
    assert track_vars["lifecycle_time_to_mature_hr"][0] == 4.0 and np.isnan(track_vars["lifecycle_time_to_mature_hr"][1])


@pytest.fixture
def pixel_files(tmp_path):
    """Three hours with random patches of 4 tracks (2 MCS, 2 IDC), and the statistics of the tracks at every hour."""
    rng = np.random.default_rng(0)
    files, stats, fields = [], [], []
    # Loop over the hours
    for i in range(3):
        cloud = rng.integers(0, 5, (6, 8)).astype(np.int32)
        pf = np.where(rng.random(cloud.shape) < 0.5, cloud, 0)
        rain = np.where(rng.random(cloud.shape) < 0.2, np.nan, rng.uniform(0, 5, cloud.shape)).astype(np.float32)
        tb = rng.uniform(200, 260, cloud.shape).astype(np.float32)
        sl3d = rng.integers(0, 6, cloud.shape).astype(np.int16)
        dims = ("time", "lat", "lon")
        f = str(tmp_path / f"p{i}.nc")
        xr.Dataset({k: (dims, v[None]) for k, v in dict(cloudtracknumber=cloud, pcptracknumber=pf, precipitation=rain, tb=tb, sl3d=sl3d).items()}
                   ).to_netcdf(f)
        # Track 3 (0-based) has no statistics in the second hour, and track 0 no speed in the first
        tracks = np.array([2, 0, 1] if i == 1 else [0, 1, 2, 3])
        speed = np.where((tracks == 0) & (i == 0), np.nan, tracks + 10.0 * i)
        stats.append(dict(track=tracks, ccs_area=tracks * 100.0 + i, total_volrain=tracks * 10.0 + i, pf_area=tracks * 5.0 + i, speed=speed, uspeed=speed, vspeed=-speed, mcsstage=tracks == 1,
                          started=np.where(i == 0, 1.0, np.nan) * np.ones(len(tracks)), genesis=np.where((tracks == 1) & (i == 1), 1.0, np.nan)))
        files.append(f)
        fields.append((cloud, pf, np.nan_to_num(rain), tb, sl3d))
    return files, stats, [np.stack(v) for v in zip(*fields)]


def test_monthly_accumulation(pixel_files):
    """The maps are those of a loop over tracks and hours, and do not depend on the division into tasks."""
    files, stats, (cloud, pf, rain, tb, sl3d) = pixel_files
    kind, life = np.array([1, 1, 2, 2]), np.array([8.0, 10.0, 1.0, 3.0])
    maps, swaths = accumulate_files(files, stats, kind, TYPES, 1.0)
    split, split_swaths = add_results(accumulate_files(files[:2], stats[:2], kind, TYPES, 1.0), accumulate_files(files[2:], stats[2:], kind, TYPES, 1.0))
    for k in maps:
        np.testing.assert_allclose(split[k], maps[k], rtol=1e-5)
    for k in swaths:
        np.testing.assert_array_equal(split_swaths[k], swaths[k])
    ccs = swath_maps(swaths["ccs"], (6, 8), kind, life, TYPES, (50, 90))
    # Loop over the types: brute force with the 3D fields
    for code, name in TYPES.items():
        members = np.flatnonzero(kind == code) + 1
        mine = np.isin(cloud, members)
        wet = mine & (rain > 1)
        np.testing.assert_array_equal(maps[f"{name}_cloud_count"], mine.sum(0))
        np.testing.assert_allclose(maps[f"{name}_precipitation"], np.where(wet, rain, 0).sum(0), rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_conv_precipitation"], np.where(wet & np.isin(sl3d, (1, 2)), rain, 0).sum(0), rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_tb_sum"], np.where(mine, tb, 0).sum(0), rtol=1e-5)
        speed_sum, speed_n, area, genesis, volume, pf_area = (np.zeros((6, 8)) for _ in range(6))
        for i, s in enumerate(stats):
            for j, t in enumerate(s["track"]):
                if t + 1 in members:
                    here = cloud[i] == t + 1
                    area += here * s["ccs_area"][j]
                    volume += here * s["total_volrain"][j]
                    pf_area += (pf[i] == t + 1) * s["pf_area"][j]
                    genesis += here * np.nan_to_num(s["genesis"][j])
                    if np.isfinite(s["speed"][j]):
                        speed_sum += (pf[i] == t + 1) * s["speed"][j]
                        speed_n += pf[i] == t + 1
        np.testing.assert_allclose(maps[f"{name}_ccs_area_sum"], area, rtol=1e-5)
        # Statistics of the whole cloud shield are on its pixels, those of the PF on the PF
        np.testing.assert_allclose(maps[f"{name}_total_volrain_sum"], volume, rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_pf_area_sum"], pf_area, rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_speed_sum"], speed_sum, rtol=1e-5)
        np.testing.assert_array_equal(maps[f"{name}_speed_count"], speed_n)
        if code == 1:
            np.testing.assert_array_equal(maps["mcs_genesis_ccs"], genesis)
        # Swaths: every track counts once at a pixel, with its lifetime
        passed = np.stack([(cloud == t).any(0) for t in members])
        np.testing.assert_array_equal(ccs[name]["number"], passed.sum(0))
        for y, x in np.ndindex(6, 8):
            lives = life[members - 1][passed[:, y, x]]
            if len(lives):
                assert ccs[name]["lifetime_mean"][y, x] == pytest.approx(lives.mean())
                np.testing.assert_allclose(ccs[name]["lifetime_pct"][:, y, x], np.percentile(lives, (50, 90)), rtol=1e-6)
            else:
                assert np.isnan(ccs[name]["lifetime_mean"][y, x])


def test_basic_level(pixel_files):
    """monthly_stats_level basic: the same values for its maps, and none of the others."""
    files, stats, _ = pixel_files
    kind, life = np.array([1, 1, 2, 2]), np.array([8.0, 10.0, 1.0, 3.0])
    maps, swaths = accumulate_files(files, stats, kind, TYPES, 1.0)
    basic, basic_swaths = accumulate_files(files, [{}] * len(files), kind, TYPES, 1.0, basic=True)
    assert set(basic) == {"precipitation", "precipitation_count"} | {f"{t}_{v}" for t in TYPES.values() for v in (
        "precipitation", "precipitation_count", "cloud_count", "pf_count")}
    for k in basic:
        np.testing.assert_array_equal(basic[k], maps[k])
    for k in swaths:
        np.testing.assert_array_equal(basic_swaths[k], swaths[k])
    # The number of tracks, without the percentiles of the lifetime
    full, short = (swath_maps(swaths["ccs"], (6, 8), kind, life, TYPES, p) for p in ((50, 90), None))
    for name in TYPES.values():
        np.testing.assert_array_equal(short[name]["number"], full[name]["number"])
    assert stats_level({"monthly_stats_level": "basic"}) and not stats_level({})
    with pytest.raises(ValueError):
        stats_level({"monthly_stats_level": "few"})


def test_map_coordinates_of_1d_and_2d_grids():
    """The maps of a 2D grid keep the 2D coordinates and get 1D ones for the dimensions."""
    lat, lon = np.linspace(30, 32, 6), np.linspace(-100, -97, 8)
    lon2d, lat2d = np.meshgrid(lon, lat)
    # (a dictionary of arrays stands for the pixel file)
    got = map_coordinates({"lat": xr.DataArray(lat), "lon": xr.DataArray(lon)})
    np.testing.assert_array_equal(got[0], lat)
    assert got[2] == {}
    got = map_coordinates({"lat": xr.DataArray(lat2d + 0.01 * lon2d), "lon": xr.DataArray(lon2d)})
    np.testing.assert_allclose(got[0], lat - 1.0)
    np.testing.assert_array_equal(got[1], lon)
    np.testing.assert_array_equal(got[2]["longitude"][1], lon2d)
    # The pixel files have 1D lat and lon next to the 2D latitude and longitude: a regular grid needs no 2D ones, a grid like that of WRF does
    dims = ("lat", "lon")
    regular = xr.Dataset({"latitude": (dims, lat2d), "longitude": (dims, lon2d)}, coords={"lat": lat, "lon": lon})
    assert map_coordinates(regular)[2] == {}
    curved = lat2d + 0.01 * lon2d
    got = map_coordinates(xr.Dataset({"latitude": (dims, curved), "longitude": (dims, lon2d)}, coords={"lat": curved[:, 0], "lon": lon}))
    np.testing.assert_array_equal(got[0], curved[:, 0])
    np.testing.assert_array_equal(got[2]["latitude"][1], curved)
    # Statistics of the cloud shield are not in the group of the PF
    assert {"total_volrain", "total_heavyvolrain", "rainrate_heavyrain"} <= set(CCS_STATS) and not set(CCS_STATS) & set(PF_STATS)


def test_monthly_step_from_the_tables_to_the_file(tmp_path):
    """monthly_stats_driver: the statistics are read from the row tables, and the map file of a grid like that of WRF is right."""
    ny, nx, hour = 6, 8, 3600.0
    start = float(np.datetime64("2020-07-01T00:00", "s").astype(int))
    config = {"stats_outpath": f"{tmp_path}/", "mcsfinal_filebase": "mcs_tracks_final_", "startdate": "20200701.0000", "enddate": "20200701.0200",
              "start_basetime": start, "end_basetime": start + 2 * hour, "pixeltracking_outpath": f"{tmp_path}/", "datatimeresolution": 1.0,
              "track_idc": True, "match_pixel_dt_thresh": 60.0, "run_parallel": 0}
    # Track 1: an MCS of 3 hours (MCS status from the second hour); track 2: an IDC of 2 hours that split from another track
    builder = TableBuilder(np.array([3, 2]), 3, global_attrs={"time_resolution_hour": 1.0})
    builder.add_track_var("track_duration", np.array([3, 2]))
    builder.add_track_var("track_type", np.array([1, 2], dtype=np.int16))
    builder.add_track_var("start_split_cloudnumber", np.array([np.nan, 5.0]))
    columns = {"base_time": start + hour * np.array([0, 1, 2, 1, 2]), "ccs_area": [100, 200, 300, 10, 20], "total_volrain": np.ones(5),
               "pf_mcsstatus": [0, 1, 1, 0, 0], "movement_speed": [np.nan, 10, 20, np.nan, 5],
               "movement_distance": [np.nan, 50, 50, np.nan, 10], "movement_distance_x": [np.nan, 30, -40, np.nan, 10],
               "movement_distance_y": [np.nan, 40, 30, np.nan, 0]}
    for name, values in columns.items():
        builder.add_entry_var(name, np.asarray(values, dtype=float), fill=np.nan)
    builder.add_entry3d_var("pf_area", np.stack([np.arange(5.0), np.zeros(5)], axis=1), "nmaxpf", fill=np.nan)
    write_rows(builder.build(), f"{tmp_path}/mcs_tracks_final_20200701.0000_20200701.0200.rows")
    tracks, entries = read_track_statistics(config)
    assert tracks["type"].tolist() == [1, 2] and tracks["lifetime"].tolist() == [3, 2] and tracks["from_split"].tolist() == [False, True]
    assert entries["track"].tolist() == [0, 0, 0, 1, 1]
    assert np.flatnonzero(entries["first"]).tolist() == [0, 3] and np.flatnonzero(entries["genesis"]).tolist() == [1]
    np.testing.assert_allclose(entries["uspeed"], [np.nan, 6, -16, np.nan, 5])
    np.testing.assert_allclose(entries["vspeed"], [np.nan, 8, 12, np.nan, 0])
    # The pixel files: the MCS in rows 0-1 and the IDC in row 4, the PF in columns 0-3, on a grid whose latitude changes along a row
    lon2d, lat2d = np.meshgrid(np.linspace(-100, -97, nx), np.linspace(30, 32, ny))
    lat2d = lat2d + 0.01 * lon2d
    dims = ("time", "lat", "lon")
    for i in range(3):
        cloud = np.zeros((1, ny, nx), dtype=np.int32)
        cloud[0, :2] = 1
        cloud[0, 4] = 2 if i > 0 else 0
        pf = np.where(np.arange(nx) < 4, cloud, 0)
        ds = xr.Dataset({"cloudtracknumber": (dims, cloud), "pcptracknumber": (dims, pf), "tb": (dims, np.full(cloud.shape, 220.0)),
                         "precipitation": (dims, np.where(pf > 0, 2.0, 0.0), {"units": "mm h-1"}),
                         "latitude": (("lat", "lon"), lat2d), "longitude": (("lat", "lon"), lon2d)}, coords={"lat": lat2d[:, 0], "lon": lon2d[0]})
        ds.to_netcdf(f"{tmp_path}/mcstrack_20200701_{i:02d}0000.nc")
    outfile, = monthly_stats_driver(config)
    with xr.open_dataset(outfile) as out:
        np.testing.assert_allclose(out["latitude"], lat2d)
        np.testing.assert_allclose(out["longitude"], lon2d)
        got = {name: np.squeeze(out[name].values) for name in out.data_vars}
    # The MCS has 3 hours of 2 mm/h, the IDC 2 hours; the areas are the means over the hours
    assert got["mcs_precipitation"][0, 0] == 6 and got["idc_precipitation"][4, 0] == 4 and got["mcs_precipitation"].sum() == 6 * 8
    assert got["mcs_ccs_area_mean"][1, 7] == 200 and got["idc_ccs_area_mean"][4, 7] == 15
    assert got["mcs_number_ccs"].sum() == 2 * nx and got["idc_number_pf"].sum() == 4
    assert got["mcs_lifetime_mean"][0, 0] == 3 and got["idc_lifetime_mean"][4, 0] == 2
    # A track that split from another one has no initiation; the speed is the mean over the hours that have one
    assert got["mcs_initiation_ccs"][0, 0] == 1 and got["idc_initiation_ccs"].sum() == 0 and got["mcs_genesis_ccs"][0, 0] == 1
    assert got["mcs_speed_mean"][0, 0] == 15


@pytest.mark.parametrize("with_type", [True, False])
def test_the_track_type_map_is_optional(tmp_path, with_type):
    """mapfeature_track_class_varname: null (no type for the map step) gives pixel files without track_type, not an error."""
    cloud = np.zeros((1, 6, 8), dtype=np.int32)
    cloud[0, 1:3, 1:4], cloud[0, 4:, 5:] = 1, 2
    fields = {"feature_number": cloud, "precipitation": np.full(cloud.shape, 3.0, np.float32), "reflectivity_comp": np.full(cloud.shape, 30.0, np.float32)}
    ds = xr.Dataset({k: (("time", "lat", "lon"), v) for k, v in fields.items()}, coords={"time": [1.6e9], "lat": np.arange(6.0), "lon": np.arange(8.0)})
    ds.to_netcdf(tmp_path / "cloudid_20200913_122640.nc")
    none, zero = np.zeros((2, 3), dtype=int), np.zeros(2, dtype=int)
    config = dict(feature_type="tb_pf_radar3d", track_idc=True, pcp_thresh=1.0, dbz_thresh=20.0)
    map_feature(str(tmp_path / "cloudid_20200913_122640.nc"), 1600000000, np.array([6, 9]), np.array([1, 2]), zero, zero, zero, none, none, "",
                config, f"{tmp_path}/", "mcstrack_", file_trackclass=np.array([1, 2]) if with_type else None)
    with xr.open_dataset(tmp_path / "mcstrack_20200913_122640.nc", mask_and_scale=False) as out:
        np.testing.assert_array_equal(out["cloudtracknumber"], np.select([cloud == 1, cloud == 2], [7, 10], 0))
        assert ("track_type" in out) == with_type
        if with_type:
            np.testing.assert_array_equal(out["track_type"], cloud)
