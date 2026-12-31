"""
Tests of the smooth trajectories (pyflextrkr/trajectory.py): the fit on tracks with a known path, and the step on synthetic pixel files in
both statistics formats.
"""
import importlib.util
import os
import shutil

import numpy as np
import pytest
from netCDF4 import Dataset

import pyflextrkr.motion_steps as motion_module
from pyflextrkr.motion_steps import add_variables, copy_variables, motion_steps, restore_interrupted, statistics_variables
from pyflextrkr.movement_speed import movement_speed
from pyflextrkr.rowstats import dense_to_rows, read_tables, write_rows
from pyflextrkr.step_outputs import check_step_outputs
from pyflextrkr.trajectory import fit_trajectory, mask_centers, output_names, track_trajectory, trajectory_driver
from test_movement_speed import make_config, pixel_dir  # noqa: F401  (pixel_dir is a fixture)


def merger_case(n=24, jump=120.0, noise=10.0, seed=0):
    """
    A system that moves 50 km/h eastward; its mask center jumps north by `jump` km between 1/3 and 2/3 of its life (merger and split).

    Returns:
        path, center, move, radius: np.array
            True path [n, 2], mask center [n, 2], movement [n, 2] with noise [km], radius [n] (all in km).
    """
    rng = np.random.default_rng(seed)
    path = np.column_stack([50.0 * np.arange(n), np.zeros(n)])
    center = path + rng.normal(0, noise, (n, 2))
    center[n // 3:2 * n // 3, 1] += jump
    return path, center, np.diff(path, axis=0, append=np.nan) + rng.normal(0, 5, (n, 2)), np.full(n, 150.0)


def roughness(p):
    """
    Mean size of the change of the step [km].
    """
    return np.hypot(*np.diff(p, 2, axis=0).T).mean()


def test_exact_track_is_unchanged():
    path = np.column_stack([40.0 * np.arange(10), 10.0 * np.arange(10)])
    move = np.diff(path, axis=0, append=np.nan)
    np.testing.assert_allclose(fit_trajectory(path, move, np.full(10, 100.0), 1.0), path, atol=1e-6)


def test_jump_of_a_merger_is_smoothed_and_the_movement_helps():
    path, center, move, radius = merger_case()
    fused, smooth = fit_trajectory(center, move, radius, 1.0), fit_trajectory(center, None, radius, 1.0)
    error = lambda p: np.sqrt((np.diff(p - path, axis=0) ** 2).sum(axis=1).mean())
    assert roughness(fused) < 0.2 * roughness(center)
    assert error(fused) < error(smooth) < error(center)


def test_the_distance_to_the_mask_is_limited_although_the_movement_is_wrong():
    # The movement is 40 km/h too fast at all times: the sum would be 900 km away after 24 h
    path, center, move, radius = merger_case()
    p = fit_trajectory(center, move + [40.0, 0.0], radius, 1.0, max_offset=0.5)
    assert np.hypot(*(p - center).T).max() <= 0.5 * 150.0 * 1.03


def test_missing_masks_are_bridged_and_the_ends_are_not_extrapolated():
    path, center, move, radius = merger_case(jump=0.0)
    center[[0, 1, 10, 11, 12, 23]] = np.nan
    move[11] = np.nan
    p = fit_trajectory(center, move, radius, 1.0)
    assert np.array_equal(np.isfinite(p[:, 0]), np.r_[False, False, np.ones(21, bool), False])
    assert np.hypot(*(p - path)[10:13].T).max() < 20


@pytest.mark.parametrize("n", [1, 2, 3])
def test_short_tracks(n):
    x = np.column_stack([30.0 * np.arange(n), np.zeros(n)])
    for move in (None, np.full((n, 2), np.nan)):
        np.testing.assert_allclose(fit_trajectory(x, move, np.full(n, 50.0), 1.0), x, atol=1e-6)
    assert np.isnan(fit_trajectory(np.full((n, 2), np.nan), None, np.full(n, np.nan), 1.0)).all()


def test_the_result_does_not_depend_on_the_time_step():
    t = np.arange(0, 24.01, 0.25)
    center = np.column_stack([50 * t + 30 * np.sin(t), 40 * np.cos(0.7 * t)])
    results = []
    for step in (1, 4):
        c = center[::step]
        results.append(fit_trajectory(c, np.diff(c, axis=0, append=np.nan) * 0.9, np.full(len(c), 200.0), 0.25 * step))
    difference = np.hypot(*(results[0][::4] - results[1])[2:-2].T)
    assert difference.max() < 6 and roughness(results[1]) < 0.6 * roughness(center[::4])


@pytest.mark.parametrize("length, time", [(0.02, 1 / 12), (0.02, 1.0), (10.0, 6.0)])
@pytest.mark.parametrize("with_movement", [True, False])
def test_the_result_does_not_depend_on_the_scale_of_the_feature(length, time, with_movement):
    # A cell of 3 km with 5-minute data and a wave of 1500 km with 6-hourly data have the trajectory of the MCS, scaled
    _, center, move, radius = merger_case()
    move = move if with_movement else None
    p = fit_trajectory(center, move, radius, 1.0, pixel_length=4.0)
    q = fit_trajectory(center * length, None if move is None else move * length, radius * length, time, pixel_length=4.0 * length)
    np.testing.assert_allclose(q / length, p, atol=0.5)


def test_a_track_across_the_date_line():
    lon = np.array([178.5, 179.0, 179.5, -180.0, -179.5, -179.0])
    lat_t, lon_t, offset = track_trajectory(np.full(6, 60.0), lon, np.full(6, 100.0), np.full(6, 0.5 * 111.195 * 0.5), np.zeros(6), 1.0)
    np.testing.assert_allclose(np.exp(1j * np.radians(lon_t)), np.exp(1j * np.radians(lon)), atol=1e-4)
    assert offset.max() < 0.5 and np.abs(lon_t).max() <= 180


def test_mask_center_across_the_date_line(tmp_path):
    with Dataset(tmp_path / "a.nc", "w") as ds:
        ds.createDimension("time", 1), ds.createDimension("lat", 4), ds.createDimension("lon", 36)
        ds.createVariable("base_time", "f8", ("time",))[:] = 100.0
        lon, lat = np.meshgrid(np.arange(-180, 180, 10.0), np.arange(4.0))
        ds.createVariable("latitude", "f8", ("lat", "lon"))[:] = lat
        ds.createVariable("longitude", "f8", ("lat", "lon"))[:] = lon
        mask = np.zeros((1, 4, 36))
        mask[0, 1:3, [35, 0, 1]] = 7           # 170, -180, -170
        ds.createVariable("m", "i4", ("time", "lat", "lon"))[:] = mask
    (seconds, out), = mask_centers([tmp_path / "a.nc"], ["m"], {"pixel_radius": 10.0})
    tracks, lat, lon, area = out["m"]
    assert seconds == 100 and tracks.tolist() == [7] and lat[0] == 1.5 and lon[0] == -180 and area[0] == 600


def step_config(pixel_dir, name, **overrides):
    """
    Config of the synthetic run of test_movement_speed after its speed step, with a trajectory of the mask that the speed uses.
    """
    config = dict(make_config(pixel_dir, name), run_parallel=0, datatimeresolution=1 / 6, **overrides)
    # The synthetic pixel files have no coordinates: copies with a latitude and longitude (0.03 degrees per pixel)
    folder = os.path.join(pixel_dir, name, "pixel") + "/"
    shutil.copytree(config["pixeltracking_outpath"], folder, dirs_exist_ok=True)
    for file in os.listdir(folder):
        with Dataset(folder + file, "a") as ds:
            dims = ds[config["track_number_for_speed"]].dimensions[-2:]
            lat, lon = np.indices([ds.dimensions[d].size for d in dims]) * 0.03
            ds.createVariable("latitude", "f4", dims)[:] = lat
            ds.createVariable("longitude", "f4", dims)[:] = lon - 100
    config["pixeltracking_outpath"] = folder
    config["trajectory_masks"] = {"pf": config["track_number_for_speed"]}
    return config


def test_the_step_stops_if_no_track_is_found(pixel_dir):
    config = step_config(pixel_dir, "trajectory_time")
    path = movement_speed(config)
    with Dataset(path, "a") as ds:
        ds["base_time"][:] = ds["base_time"][:] + 1e6
    with pytest.raises(SystemExit):
        trajectory_driver(config)


def test_the_step_in_both_formats(pixel_dir):
    config = step_config(pixel_dir, "trajectory")
    dense = movement_speed(config)
    assert not check_step_outputs("trajectory", config)[0]
    rows = dense[:-3] + ".rows"
    write_rows(dense_to_rows(dense), rows)
    before = read_tables(rows)
    # Rows, then dense; the second run on the dense file overwrites the variables of the first
    assert trajectory_driver(dict(config, stats_format="rows")) == rows
    for _ in range(2):
        assert trajectory_driver(config) == dense
    assert check_step_outputs("trajectory", config)[0] and check_step_outputs("trajectory", dict(config, stats_format="rows"))[0]
    a, b = read_tables(rows), dense_to_rows(dense)
    assert np.isfinite(a.entries["pf_lat_track"]).any()
    for name in output_names("pf"):
        np.testing.assert_array_equal(a.entries[name], b.entries[name])
    # The other variables are as they were
    for name, values in before.entries.items():
        np.testing.assert_array_equal(values, a.entries[name])


def test_the_ends_of_a_track_are_pulled_to_the_mask():
    # The first and last masks are 80 km beside the straight path of the others
    path, center, _, radius = merger_case(jump=0.0, noise=0.0)
    center[[0, 1, -2, -1], 1] += 80.0
    distance = lambda **k: np.hypot(*(fit_trajectory(center, None, radius, 1.0, **k) - center)[[0, -1]].T).mean()
    assert distance() < 0.6 * distance(end_sigma=1.0)


def add_cloud(config, shift=2):
    """
    A cloud shield around every PF of the synthetic files: Tb coldest at its center, which moves `shift` pixels per file to the west, unlike the PF.
    """
    for i, file in enumerate(sorted(os.listdir(config["pixeltracking_outpath"]))):
        with Dataset(config["pixeltracking_outpath"] + file, "a") as ds:
            mask = ds[config["track_number_for_speed"]]
            shape = mask.shape[-2:]
            y, x = np.indices(shape)
            distance = np.hypot(y - shape[0] / 2, x - (shape[1] * 0.75 - shift * i))
            # Track 1 has the only cloud, at the times of its PF
            ds.createVariable("cloudtracknumber", "i4", mask.dimensions)[:] = np.broadcast_to((distance < 8) & (mask[:] == 1).any(), mask.shape).astype(int)
            ds.createVariable("tb", "f4", mask.dimensions)[:] = np.broadcast_to(np.minimum(200 + 5 * distance, 290), mask.shape)


@pytest.mark.parametrize("stats_format", ["dense", "rows"])
def test_the_cloud_shield_has_its_own_movement(pixel_dir, stats_format):
    config = step_config(pixel_dir, f"trajectory_ccs_{stats_format}", speed_ccs=True, stats_format=stats_format, run_speed=True, run_trajectory=True)
    add_cloud(config)
    config["trajectory_masks"]["ccs"] = "cloudtracknumber"
    robust = f"{config['stats_outpath']}{config['mcsrobust_filebase']}{config['startdate']}_{config['enddate']}"
    write_rows(dense_to_rows(robust + ".nc"), robust + ".rows")
    default = movement_speed(dict(config, speed_ccs=False, mcsfinal_filebase="default_"))
    # Without the cloud movement the step counts as complete only if it is not asked for
    first = dict(config, speed_ccs=False, run_trajectory=False)
    motion_steps(first, speed_input=config["mcsrobust_filebase"], statistics=config["mcsfinal_filebase"])
    assert check_step_outputs("speed", first)[0] and not check_step_outputs("speed", config)[0]
    motion_steps(config, speed_input=config["mcsrobust_filebase"], statistics=config["mcsfinal_filebase"])
    assert check_step_outputs("speed", config)[0]
    path = f"{config['stats_outpath']}{config['mcsfinal_filebase']}{config['startdate']}_{config['enddate']}"
    t = read_tables(path + ".rows") if stats_format == "rows" else dense_to_rows(path + ".nc")
    # The movement of the default field is not changed by the second one
    reference = dense_to_rows(default)
    for name in ("movement_speed", "movement_theta", "movement_distance_x", "movement_distance_y", "movement_u", "movement_v"):
        np.testing.assert_array_equal(t.entries[name], reference.entries[name])
    first = slice(t.offsets[0], t.offsets[1])
    x = t.entries["ccs_movement_distance_x"][first]
    np.testing.assert_allclose(x[np.isfinite(x)], -2 * config["pixel_radius"], atol=0.01)
    assert np.isfinite(x).any() and (t.entries["ccs_movement_u"][first][np.isfinite(x)] < 0).all()
    assert "ccs_movement_distance_x" in t.meta["attrs"]["ccs_lat_track"]["comments"]
    speed = np.hypot(t.entries["movement_u"], t.entries["movement_v"])
    np.testing.assert_allclose(speed, t.entries["movement_speed"], rtol=1e-5)


@pytest.mark.parametrize("stats_format", ["dense", "rows"])
def test_cells_get_speed_and_trajectory_in_their_statistics(pixel_dir, stats_format):
    # The statistics of a cell run have no movement; the file is changed in place, a second run gives the same
    config = step_config(pixel_dir, f"cells_{stats_format}", stats_format=stats_format, run_speed=True, run_trajectory=True, feature_type="radar_cells")
    final = movement_speed(dict(config, stats_format="dense"))
    config["trajectory_masks"] = {"feature": config["track_number_for_speed"]}
    base = config["mcsrobust_filebase"]
    path = f"{config['stats_outpath']}{base}{config['startdate']}_{config['enddate']}" + (".rows" if stats_format == "rows" else ".nc")
    if stats_format == "rows":
        write_rows(dense_to_rows(path[:-5] + ".nc"), path)
    before = statistics_variables(path)
    assert "movement_speed" not in before
    for _ in range(2):
        motion_steps(config, statistics=base)
    t = read_tables(path) if stats_format == "rows" else dense_to_rows(path)
    np.testing.assert_array_equal(t.entries["movement_speed"], dense_to_rows(final).entries["movement_speed"])
    assert before <= set(statistics_variables(path)) and np.isfinite(t.entries["feature_lat_track"]).any()


def test_the_command_for_a_finished_run(pixel_dir, monkeypatch):
    # Rows and dense get the same new variables; a dense file of other tracks is refused
    spec = importlib.util.spec_from_file_location("run_trajectory", os.path.join(os.path.dirname(__file__), "..", "runscripts", "run_trajectory.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = step_config(pixel_dir, "command", stats_format="rows", motion_stats_filebase="robust_")
    monkeypatch.setattr(script, "load_config", lambda *a, **k: dict(config))
    stem = f"{config['stats_outpath']}robust_{config['startdate']}_{config['enddate']}"
    write_rows(dense_to_rows(stem + ".nc"), stem + ".rows")
    script.main(["config.yml", "--output", "both"])
    a, b = read_tables(stem + ".rows"), dense_to_rows(stem + ".nc")
    for name in output_names("pf") + ["movement_speed", "movement_u"]:
        assert np.isfinite(a.entries[name]).any()
        np.testing.assert_array_equal(a.entries[name], b.entries[name])
    # Statistics of an older version have no components: they are calculated from the speed and the direction
    u = b.entries["movement_u"]
    with Dataset(stem + ".nc", "a") as ds:
        ds.renameVariable("movement_u", "old_u"), ds.renameVariable("movement_v", "old_v")
    script.main(["config.yml", "--output", "dense"])
    np.testing.assert_allclose(dense_to_rows(stem + ".nc").entries["movement_u"], u, atol=1e-5)
    with Dataset(stem + ".nc", "a") as ds:
        ds["base_time"][:] = ds["base_time"][:] + 1000
    with pytest.raises(ValueError):
        copy_variables(stem + ".rows", stem + ".nc", output_names("pf"))


@pytest.mark.parametrize("stats_format", ["dense", "rows"])
def test_an_interrupted_write_leaves_the_statistics_as_they_were(pixel_dir, monkeypatch, stats_format):
    config = step_config(pixel_dir, f"interrupted_{stats_format}")
    path = movement_speed(config)
    if stats_format == "rows":
        write_rows(dense_to_rows(path), path[:-3] + ".rows")
        path = path[:-3] + ".rows"
    read = lambda: (read_tables(path) if stats_format == "rows" else dense_to_rows(path)).entries
    before, n = read(), len(read()["base_time"])
    same = lambda now: set(now) == set(before) and all(np.array_equal(now[k], before[k], equal_nan=now[k].dtype.kind == "f") for k in before)
    # The writing stops: the second variable has the wrong length; then the changed copy is not complete
    with pytest.raises(Exception):
        add_variables(path, {"new_a": (np.zeros(n), {}), "new_b": (np.zeros(n + 1), {})})
    assert same(read())
    with monkeypatch.context() as m:
        real = motion_module.statistics_variables
        m.setattr(motion_module, "statistics_variables", lambda p: real(p) - ({"new_a"} if p.endswith("_tmp") else set()))
        with pytest.raises(OSError):
            add_variables(path, {"new_a": (np.zeros(n), {})})
    assert same(read())
    # An interruption between the two renames of the folder: the next step puts the tables back
    if stats_format == "rows":
        os.rename(path, path + ".adding_old")
        restore_interrupted(path)
        assert same(read())
    # The next run works, and leaves no temporary files; the other variables are the same
    add_variables(path, {"new_a": (np.ones(n), {"units": "1"})})
    after = read()
    assert (after.pop("new_a") == 1).all() and same(after)
    assert not [f for f in os.listdir(config["stats_outpath"]) if "adding" in f]
