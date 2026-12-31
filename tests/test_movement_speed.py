"""
Tests of the memory-lean movement_speed.py against the dense implementation it replaced (tests/movement_speed_reference.py,
a frozen copy of the version of commit b06ae17).

The old version returned arrays over all tracks for every file pair and stacked them into [file pairs x tracks] arrays
(17 GB each for a month of 240,000 tracks and 8,900 pairs); the new one keeps only the measured tracks of each pair and
writes them straight into [tracks x times] arrays. The results must be identical:
  - offset_to_speed, the start-pair rule and the alignment to the track times on random data,
  - the worker on synthetic pixel files, dense and sparse return,
  - movement_speed(config) end to end on synthetic pixel files and statistics (to rounding: the filter of high speeds is another one
    since 2026-12, linear instead of a quadratic spline, and has tests of its own).
"""
import os
import sys
import copy
import tracemalloc
import warnings
import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, os.path.dirname(__file__))
import movement_speed_reference as ref
from pyflextrkr import movement_speed as new

BASETIME0 = 1746212400.0
DT = 300.0


def assert_same(a, b, err_msg=""):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=err_msg)      # NaN == NaN


# ---------------------------------------------------------------------------
# offset_to_speed
# ---------------------------------------------------------------------------

class TestOffsetToSpeed:

    def test_2d_equals_the_old_function(self):
        rng = np.random.default_rng(1)
        x = rng.integers(-6, 7, (40, 25)).astype(float)
        y = rng.integers(-6, 7, (40, 25)).astype(float)
        x[rng.random(x.shape) < 0.3] = np.nan
        y[np.isnan(x)] = np.nan
        time_lag = rng.choice([290.0, 300.0, 310.0], 40)
        for a, b in zip(new.offset_to_speed(x, y, time_lag), ref.offset_to_speed(x, y, time_lag)):
            assert_same(a, b)

    def test_1d_entries_equal_the_2d_result(self):
        rng = np.random.default_rng(2)
        x = rng.integers(-6, 7, (30, 12)).astype(float)
        y = rng.integers(-6, 7, (30, 12)).astype(float)
        time_lag = rng.choice([290.0, 300.0, 310.0], 30)
        two = new.offset_to_speed(x, y, time_lag)
        one = new.offset_to_speed(x.ravel(), y.ravel(), np.repeat(time_lag, 12))
        for a, b in zip(one, two):
            assert_same(a, b.ravel())

    def test_no_movement_has_no_direction(self):
        _, r_dir, r_speed = new.offset_to_speed(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([300.0, 300.0]))
        assert np.isnan(r_dir[0])                                    # no movement: no direction
        assert r_dir[1] == pytest.approx(90.0)                       # 1 pixel to the east
        assert r_speed[0] == 0.0 and r_speed[1] == pytest.approx(1.0 / 300.0)


# ---------------------------------------------------------------------------
# the start pair of a track
# ---------------------------------------------------------------------------

class TestNearestPairIndex:

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_equals_nanargmin(self, seed):
        rng = np.random.default_rng(seed)
        pairs = BASETIME0 + np.arange(200) * DT + rng.integers(-20, 20, 200)
        # starts: on the grid, between two pairs (exactly halfway included), before and after the first and last pair
        starts = np.concatenate([pairs[rng.integers(0, 200, 300)] + rng.integers(-300, 300, 300),
                                 (pairs[:-1] + pairs[1:])[:20] / 2.0, [pairs[0] - 1e4, pairs[-1] + 1e4]])
        expected = np.array([np.nanargmin(np.abs(pairs - s)) for s in starts])
        assert_same(new.nearest_pair_index(pairs, starts), expected)

    def test_nan_start_and_no_pairs(self):
        assert_same(new.nearest_pair_index(np.array([1.0, 2.0]), np.array([np.nan, 1.1])), [-1, 0])
        assert_same(new.nearest_pair_index(np.array([]), np.array([1.0])), [-1])


# ---------------------------------------------------------------------------
# alignment of the movement of the file pairs to the track times
# ---------------------------------------------------------------------------

def random_results(rng, ntracks, ntimes, npairs, lag=1, extra=True):
    """Sparse per-pair results of tracks that start at random pairs, last a random time, with some pairs missing and a few
    entries before the start, beyond ntimes, and with huge values; plus the dense arrays the old code stacked."""
    pair_base = BASETIME0 + np.arange(npairs) * DT + rng.integers(-10, 10, npairs)
    start_pair = rng.integers(0, npairs, ntracks)
    start_time = pair_base[start_pair] + rng.integers(-30, 30, ntracks)       # nearest pair is start_pair
    start_time[rng.random(ntracks) < 0.2] += DT / 2.0                          # some halfway between two pairs
    dur = rng.integers(1, ntimes + 8, ntracks)                                 # some longer than ntimes
    time_lag = rng.choice([290.0, 300.0, 310.0], npairs)
    pixel_length = np.full(ntracks, 3.0)
    dense = {k: np.full((npairs, ntracks), np.nan) for k in ("y", "x")}
    real = [[t for t in range(ntracks) if start_pair[t] <= p < start_pair[t] + dur[t] and rng.random() < 0.7]
            for p in range(npairs)]
    has_real = np.array(sorted({t for tr in real for t in tr}), dtype=np.int64)
    results = []
    for p in range(npairs):
        tr = list(real[p])
        if extra and len(has_real):                                            # a few before the start (dropped); the old
            # code fails for a track that only has values before its start pair, so only tracks that also have real ones
            tr += [t for t in rng.choice(has_real, 2) if p < start_pair[t] and t not in tr]
        tr = np.array(sorted(set(tr)), dtype=np.int64)
        y = rng.integers(-5, 6, len(tr)).astype(float)
        x = rng.integers(-5, 6, len(tr)).astype(float)
        if extra and len(tr) and rng.random() < 0.1:
            y[0] = 1e9                                                         # huge value, filtered later
        dense["y"][p, tr] = y
        dense["x"][p, tr] = x
        results.append((tr, y, x, time_lag[p], pair_base[p], pixel_length[tr]))
    return results, dense, pair_base, start_time, time_lag, pixel_length


def old_dense_dataset(dense, pair_base, start_time, time_lag, pixel_length, ntimes, lag):
    """The old pipeline on the dense arrays: offset_to_speed, conversion, define_movement_dataset (the alignment)."""
    npairs, ntracks = dense["y"].shape
    r_mag, r_dir, r_speed = ref.offset_to_speed(dense["x"], dense["y"], time_lag)
    pl = np.tile(pixel_length, (npairs, 1))
    mag = r_mag * pl / lag
    mx = dense["x"] * pl / lag
    my = dense["y"] * pl / lag
    spd = r_speed * pl * 1000.
    stats_basetime = np.full((ntracks, ntimes), np.nan)
    stats_basetime[:, 0] = start_time
    return ref.define_movement_dataset(pair_base, lag, r_dir, mag, spd, mx, my, ntimes, ntracks, stats_basetime,
                                       np.arange(ntimes), "times", np.arange(ntracks), "tracks")


class TestAlignMovementToTracks:

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_equals_the_dense_alignment(self, seed):
        rng = np.random.default_rng(seed)
        ntracks, ntimes, npairs = 60, 14, 40
        results, dense, pair_base, start_time, time_lag, pixel_length = random_results(rng, ntracks, ntimes, npairs)
        expected = old_dense_dataset(dense, pair_base, start_time, time_lag, pixel_length, ntimes, 1)
        got = new.align_movement_to_tracks(results, start_time, ntimes, 1)
        for name in got:
            assert got[name].dtype == np.float32 and got[name].shape == (ntracks, ntimes)
            assert_same(got[name], expected[name].values, err_msg=name)
        assert np.isfinite(got["movement_speed"]).sum() > 100                  # not a test of NaN == NaN

    def test_lag_scales_the_distance_not_the_speed(self):
        rng = np.random.default_rng(5)
        results, dense, pair_base, start_time, time_lag, pixel_length = random_results(rng, 20, 10, 30, extra=False)
        expected = old_dense_dataset(dense, pair_base, start_time, time_lag, pixel_length, 10, 2)
        got = new.align_movement_to_tracks(results, start_time, 10, 2)
        for name in got:
            assert_same(got[name], expected[name].values, err_msg=name)

    def test_no_measurements(self):
        out = new.align_movement_to_tracks([(np.array([], dtype=np.int64), np.array([]), np.array([]), 300.0, BASETIME0, np.array([]))],
                                           np.array([BASETIME0, np.nan]), 5, 1)
        assert all(a.shape == (2, 5) and np.all(np.isnan(a)) for a in out.values())
        assert all(np.all(np.isnan(a)) for a in new.align_movement_to_tracks([], np.array([BASETIME0]), 5, 1).values())

    def test_memory_is_the_size_of_the_output(self):
        """A month would need [pairs x tracks] float64 arrays of 17 GB each; here 2,000 pairs x 100,000 tracks would be
        1.6 GB per array in the old code, the new one must stay near the 5 output arrays (80 MB) plus the entries."""
        rng = np.random.default_rng(6)
        npairs, ntracks, ntimes, per_pair = 2000, 100_000, 40, 150
        pair_base = BASETIME0 + np.arange(npairs) * DT
        start_time = pair_base[rng.integers(0, npairs - ntimes, ntracks)]
        results = []
        for p in range(npairs):
            tr = np.sort(rng.choice(ntracks, per_pair, replace=False))
            results.append((tr, rng.integers(-4, 5, per_pair).astype(float), rng.integers(-4, 5, per_pair).astype(float),
                            DT, pair_base[p], np.full(per_pair, 3.0)))
        tracemalloc.start()
        out = new.align_movement_to_tracks(results, start_time, ntimes, 1)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 400e6, f"peak {peak / 1e6:.0f} MB"
        assert np.isfinite(out["movement_speed"]).sum() > 0


# ---------------------------------------------------------------------------
# filter_interp_speed
# ---------------------------------------------------------------------------

def random_movement_dataset(rng, ntracks=200, ntimes=30):
    arrays = {}
    speed = rng.uniform(0, 80, (ntracks, ntimes)).astype(np.float32)             # above and below the 50 m/s threshold
    speed[rng.random(speed.shape) < 0.5] = np.nan
    speed[rng.random(ntracks) < 0.3] = np.nan                                     # tracks without any value
    few = rng.random(ntracks) < 0.15                                              # tracks with only 1-2 values
    for t in np.where(few)[0]:
        keep = rng.choice(ntimes, 2, replace=False)
        row = np.full(ntimes, np.nan, dtype=np.float32); row[keep] = speed[t, keep] if np.isfinite(speed[t, keep]).all() else 10.0
        speed[t] = row
    nan = np.isnan(speed)
    arrays["movement_speed"] = speed
    arrays["movement_distance"] = np.where(nan, np.nan, rng.uniform(0, 30, speed.shape)).astype(np.float32)
    arrays["movement_theta"] = np.where(nan, np.nan, rng.uniform(0, 360, speed.shape)).astype(np.float32)
    arrays["movement_distance_x"] = np.where(nan, np.nan, rng.normal(0, 5, speed.shape)).astype(np.float32)
    arrays["movement_distance_y"] = np.where(nan, np.nan, rng.normal(0, 5, speed.shape)).astype(np.float32)
    return xr.Dataset({k: (["tracks", "times"], v, {"units": "u"}) for k, v in arrays.items()},
                      coords={"tracks": np.arange(ntracks), "times": np.arange(ntimes)})


class TestFilterInterpSpeed:
    CONFIG = {"tracks_dimname": "tracks", "times_dimname": "times", "max_speed_thresh": 50}

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_measured_values_are_kept_and_replaced_values_are_bounded(self, seed):
        ds = random_movement_dataset(np.random.default_rng(seed))
        got = new.filter_interp_speed(copy.deepcopy(ds), self.CONFIG)
        before = {n: ds[n].values for n in ds.data_vars}
        after = {n: got[n].values for n in ds.data_vars}
        speed, out = before["movement_speed"], after["movement_speed"]
        enough = (speed < 50).sum(axis=1) >= 3
        keep = (speed < 50) & enough[:, None]
        replaced = (speed >= 50) & enough[:, None]
        assert replaced.any()
        for name in ds.data_vars:
            # Bit for bit what was measured; nothing where nothing was measured or the track has too few values
            assert_same(after[name][keep], before[name][keep], err_msg=name)
            assert np.all(np.isnan(after[name][~keep & ~replaced])), name
            assert got[name].attrs == ds[name].attrs
        # Never negative, never above the threshold (the old spline does both on the same data)
        assert np.nanmin(out) >= 0 and np.nanmax(out) < 50
        old = ref.filter_interp_speed(copy.deepcopy(ds), self.CONFIG)["movement_speed"].values
        assert np.nanmin(old) < -1 and np.nanmax(old) > 50
        # All five variables have a replaced value or none of them; the components are the distance along the direction
        for name in ds.data_vars:
            assert_same(np.isnan(after[name][replaced]), np.isnan(out[replaced]), err_msg=name)
        dist, theta = after["movement_distance"][replaced], np.radians(after["movement_theta"][replaced])
        np.testing.assert_allclose(after["movement_distance_x"][replaced], dist * np.sin(theta), atol=1e-4)
        np.testing.assert_allclose(after["movement_distance_y"][replaced], dist * np.cos(theta), atol=1e-4)

    def test_the_replaced_value_is_halfway_between_its_neighbours(self):
        # 10 m/s east, a rejected 80 m/s west, 20 m/s north, 20 m/s north, a rejected value at the end
        speed = np.array([10.0, 80.0, 20.0, 20.0, 60.0], dtype=np.float32)
        x, y = np.array([36.0, -288.0, 0.0, 0.0, 216.0], dtype=np.float32), np.array([0.0, 0.0, 72.0, 72.0, 0.0], dtype=np.float32)
        mag, theta = np.hypot(x, y), np.array([90.0, 270.0, 0.0, 0.0, 90.0], dtype=np.float32)
        assert new.filter_track_movement(mag, speed, theta, x, y, np.arange(5), 50)
        assert speed[1] == 15.0 and mag[1] == 54.0
        assert theta[1] == pytest.approx(np.degrees(np.arctan2(18.0, 36.0)))
        assert np.hypot(x[1], y[1]) == pytest.approx(54.0) and x[1] > 0 and y[1] > 0
        assert all(np.isnan(v[4]) for v in (speed, mag, theta, x, y))
        assert_same(speed[[0, 2, 3]], [10.0, 20.0, 20.0])

    def test_no_movement_around_a_rejected_value(self):
        speed, theta = np.array([0.0, 70.0, 0.0, 0.0]), np.array([np.nan, 45.0, np.nan, np.nan])
        mag, x, y = speed * 3.6, np.array([0.0, 178.0, 0.0, 0.0]), np.array([0.0, 178.0, 0.0, 0.0])
        new.filter_track_movement(mag, speed, theta, x, y, np.arange(4), 50)
        assert_same([speed, mag, x, y], np.zeros((4, 4)))
        assert np.all(np.isnan(theta))

    def test_too_few_values_become_nan(self):
        ds = random_movement_dataset(np.random.default_rng(3), ntracks=6, ntimes=8)
        ds["movement_speed"].values[:] = np.nan
        ds["movement_speed"].values[0, [1, 2]] = 10.0
        ds["movement_speed"].values[1, [1, 2, 4]] = 10.0
        out = new.filter_interp_speed(ds, self.CONFIG)
        assert np.all(np.isnan(out["movement_speed"].values[0]))


# ---------------------------------------------------------------------------
# the worker, and movement_speed(config), on synthetic pixel files
# ---------------------------------------------------------------------------

NY = NX = 80
NFILES = 12


def texture(rng, n):
    return rng.uniform(5, 60, (n, n))


def write_pixel_files(path, with_row_track=False, with_tied_track=False):
    """12 files with three tracks: 1 (8x8, starts at file 2, +2 px east per step, one jump of 6 px), 2 (8x8, 1 px north per
    step, all files), 3 (3x3, too small to be measured). Pixel track number = track index + 1.
    with_row_track=True (default False) adds track 4: 20 pixels in ONE row of the grid in all files (big enough to be measured, but
    its bounding box has no row: the cross-correlation is empty and no movement can be measured).
    with_tied_track=True (default False) adds track 4 as a 5x5 box (25 pixels) in all files, rain 0 except the centre pixel (even files) or two
    equal pixels on both sides of the centre (odd files): the cross-correlation has two equal maxima, no pixel is above its 99.5 % quantile (tied maximum)."""
    rng = np.random.default_rng(10)
    tex = {1: texture(rng, 8), 2: texture(rng, 8), 3: texture(rng, 3)}
    tex4 = np.random.default_rng(12).uniform(5, 60, 20)
    x1 = 10
    for i in range(NFILES):
        track = np.zeros((NY, NX), dtype=np.int32)
        field = np.full((NY, NX), np.nan, dtype=np.float32)
        if 2 <= i <= 9:
            if i > 2:
                x1 += 6 if i == 6 else 2
            track[30:38, x1:x1 + 8] = 1
            field[30:38, x1:x1 + 8] = tex[1]
        y2 = 50 - i
        track[y2:y2 + 8, 60:68] = 2
        field[y2:y2 + 8, 60:68] = tex[2]
        track[5:8, 5:8] = 3
        field[5:8, 5:8] = tex[3]
        if with_row_track:
            track[70, 20:40] = 4
            field[70, 20:40] = tex4
        if with_tied_track:
            track[70:75, 20:25] = 4
            field[70:75, 20:25] = 0.0
            if i % 2 == 0:
                field[72, 22] = 20.0                    # the centre of the box
            else:
                field[72, 21] = field[72, 23] = 20.0    # two pixels at the same distance from the centre: two equal maxima inside the 'same' window
        t = BASETIME0 + i * DT
        stamp = f"20250502_{19 + (5 * i) // 60:02d}{(5 * i) % 60:02d}00"
        xr.Dataset(
            {"time": (["time"], np.array([t])), "dbztracknumber": (["time", "y", "x"], track[None]),
             "dbz_comp": (["time", "y", "x"], field[None])}
        ).to_netcdf(os.path.join(path, f"mcstrack_{stamp}.nc"))
    return sorted(os.listdir(path))


def stats_start_times():
    start = np.array([BASETIME0 + 2 * DT, BASETIME0, BASETIME0])
    return start


def make_config(root, name, with_row_track=False):
    """Config of the synthetic run and its robust statistics file (3 tracks; 4 with with_row_track=True, default False: track 4 is
    in all 12 files, see write_pixel_files)."""
    out = os.path.join(root, name)
    os.makedirs(os.path.join(out, "stats"), exist_ok=True)
    config = {
        "stats_outpath": os.path.join(out, "stats") + "/", "startdate": "20250502.1900", "enddate": "20250502.2000",
        "start_basetime": BASETIME0 - 10, "end_basetime": BASETIME0 + NFILES * DT, "tracks_dimname": "tracks",
        "times_dimname": "times", "run_parallel": 0, "feature_type": "radar_feature", "pixel_radius": 3.0,
        "lag_for_speed": 1, "max_speed_thresh": 50, "mcsrobust_filebase": "robust_", "mcsfinal_filebase": "final_",
        "pixeltracking_outpath": os.path.join(root, "pixel") + "/", "pixeltracking_filebase": "mcstrack_",
        "track_number_for_speed": "dbztracknumber", "track_field_for_speed": "dbz_comp", "min_size_thresh_for_speed": 20,
    }
    ntracks = 4 if with_row_track else 3
    base = np.full((ntracks, NFILES), np.nan)
    start = stats_start_times()
    base[0, :8] = start[0] + np.arange(8) * DT
    base[1, :] = start[1] + np.arange(NFILES) * DT
    base[2, :] = start[2] + np.arange(NFILES) * DT
    if with_row_track:
        base[3, :] = BASETIME0 + np.arange(NFILES) * DT
    xr.Dataset({"base_time": (["tracks", "times"], base), "track_duration": (["tracks"], np.array([8, 12, 12, 12][:ntracks]))},
               coords={"tracks": np.arange(ntracks), "times": np.arange(NFILES)}).to_netcdf(
        config["stats_outpath"] + "robust_20250502.1900_20250502.2000.nc")
    return config


@pytest.fixture(scope="module")
def pixel_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("speed")
    os.makedirs(root / "pixel")
    write_pixel_files(str(root / "pixel"))
    return str(root)


@pytest.fixture(scope="module")
def row_pixel_dir(tmp_path_factory):
    """Synthetic pixel files with the 4th track that occupies one row of the grid."""
    root = tmp_path_factory.mktemp("speed_row")
    os.makedirs(root / "pixel")
    write_pixel_files(str(root / "pixel"), with_row_track=True)
    return str(root)


@pytest.fixture(scope="module")
def tied_pixel_dir(tmp_path_factory):
    """Synthetic pixel files with the 4th track whose cross-correlation has a tied maximum."""
    root = tmp_path_factory.mktemp("speed_tied")
    os.makedirs(root / "pixel")
    write_pixel_files(str(root / "pixel"), with_tied_track=True)
    return str(root)


class TestWorker:

    def test_sparse_is_the_dense_result_of_the_measured_tracks(self, pixel_dir):
        config = make_config(pixel_dir, "w")
        files = sorted(os.listdir(os.path.join(pixel_dir, "pixel")))
        pair = (os.path.join(pixel_dir, "pixel", files[3]), os.path.join(pixel_dir, "pixel", files[4]))
        dense = new.movement_of_feature_fft(pair, 3, config)
        old = ref.movement_of_feature_fft(pair, 3, config)
        for a, b in zip(dense, old):
            assert_same(a, b)                                        # default return unchanged
        track, y, x, time_lag, base_time, pixel_length = new.movement_of_feature_fft(pair, 3, config, sparse=True)
        assert_same(track, [0, 1])                                   # track 3 (3x3) is not measured
        assert_same(y, dense[0][[0, 1]]) and assert_same(x, dense[1][[0, 1]])
        assert time_lag == dense[2] == DT and base_time == dense[3]
        assert np.isnan(dense[0][2]) and np.isnan(dense[1][2])
        assert (y[0], x[0]) == (0.0, 2.0)                            # track 1 moves 2 pixels in x per step
        assert (y[1], x[1]) == (-1.0, 0.0)                           # track 2 moves 1 pixel in y per step

    def test_a_track_that_is_in_one_file_only_is_not_measured(self, pixel_dir):
        config = make_config(pixel_dir, "w2")
        files = sorted(os.listdir(os.path.join(pixel_dir, "pixel")))
        pair = (os.path.join(pixel_dir, "pixel", files[1]), os.path.join(pixel_dir, "pixel", files[2]))   # track 1 starts at file 2
        track = new.movement_of_feature_fft(pair, 3, config, sparse=True)[0]
        assert_same(track, [1])


class TestWorkerSizeThreshold:

    def test_a_track_with_exactly_min_size_thresh_pixels_is_measured(self, tmp_path):
        rng = np.random.default_rng(11)
        tex = rng.uniform(5, 60, (4, 5))                                       # 20 pixels
        tex19 = rng.uniform(5, 60, (19,))
        files = []
        for i in range(2):
            track = np.zeros((NY, NX), dtype=np.int32)
            field = np.full((NY, NX), np.nan, dtype=np.float32)
            track[10:14, 10 + i:15 + i] = 1                                    # 4 x 5 = 20 pixels
            field[10:14, 10 + i:15 + i] = tex
            flat = np.zeros(NY * NX, dtype=bool); flat[3000 + i:3019 + i] = True      # 19 pixels in a row
            track[flat.reshape(NY, NX)] = 2
            field[flat.reshape(NY, NX)] = tex19
            f = str(tmp_path / f"mcstrack_20250502_19{5 * i:02d}00.nc")
            xr.Dataset({"time": (["time"], np.array([BASETIME0 + i * DT])), "dbztracknumber": (["time", "y", "x"], track[None]),
                        "dbz_comp": (["time", "y", "x"], field[None])}).to_netcdf(f)
            files.append(f)
        config = {"track_number_for_speed": "dbztracknumber", "track_field_for_speed": "dbz_comp",
                  "min_size_thresh_for_speed": 20, "pixel_radius": 3.0}
        measured = new.movement_of_feature_fft(tuple(files), 2, config, sparse=True)[0]
        assert_same(measured, [0])
        dense = new.movement_of_feature_fft(tuple(files), 2, config)
        assert np.isfinite(dense[1][0]) and np.isnan(dense[1][1])


class TestMovementSpeedEndToEnd:

    def test_final_file_equals_the_old_implementation(self, pixel_dir):
        c_old, c_new = make_config(pixel_dir, "old"), make_config(pixel_dir, "new")
        old_file = ref.movement_speed(c_old)
        new_file = new.movement_speed(c_new)
        a = xr.open_dataset(old_file, decode_times=False, mask_and_scale=False)
        b = xr.open_dataset(new_file, decode_times=False, mask_and_scale=False)
        assert set(b.data_vars) - set(a.data_vars) == {"movement_u", "movement_v"} and set(a.data_vars) <= set(b.data_vars)
        assert b.attrs["max_speed_thresh"] == a.attrs["max_speed_thresh"] == 50
        assert set(b.attrs) - {"speed_pairs_measured", "speed_pairs_without_movement"} == set(a.attrs) and set(b.coords) == set(a.coords)
        assert b.attrs["speed_pairs_measured"] == 7 + 11 and b.attrs["speed_pairs_without_movement"] == 0     # track 1: 7 pairs, track 2: 11
        for name in a.data_vars:
            # The old step evaluates a spline at every value, the new one keeps the measured values: equal to float32 rounding here
            # (constant motion, so the interpolated value of the jump is the same)
            np.testing.assert_allclose(b[name].values, a[name].values, rtol=1e-5, atol=1e-5, err_msg=name)
            assert b[name].dtype == a[name].dtype and b[name].dims == a[name].dims
        speed, theta, dist = b["movement_speed"].values, b["movement_theta"].values, b["movement_distance"].values
        # track 1: 2 pixels (6 km) per 300 s = 20 m/s towards the east, for the 7 pairs of its 8 files; the 6-pixel jump
        # (60 m/s, above max_speed_thresh) is interpolated back to 20 m/s
        np.testing.assert_allclose(speed[0, :7], 20.0, rtol=1e-5)
        np.testing.assert_allclose(theta[0, :7], 90.0, rtol=1e-5)
        np.testing.assert_allclose(dist[0, :7], 6.0, rtol=1e-5)
        assert np.all(np.isnan(speed[0, 7:]))
        # track 2: 1 pixel (3 km) per step = 10 m/s, 11 pairs
        np.testing.assert_allclose(speed[1, :11], 10.0, rtol=1e-5)
        assert np.isnan(speed[1, 11])
        assert np.all(np.isnan(speed[2]))                                                  # track 3 (3x3 pixels) is too small


class TestTrackWithoutMeasurableMovement:
    """A track that occupies one row of the grid in both files (20 pixels, so it is measured) has an empty bounding box: the old code
    stopped the whole step with an IndexError (np.quantile of the empty map). Now its lags are NaN, it is logged and counted."""

    def pairs(self, root, i):
        files = sorted(os.listdir(os.path.join(root, "pixel")))
        return os.path.join(root, "pixel", files[i]), os.path.join(root, "pixel", files[i + 1])

    def test_the_old_code_stops_and_the_new_code_gives_nan_for_that_track_only(self, row_pixel_dir, pixel_dir, caplog):
        config4, config3 = make_config(row_pixel_dir, "wr", with_row_track=True), make_config(pixel_dir, "wr3")
        with pytest.raises(IndexError):
            ref.movement_of_feature_fft(self.pairs(row_pixel_dir, 3), 4, config4)
        track, y, x, _, _, pixel_length = new.movement_of_feature_fft(self.pairs(row_pixel_dir, 3), 4, config4, sparse=True)
        assert_same(track, [0, 1, 3])                                       # the row track is measured, with NaN lags
        assert np.isnan(y[2]) and np.isnan(x[2])                           # (pixel_length is the fixed pixel_radius here, NaN with area_method latlon)
        # the other tracks are exactly what the same pair gives without the row track (and the old code)
        track3, y3, x3, _, _, pixel_length3 = new.movement_of_feature_fft(self.pairs(pixel_dir, 3), 3, config3, sparse=True)
        assert_same(track3, [0, 1])
        assert_same(y[:2], y3)
        assert_same(x[:2], x3)
        assert_same(pixel_length[:2], pixel_length3)
        assert_same(y3, ref.movement_of_feature_fft(self.pairs(pixel_dir, 3), 3, config3)[0][[0, 1]])
        assert "No movement measurable for track 3" in caplog.text

    def test_a_constant_map_gives_nan_and_is_logged(self, tmp_path, caplog):
        """No pixel above the 99.5 % quantile because the map is constant (rain 0 in the mask): NaN lags and a log line. The frozen
        reference gives a huge lag here (the cast of NaN to int), the documented difference."""
        files = []
        for i in range(2):
            track = np.zeros((NY, NX), dtype=np.int32)
            field = np.full((NY, NX), np.nan, dtype=np.float32)
            track[10:15, 10 + i:15 + i] = 1                                   # 25 pixels, rain rate 0
            field[10:15, 10 + i:15 + i] = 0.0
            f = str(tmp_path / f"mcstrack_20250502_19{5 * i:02d}00.nc")
            xr.Dataset({"time": (["time"], np.array([BASETIME0 + i * DT])), "dbztracknumber": (["time", "y", "x"], track[None]),
                        "dbz_comp": (["time", "y", "x"], field[None])}).to_netcdf(f)
            files.append(f)
        config = {"track_number_for_speed": "dbztracknumber", "track_field_for_speed": "dbz_comp",
                  "min_size_thresh_for_speed": 20, "pixel_radius": 3.0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                                   # numpy: mean of empty slice, invalid value in cast
            old_result = ref.movement_of_feature_fft(tuple(files), 1, config)
        new_result = new.movement_of_feature_fft(tuple(files), 1, config)
        assert np.isnan(new_result[0][0]) and np.isnan(new_result[1][0])
        # Old code cast NaN to int (INT64_MIN on x86_64, 0 on ARM64), producing a finite bogus lag instead of NaN
        assert not np.isnan(old_result[0][0]) and not np.isnan(old_result[1][0])
        assert "tied maximum" in caplog.text
        sparse = new.movement_of_feature_fft(tuple(files), 1, config, sparse=True)
        assert_same(sparse[0], [0])                                           # measured, with a NaN lag
        assert new.count_unmeasurable_pairs([sparse], dict(config, speed_max_nan_pair_fraction=1)) == (1, 1)

    def test_a_plateau_maximum_gives_nan_and_the_other_tracks_are_unchanged(self, tied_pixel_dir, pixel_dir, caplog):
        """Rain only in one pixel (file 1) and two equal pixels (file 2): two equal maxima of the cross-correlation, no pixel above the
        99.5 % quantile although the map is not constant. The track gets NaN lags, the other tracks of the pair are what the same pair
        gives without it."""
        config4, config3 = make_config(tied_pixel_dir, "wt", with_row_track=True), make_config(pixel_dir, "wt3")
        track, y, x, _, _, _ = new.movement_of_feature_fft(self.pairs(tied_pixel_dir, 3), 4, config4, sparse=True)
        assert_same(track, [0, 1, 3])
        assert np.isnan(y[2]) and np.isnan(x[2])
        track3, y3, x3, _, _, _ = new.movement_of_feature_fft(self.pairs(pixel_dir, 3), 3, config3, sparse=True)
        assert_same(y[:2], y3)
        assert_same(x[:2], x3)
        assert "No movement measurable for track 3 (no pixel above the 99.5 %" in caplog.text

    def test_the_dense_step_counts_the_tied_pairs(self, tied_pixel_dir):
        with pytest.raises(RuntimeError, match="11 of 29"):
            new.movement_speed(make_config(tied_pixel_dir, "wtd1", with_row_track=True))             # default 5 %
        config = dict(make_config(tied_pixel_dir, "wtd2", with_row_track=True), speed_max_nan_pair_fraction=0.5)
        ds = xr.open_dataset(new.movement_speed(config), decode_times=False, mask_and_scale=False)
        assert ds.attrs["speed_pairs_measured"] == 29 and ds.attrs["speed_pairs_without_movement"] == 11
        speed, theta = ds["movement_speed"].values, ds["movement_theta"].values
        np.testing.assert_allclose(speed[1, :11], 10.0, rtol=1e-5)                                  # the other tracks are measured as before
        assert np.all(np.isnan(speed[3])) and np.all(np.isnan(theta[3]))                            # no speed, and no invented 45 degrees

    def test_count_and_limit(self, row_pixel_dir):
        config = make_config(row_pixel_dir, "wc", with_row_track=True)
        results = [new.movement_of_feature_fft(self.pairs(row_pixel_dir, i), 4, config, sparse=True) for i in range(NFILES - 1)]
        assert new.count_unmeasurable_pairs(results, dict(config, speed_max_nan_pair_fraction=1)) == (7 + 11 + 11, 11)
        with pytest.raises(RuntimeError, match="speed_max_nan_pair_fraction"):
            new.count_unmeasurable_pairs(results, config)                  # 11 of 29 = 38 % > the default 5 %
        assert new.count_unmeasurable_pairs(results, dict(config, speed_max_nan_pair_fraction=0.4))[1] == 11
        with pytest.raises(RuntimeError):
            new.count_unmeasurable_pairs(results, dict(config, speed_max_nan_pair_fraction=0.37))

    @pytest.mark.parametrize("n_nan, limit, stops", [(5, None, False), (6, None, True), (6, 0.06, False), (7, 0.06, True), (1, 0, True),
                                                       (0, 0, False), (100, 1, False), (5, 0.05, False), (0, None, False)])
    def test_the_limit_is_a_share_of_the_measured_pairs(self, n_nan, limit, stops):
        # 100 measured feature pairs in 10 file pairs, n_nan of them with a NaN lag
        lag = np.zeros(100)
        lag[:n_nan] = np.nan
        results = [(np.arange(10), lag[10 * i:10 * i + 10], lag[10 * i:10 * i + 10], 300.0, 0.0, np.ones(10)) for i in range(10)]
        config = {} if limit is None else {"speed_max_nan_pair_fraction": limit}
        if stops:
            with pytest.raises(RuntimeError):
                new.count_unmeasurable_pairs(results, config)
        else:
            assert new.count_unmeasurable_pairs(results, config) == (100, n_nan)

    def test_nothing_measured_does_not_stop(self):
        assert new.count_unmeasurable_pairs([], {}) == (0, 0)
        assert new.count_unmeasurable_pairs([(np.array([], dtype=int), np.array([]), np.array([]), 300.0, 0.0, np.array([]))], {}) == (0, 0)

    @pytest.mark.parametrize("value, expected", [(None, 0.05), (0, 0.0), (0.2, 0.2), (1, 1.0), ("0.1", 0.1)])
    def test_the_key_and_its_default(self, value, expected):
        assert new.get_speed_max_nan_pair_fraction({}) == 0.05                 # key missing
        assert new.get_speed_max_nan_pair_fraction({"speed_max_nan_pair_fraction": value}) == expected

    @pytest.mark.parametrize("value", [-0.1, 1.5, 5, "abc"])
    def test_a_value_outside_0_1_is_an_error_at_the_start_of_the_step(self, row_pixel_dir, value):
        config = dict(make_config(row_pixel_dir, "wv", with_row_track=True), speed_max_nan_pair_fraction=value)
        with pytest.raises(ValueError):
            new.movement_speed(config)

    def test_the_dense_step_stops_above_the_limit_and_records_the_count_below_it(self, row_pixel_dir):
        with pytest.raises(RuntimeError, match="11 of 29"):
            new.movement_speed(make_config(row_pixel_dir, "wd1", with_row_track=True))              # default 5 %
        config = dict(make_config(row_pixel_dir, "wd2", with_row_track=True), speed_max_nan_pair_fraction=0.5)
        ds = xr.open_dataset(new.movement_speed(config), decode_times=False, mask_and_scale=False)
        assert ds.attrs["speed_pairs_measured"] == 29 and ds.attrs["speed_pairs_without_movement"] == 11
        speed = ds["movement_speed"].values
        np.testing.assert_allclose(speed[1, :11], 10.0, rtol=1e-5)                                  # the other tracks are measured as before
        assert np.all(np.isnan(speed[3]))                                                           # the row track has no movement


class TestLagForSpeed:
    """lag_for_speed > 1 pairs the files `lag` steps apart: nfiles - lag pairs. The loop used to run over nfiles - 1 pairs (IndexError)."""

    @pytest.mark.parametrize("lag", [2, 3])
    def test_a_longer_lag_measures_the_same_motion(self, pixel_dir, lag):
        config = make_config(pixel_dir, f"lag{lag}")
        config["lag_for_speed"] = lag
        ds = xr.open_dataset(new.movement_speed(config), decode_times=False, mask_and_scale=False)
        speed, distance = ds["movement_speed"].values, ds["movement_distance"].values
        # track 2 moves 1 pixel (3 km) per 300 s step = 10 m/s, whatever the lag; a pair needs the track in both files
        n_pairs = NFILES - lag
        assert np.isfinite(speed[1]).sum() == n_pairs and np.all(np.isnan(speed[1][n_pairs:]))
        np.testing.assert_allclose(speed[1][:n_pairs], 10.0, rtol=1e-5)
        # the distance of a pair is divided by the lag: km per step
        np.testing.assert_allclose(distance[1][:n_pairs], 3.0, rtol=1e-5)

    def test_lag_one_is_not_changed(self, pixel_dir):
        config = make_config(pixel_dir, "lag1")
        ds = xr.open_dataset(new.movement_speed(config), decode_times=False, mask_and_scale=False)
        assert np.isfinite(ds["movement_speed"].values[1]).sum() == NFILES - 1
