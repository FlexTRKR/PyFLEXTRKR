"""
Tests of the movement speed on latitude/longitude grids (area_method 'latlon', issue FlexTRKR/PyFLEXTRKR#155).

The movement is measured in grid steps. On a lat/lon grid a step in x is cos(latitude) shorter than a step in y, and on a curvilinear grid
the x direction is not due east, so every feature needs the east and north distance of both grid steps. The expected values
come from formulas that the code does not use: R cos(lat) dlon and R dlat on regular grids, and the great-circle distance and bearing between the
start and end position on the Lambert conformal grid of the HRRR model.

  - compute_grid_step_vectors: regular grids (also north to south, at the date line, coarse), the HRRR grid, missing values,
  - get_feature_grid_step, pixel_movement_to_km: fractional pixels, directions, fixed pixel size,
  - the whole step, dense and rows, with features at several latitudes, across the date line and on the HRRR grid,
  - area_method 'fixed': bit-identical to the conversion before the change.
"""
import os

import numpy as np
import pytest
import xarray as xr

from pyflextrkr import movement_speed as ms
from pyflextrkr.ft_utilities import compute_grid_area, compute_grid_step_vectors, save_grid_area
from pyflextrkr.movement_speed_rows import movement_speed_rows
from pyflextrkr.rowstats import dense_to_rows, read_tables, table_differences, write_rows

R = 6371.0                     # Earth radius of PyFLEXTRKR [km]
KM_PER_DEG = np.pi * R / 180   # 111.19 km
BASETIME0 = 1577836800.0       # 2020-01-01 00:00
DT = 3600.0                    # time between the pixel files [s]


# ---------------------------------------------------------------------------
# Grids and the expected movement
# ---------------------------------------------------------------------------

def regular_grid(lat, lon):
    """2D latitude and longitude of the 1D coordinates lat and lon."""
    lon2d, lat2d = np.meshgrid(lon, lat)
    return lat2d, lon2d


def hrrr_position(x, y, dx=3.0):
    """
    Latitude and longitude of fractional grid positions on the HRRR grid: Lambert conformal, tangent at 38.5 N, central
    longitude 97.5 W, first grid point 21.138 N 122.72 W, sphere.

    Args:
        x, y: float or np.array
            Grid position in steps from the first grid point.
        dx: float (default 3.0)
            Grid spacing of the projection [km].

    Returns:
        lat, lon: same type
            Latitude and longitude [degrees].
    """
    lat0, lon0 = np.deg2rad(38.5), np.deg2rad(-97.5)
    n = np.sin(lat0)
    f = np.cos(lat0) * np.tan(np.pi / 4 + lat0 / 2) ** n / n
    rho = lambda lat: R * f / np.tan(np.pi / 4 + lat / 2) ** n
    # Projection coordinates of the first grid point, then of the position
    lat1, lon1 = np.deg2rad(21.138), np.deg2rad(-122.72)
    xp = rho(lat1) * np.sin(n * (lon1 - lon0)) + np.asarray(x) * dx
    yp = rho(lat0) - rho(lat1) * np.cos(n * (lon1 - lon0)) + np.asarray(y) * dx
    # Inverse projection
    r, angle = np.hypot(xp, rho(lat0) - yp), np.arctan2(xp, rho(lat0) - yp)
    return np.rad2deg(2 * np.arctan((R * f / r) ** (1 / n)) - np.pi / 2), np.rad2deg(lon0 + angle / n)


def great_circle(lat1, lon1, lat2, lon2):
    """East and north component [km] of the great circle from point 1 to point 2, with the direction at its middle."""
    p = [np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]) for a, b in np.deg2rad([(lat1, lon1), (lat2, lon2)])]
    distance = R * 2 * np.arcsin(np.linalg.norm(p[1] - p[0]) / 2)
    middle = (p[0] + p[1]) / np.linalg.norm(p[0] + p[1])
    lon = np.arctan2(middle[1], middle[0])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    chord = p[1] - p[0]
    return distance * chord @ east / np.linalg.norm(chord), distance * chord @ np.cross(middle, east) / np.linalg.norm(chord)


# ---------------------------------------------------------------------------
# Grid step vectors
# ---------------------------------------------------------------------------

class TestGridStepVectors:

    @pytest.mark.parametrize("spacing", [0.1, 1.0])
    def test_regular_grid(self, spacing):
        lat2d, lon2d = regular_grid(np.arange(-60 + spacing / 2, 60, spacing), np.arange(0, 12, spacing))
        x_east, x_north, y_east, y_north = compute_grid_step_vectors(lat2d, lon2d)
        np.testing.assert_allclose(x_east, KM_PER_DEG * spacing * np.cos(np.deg2rad(lat2d)), rtol=2e-4)
        np.testing.assert_allclose(y_north, KM_PER_DEG * spacing, rtol=2e-4)
        np.testing.assert_allclose(y_east, 0, atol=1e-9)
        np.testing.assert_allclose(x_north, 0, atol=1e-3 * KM_PER_DEG * spacing)

    def test_latitudes_from_north_to_south_have_a_negative_y_step(self):
        lat2d, lon2d = regular_grid(np.arange(50, 40, -0.25), np.arange(0, 5, 0.25))
        vectors = compute_grid_step_vectors(lat2d, lon2d)
        np.testing.assert_allclose(vectors[3], -KM_PER_DEG * 0.25, rtol=1e-4)
        assert np.all(vectors[0] > 0)

    @pytest.mark.parametrize("lon", [np.arange(175, 185, 0.1), np.arange(-5, 5, 0.1)])
    def test_a_jump_of_the_longitude_has_no_effect(self, lon):
        lat = np.arange(40, 45, 0.1)
        smooth = compute_grid_step_vectors(*regular_grid(lat, lon))
        for wrapped in ((lon + 180) % 360 - 180, lon % 360):
            np.testing.assert_allclose(compute_grid_step_vectors(*regular_grid(lat, wrapped)), smooth, atol=1e-8)

    @pytest.mark.parametrize("x, y", [(100, 100), (900, 530), (1700, 950), (100, 950)])
    def test_hrrr_grid(self, x, y):
        yy, xx = np.mgrid[y - 3:y + 4, x - 3:x + 4]
        vectors = compute_grid_step_vectors(*hrrr_position(xx, yy))[:, 3, 3]
        # Great circle over one step, centered at the pixel
        expected_x = great_circle(*hrrr_position(x - 0.5, y), *hrrr_position(x + 0.5, y))
        expected_y = great_circle(*hrrr_position(x, y - 0.5), *hrrr_position(x, y + 0.5))
        np.testing.assert_allclose(vectors, expected_x + expected_y, atol=1e-4)
        # The grid is conformal (equal lengths, right angle) and turned away from the west-east direction at its sides
        assert np.hypot(*vectors[:2]) == pytest.approx(np.hypot(*vectors[2:]), rel=1e-4)
        assert abs(vectors[0] * vectors[2] + vectors[1] * vectors[3]) < 1e-3
        if x != 900:
            assert abs(np.degrees(np.arctan2(vectors[1], vectors[0]))) > 7

    def test_missing_coordinates_stay_at_the_pixel_and_its_neighbours(self):
        lat2d, lon2d = regular_grid(np.arange(40, 45, 0.5), np.arange(0, 5, 0.5))
        lat2d[4, 4] = np.nan
        bad = ~np.isfinite(compute_grid_step_vectors(lat2d, lon2d)).all(axis=0)
        assert bad[4, 4] and bad.sum() == 5

    def test_a_single_row_has_no_y_step(self):
        vectors = compute_grid_step_vectors(*regular_grid(np.array([60.0]), np.arange(0, 5, 0.5)))
        np.testing.assert_allclose(vectors[0], KM_PER_DEG * 0.25, rtol=1e-4)
        assert np.isnan(vectors[2:]).all()


class TestFeatureGridStep:

    def test_mean_over_the_pixels_of_the_feature(self):
        lat2d, lon2d = regular_grid(np.arange(0, 60, 1.0), np.arange(0, 60, 1.0))
        mask = np.zeros((20, 10), dtype=bool)
        mask[[2, 17], 5] = True                                              # latitudes 32 and 47
        step = ms.get_feature_grid_step(lat2d, lon2d, mask, 30, 20)
        np.testing.assert_allclose(step[0], KM_PER_DEG * np.cos(np.deg2rad([32, 47])).mean(), rtol=2e-4)
        np.testing.assert_allclose(step[3], KM_PER_DEG, rtol=2e-4)

    @pytest.mark.parametrize("ymin, xmin", [(0, 0), (57, 57), (0, 57)])
    def test_domain_corners(self, ymin, xmin):
        lat2d, lon2d = regular_grid(np.arange(0, 6, 0.1), np.arange(0, 6, 0.1))
        step = ms.get_feature_grid_step(lat2d, lon2d, np.ones((3, 3), dtype=bool), ymin, xmin)
        expected = KM_PER_DEG * 0.1 * np.cos(np.deg2rad(lat2d[ymin:ymin + 3, 0])).mean()
        np.testing.assert_allclose(step, [expected, 0, 0, KM_PER_DEG * 0.1], atol=1e-4)

    def test_missing_coordinates(self):
        lat2d, lon2d = regular_grid(np.arange(40, 46, 0.1), np.arange(0, 6, 0.1))
        full = ms.get_feature_grid_step(lat2d, lon2d, np.ones((20, 20), dtype=bool), 10, 10)
        lat2d[15, 15] = np.nan
        np.testing.assert_allclose(ms.get_feature_grid_step(lat2d, lon2d, np.ones((20, 20), dtype=bool), 10, 10), full, rtol=1e-3, atol=1e-6)
        lat2d[:] = np.nan
        assert np.isnan(ms.get_feature_grid_step(lat2d, lon2d, np.ones((20, 20), dtype=bool), 10, 10)).all()


class TestPixelMovementToKm:

    def test_directions_and_fractional_pixels(self):
        # 60 N, 0.1 degree: one step is 5.56 km in x and 11.12 km in y
        step = np.array([[KM_PER_DEG * 0.05, 0, 0, KM_PER_DEG * 0.1]])
        x = np.array([1.0, 0, -1, 0, 2, 0.5, 0, np.nan])
        y = np.array([0.0, 1, 0, -1, 1, 0.25, 0, np.nan])
        n = len(x)
        mag, x_km, y_km, speed, theta = ms.pixel_movement_to_km(x, y, np.full(n, DT), np.repeat(step, n, axis=0))
        np.testing.assert_allclose(x_km, x * KM_PER_DEG * 0.05)
        np.testing.assert_allclose(y_km, y * KM_PER_DEG * 0.1)
        np.testing.assert_allclose(mag, np.hypot(x_km, y_km))
        np.testing.assert_allclose(speed, mag * 1000 / DT)
        np.testing.assert_allclose(theta, [90, 0, 270, 180, 45, 45, np.nan, np.nan], atol=1e-9)

    def test_north_is_never_360(self):
        step = np.array([[5.0, 0, -1e-9, 10.0]])
        theta = ms.pixel_movement_to_km(np.array([0.0]), np.array([1.0]), np.array([DT]), step)[4]
        assert np.float32(theta[0]) == 0

    def test_fixed_pixel_size_is_bit_identical_to_the_old_conversion(self):
        rng = np.random.default_rng(1)
        x, y = rng.integers(-9, 10, (2, 500)).astype(float)
        x[:5], y[:5] = np.nan, np.nan
        time_lag, pixel_length = np.full(500, 600.0), np.full(500, 3.3)
        r_mag, r_dir, r_speed = ms.offset_to_speed(x, y, time_lag)
        old = (r_mag * pixel_length, x * pixel_length, y * pixel_length, r_speed * pixel_length * 1000., r_dir)
        for a, b in zip(ms.pixel_movement_to_km(x, y, time_lag, pixel_length), old):
            np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# The whole step: pixel files -> final statistics
# ---------------------------------------------------------------------------

NFILES = 6


def run_step(root, lat2d, lon2d, features, rows=False, smooth=False, **overrides):
    """
    Write pixel files with features that move by a constant number of pixels, and the robust statistics, and run the movement speed step.

    Args:
        root: pathlib.Path
            Empty folder of the test.
        lat2d, lon2d: np.array, shape [y, x]
            Grid.
        features: list of tuples
            (first row, first column, x steps per file, y steps per file) of features of 11 x 11 pixels; the columns are periodic.
        rows: boolean (default False)
            True: run the rows step as well and check that its tables equal the dense file.
        smooth: boolean (default False)
            False: random rain rates, True: a smooth rain maximum in the center of the feature.
        **overrides:
            Config keys to change (default: area_method 'latlon', pbc_direction 'x').

    Returns:
        ds: xr.Dataset
            The final statistics.
    """
    dates = "20200101.0000_20200101.0600"
    os.makedirs(root / "pixel")
    os.makedirs(root / "stats")
    texture = np.random.default_rng(3).uniform(5, 60, (11, 11))
    if smooth:
        offset = np.arange(11) - 5
        texture = 60 * np.exp(-(offset[:, None] ** 2 + offset ** 2) / 18)
    # Loop over the pixel files
    for i in range(NFILES):
        track, rain = np.zeros(lat2d.shape, dtype=np.int32), np.full(lat2d.shape, np.nan, dtype=np.float32)
        # Loop over the features: put each one at its position of this time
        for number, (row, column, dx, dy) in enumerate(features, start=1):
            position = np.ix_(row + i * dy + np.arange(11), (column + i * dx + np.arange(11)) % lat2d.shape[1])
            track[position], rain[position] = number, texture
        xr.Dataset({"time": (["time"], [BASETIME0 + i * DT]), "pcptracknumber": (["time", "y", "x"], track[None]),
                    "precipitation": (["time", "y", "x"], rain[None])}).to_netcdf(root / "pixel" / f"mcstrack_20200101_{i:02d}0000.nc")
    base_time = np.tile(BASETIME0 + np.arange(NFILES) * DT, (len(features), 1))
    xr.Dataset({"base_time": (["tracks", "times"], base_time), "track_duration": (["tracks"], np.full(len(features), NFILES))},
               coords={"tracks": np.arange(len(features)), "times": np.arange(NFILES)}).to_netcdf(root / "stats" / f"robust_{dates}.nc")
    config = {
        "stats_outpath": f"{root}/stats/", "startdate": dates[:13], "enddate": dates[14:], "start_basetime": BASETIME0 - 10,
        "end_basetime": BASETIME0 + NFILES * DT, "tracks_dimname": "tracks", "times_dimname": "times", "run_parallel": 0,
        "feature_type": "tb_pf", "pixel_radius": 10.0, "area_method": "latlon", "grid_area_file": f"{root}/stats/grid_area_from_latlon.nc",
        "pbc_direction": "x", "lag_for_speed": 1, "max_speed_thresh": 50, "mcsrobust_filebase": "robust_", "mcsfinal_filebase": "final_",
        "pixeltracking_outpath": f"{root}/pixel/", "pixeltracking_filebase": "mcstrack_", "track_number_for_speed": "pcptracknumber",
        "track_field_for_speed": "precipitation", "min_size_thresh_for_speed": 20, **overrides}
    if config["area_method"] == "latlon":
        save_grid_area(compute_grid_area(lat2d, lon2d), lat2d, lon2d, config["grid_area_file"])
    final = ms.movement_speed(config)
    if rows:
        write_rows(dense_to_rows(f"{root}/stats/robust_{dates}.nc"), f"{root}/stats/robust_{dates}.rows")
        assert table_differences(dense_to_rows(final), read_tables(movement_speed_rows(config))) == []
    return xr.open_dataset(final, decode_times=False).load()


class TestWholeStep:

    LAT, LON = np.arange(-59.75, 60, 0.5), np.arange(-179.75, 180, 0.5)

    def check_regular(self, ds, features):
        """Compare the final statistics with R cos(lat) dlon and R dlat of the features."""
        for itrack, (row, _, dx, dy) in enumerate(features):
            # Mean of cos(lat) over the pixels of both times of each file pair
            cos_lat = np.array([np.cos(np.deg2rad(self.LAT[[r + i * dy + d for d in (0, dy) for r in range(row, row + 11)]])).mean()
                                for i in range(NFILES - 1)])
            east, north = dx * 0.5 * KM_PER_DEG * cos_lat, dy * 0.5 * KM_PER_DEG
            result = ds.isel(tracks=itrack, times=slice(0, NFILES - 1))
            # (the bounding box of the step has no last row and column, so the mean differs by up to half a row)
            np.testing.assert_allclose(result.movement_distance_x, east, rtol=0.01, atol=1e-3)
            np.testing.assert_allclose(result.movement_distance_y, north, rtol=2e-4, atol=1e-3)
            np.testing.assert_allclose(result.movement_speed, np.hypot(east, north) / 3.6, rtol=0.01)
            np.testing.assert_allclose(result.movement_theta, np.degrees(np.arctan2(east, north)) % 360, atol=0.3)

    def test_regular_grid_at_several_latitudes(self, tmp_path):
        # Latitudes of the feature centers: -52, -27, 0, 18, 33, 45; towards the east, west, north, south and diagonal
        features = [(10, 100, 2, 0), (60, 200, -2, 0), (115, 300, 2, 0), (150, 400, 0, 2), (180, 500, 0, -2), (205, 600, 2, 1), (205, 60, -2, 0)]
        ds = run_step(tmp_path, *regular_grid(self.LAT, self.LON), features, rows=True)
        self.check_regular(ds, features)
        assert "zonal and meridional" in ds.attrs["movement_components"]

    def test_feature_that_crosses_the_date_line(self, tmp_path):
        # Start 8 and 4 columns west of the date line: they are on both sides of it in every file.
        # (Smooth rain: the correlation map of such a feature is as wide as the domain, so the lag is the mean position of many more
        # pixels around the peak than for other features, and random rain rates can shift it by a pixel. This is the lag, not its conversion to km.)
        features = [(200, 720 - 8, 1, 0), (60, 720 - 4, -1, 1)]
        self.check_regular(run_step(tmp_path, *regular_grid(self.LAT, self.LON), features, smooth=True), features)

    def test_latitudes_from_north_to_south(self, tmp_path):
        features = [(30, 100, 0, 2), (30, 300, 2, 0)]                        # 2 rows per file towards the south, 2 columns towards the east
        ds = run_step(tmp_path, *regular_grid(self.LAT[::-1], self.LON), features)
        np.testing.assert_allclose(ds.movement_distance_y[0, :5], -KM_PER_DEG, rtol=1e-3)
        np.testing.assert_allclose(ds.movement_theta[:, :5], [[180.0] * 5, [90.0] * 5], atol=0.1)

    def test_hrrr_grid(self, tmp_path):
        """The HRRR grid at 12 km: the result is the great circle between the positions of the feature, not its x and y steps."""
        yy, xx = np.mgrid[0:264, 0:449]
        lat2d, lon2d = hrrr_position(xx, yy, dx=12.0)
        features = [(20, 20, 3, 0), (240, 400, 3, 0), (240, 30, 0, -3), (130, 220, 2, 2)]
        ds = run_step(tmp_path, lat2d, lon2d, features, pbc_direction="none")
        for itrack, (row, column, dx, dy) in enumerate(features):
            for i in range(NFILES - 1):
                # Positions of the center of the feature in the two files of the pair
                x, y = column + 5 + i * dx, row + 5 + i * dy
                east, north = great_circle(*hrrr_position(x, y, dx=12.0), *hrrr_position(x + dx, y + dy, dx=12.0))
                got = ds.isel(tracks=itrack, times=i)
                np.testing.assert_allclose([got.movement_distance_x, got.movement_distance_y], [east, north], atol=0.05)
                np.testing.assert_allclose(got.movement_speed, np.hypot(east, north) / 3.6, rtol=2e-3)
                np.testing.assert_allclose(got.movement_theta, np.degrees(np.arctan2(east, north)) % 360, atol=0.2)
        # The x direction of the grid is more than 10 degrees away from due east in the southwest and northeast corners
        assert abs(ds.movement_theta[0, 0] - 90) > 10 and abs(ds.movement_theta[1, 0] - 90) > 10

    def test_fixed_pixel_size_ignores_the_coordinates(self, tmp_path):
        features = [(205, 600, 2, 1), (10, 100, -2, 0)]
        ds = run_step(tmp_path, *regular_grid(self.LAT, self.LON), features, rows=True, area_method="fixed")
        np.testing.assert_allclose(ds.movement_distance_x[:, :5], [[20.0] * 5, [-20.0] * 5])
        np.testing.assert_allclose(ds.movement_distance_y[:, :5], [[10.0] * 5, [0.0] * 5])
        assert "movement_components" not in ds.attrs

    def test_the_grid_must_be_the_one_of_the_pixel_files(self, tmp_path):
        lat2d, lon2d = regular_grid(self.LAT, self.LON)
        other = str(tmp_path / "other_grid.nc")
        save_grid_area(compute_grid_area(lat2d[:50], lon2d[:50]), lat2d[:50], lon2d[:50], other)
        os.makedirs(tmp_path / "run")
        run_step(tmp_path / "run", lat2d, lon2d, [(100, 100, 1, 0)])
        files = [str(tmp_path / "run" / "pixel" / f"mcstrack_20200101_0{i}0000.nc") for i in range(2)]
        config = {"track_number_for_speed": "pcptracknumber", "track_field_for_speed": "precipitation", "min_size_thresh_for_speed": 20,
                  "pixel_radius": 10.0, "area_method": "latlon", "grid_area_file": other}
        with pytest.raises(ValueError, match="is not the one of the pixel files"):
            ms.movement_of_feature_fft(tuple(files), 1, config)
