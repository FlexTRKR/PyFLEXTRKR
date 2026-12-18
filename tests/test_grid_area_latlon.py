"""
Tests of the grid cell area of area_method 'latlon' (compute_grid_area) on regular, curvilinear and date-line-crossing grids.

The area of a cell is the cross product of the x and y grid-step vectors. The expected values come from formulas that the code does
not use:
  - regular lat/lon grids: the exact area of a cell on the sphere, R^2 dlon (sin(lat_north) - sin(lat_south)),
  - the Lambert conformal grid of the HRRR model: (dx / map factor)^2, the map factor being a closed formula of the latitude,
  - grids across the date line (-180/180) and across 0/360: the areas of the same grid with continuous longitudes,
  - latitudes from north to south: the areas of the same grid from south to north,
  - missing coordinates: NaN only at the missing pixel and its neighbours, the other areas unchanged.
"""
import numpy as np
import pytest

from pyflextrkr.ft_utilities import compute_grid_area

R = 6371.0  # Earth radius of PyFLEXTRKR [km]


# ---------------------------------------------------------------------------
# Grids and expected areas
# ---------------------------------------------------------------------------

def regular_grid(lat, lon):
    """
    2D latitude and longitude of 1D coordinates.

    Args:
        lat: np.ndarray
            1D latitude (ny,) [degrees].
        lon: np.ndarray
            1D longitude (nx,) [degrees].

    Returns:
        lat2d, lon2d: np.ndarray
            2D latitude and longitude (ny, nx) [degrees].
    """
    lon2d, lat2d = np.meshgrid(lon, lat)
    return lat2d, lon2d


def exact_regular_area(lat, dlat, dlon):
    """
    Exact area on the sphere of regular lat/lon cells centered at lat: R^2 dlon (sin(lat + dlat/2) - sin(lat - dlat/2)).

    Args:
        lat: np.ndarray
            Latitude of the cell centers [degrees].
        dlat: float
            Latitude spacing [degrees].
        dlon: float
            Longitude spacing [degrees].

    Returns:
        area: np.ndarray
            Cell areas [km^2], same shape as lat.
    """
    north, south = np.deg2rad(lat + dlat / 2), np.deg2rad(lat - dlat / 2)
    return R ** 2 * np.deg2rad(dlon) * np.abs(np.sin(north) - np.sin(south))


# Lambert conformal projection of the HRRR model on a sphere: tangent at 38.5 N, central longitude 97.5 W
HRRR_LAT0, HRRR_LON0 = np.deg2rad(38.5), np.deg2rad(-97.5)
HRRR_N = np.sin(HRRR_LAT0)                                                        # cone constant
HRRR_F = np.cos(HRRR_LAT0) * np.tan(np.pi / 4 + HRRR_LAT0 / 2) ** HRRR_N / HRRR_N


def hrrr_position(x, y, dx=3.0):
    """
    Latitude and longitude of fractional grid positions on the HRRR grid: Lambert conformal, tangent at 38.5 N, central
    longitude 97.5 W, first grid point 21.138 N 122.72 W, sphere (same as the helper of tests/test_movement_speed_latlon.py).

    Args:
        x, y: float or np.ndarray
            Grid position in steps from the first grid point.
        dx: float (default 3.0)
            Grid spacing of the projection [km].

    Returns:
        lat, lon: same type as x and y
            Latitude and longitude [degrees].
    """
    rho = lambda lat: R * HRRR_F / np.tan(np.pi / 4 + lat / 2) ** HRRR_N
    # Projection coordinates of the first grid point, then of the position
    lat1, lon1 = np.deg2rad(21.138), np.deg2rad(-122.72)
    xp = rho(lat1) * np.sin(HRRR_N * (lon1 - HRRR_LON0)) + np.asarray(x) * dx
    yp = rho(HRRR_LAT0) - rho(lat1) * np.cos(HRRR_N * (lon1 - HRRR_LON0)) + np.asarray(y) * dx
    # Inverse projection
    r, angle = np.hypot(xp, rho(HRRR_LAT0) - yp), np.arctan2(xp, rho(HRRR_LAT0) - yp)
    return np.rad2deg(2 * np.arctan((R * HRRR_F / r) ** (1 / HRRR_N)) - np.pi / 2), np.rad2deg(HRRR_LON0 + angle / HRRR_N)


def hrrr_map_factor(lat):
    """
    Map factor of the HRRR Lambert conformal projection (ratio of the projected to the true distance).

    Args:
        lat: np.ndarray
            Latitude [degrees].

    Returns:
        m: np.ndarray
            Map factor, 1 at 38.5 N, same shape as lat.
    """
    lat = np.deg2rad(lat)
    return HRRR_N * HRRR_F / (np.cos(lat) * np.tan(np.pi / 4 + lat / 2) ** HRRR_N)


# ---------------------------------------------------------------------------
# Regular grids
# ---------------------------------------------------------------------------

class TestRegularGrid:

    @pytest.mark.parametrize("lat_band", [(-5, 5), (25, 35), (55, 65), (75, 85), (-89, -79)])
    @pytest.mark.parametrize("spacing", [0.1, 0.25, 1.0])
    def test_exact_sphere_area_at_several_latitudes(self, lat_band, spacing):
        # Cell centers of a regular grid inside the latitude band
        lat = np.arange(lat_band[0] + spacing / 2, lat_band[1], spacing)
        lon = np.arange(-20 + spacing / 2, -10, spacing)
        area = compute_grid_area(*regular_grid(lat, lon))
        expected = exact_regular_area(regular_grid(lat, lon)[0], spacing, spacing)
        # Finite differences of chords: relative error 8.9e-5 (spacing / 1 degree)^2 inside, 2.2e-4 (spacing / 1 degree)^2 at the edges
        np.testing.assert_allclose(area[1:-1, 1:-1], expected[1:-1, 1:-1], rtol=9e-5 * spacing ** 2)
        np.testing.assert_allclose(area, expected, rtol=2.2e-4 * spacing ** 2)

    def test_1d_and_2d_coordinates_agree(self):
        lat, lon = np.arange(-30, 30, 0.5), np.arange(100, 120, 0.5)
        np.testing.assert_array_equal(compute_grid_area(lat, lon), compute_grid_area(*regular_grid(lat, lon)))

    def test_different_spacing_in_x_and_y(self):
        lat, lon = np.arange(40, 50, 0.1), np.arange(0, 10, 0.25)
        area = compute_grid_area(lat, lon)
        np.testing.assert_allclose(area, exact_regular_area(regular_grid(lat, lon)[0], 0.1, 0.25), rtol=1.4e-5)

    def test_whole_globe_sums_to_the_sphere(self):
        # 0.5 degree global grid, -180/180 longitudes
        lat, lon = np.arange(-89.75, 90, 0.5), np.arange(-179.75, 180, 0.5)
        np.testing.assert_allclose(compute_grid_area(lat, lon).sum(), 4 * np.pi * R ** 2, rtol=1e-4)

    def test_float32_coordinates_are_computed_in_float64(self):
        lat, lon = np.arange(30, 40, 0.1), np.arange(0, 10, 0.1)
        area32 = compute_grid_area(*[a.astype(np.float32) for a in regular_grid(lat, lon)])
        assert area32.dtype == np.float64
        # float32 coordinates hold 1e-6 degree at 40 degrees: 1e-5 of the 0.1 degree spacing
        np.testing.assert_allclose(area32, compute_grid_area(lat, lon), rtol=1e-4)


# ---------------------------------------------------------------------------
# Latitudes from north to south and longitudes across the date line or 0/360
# ---------------------------------------------------------------------------

class TestOrientationAndDateLine:

    def test_latitudes_from_north_to_south(self):
        lat, lon = np.arange(50, 40, -0.25), np.arange(0, 5, 0.25)
        area = compute_grid_area(lat, lon)
        assert np.all(area > 0)
        np.testing.assert_allclose(area, compute_grid_area(lat[::-1], lon)[::-1], rtol=1e-12)
        np.testing.assert_allclose(area, exact_regular_area(regular_grid(lat, lon)[0], 0.25, 0.25), rtol=1.4e-5)

    def test_longitudes_from_east_to_west(self):
        lat, lon = np.arange(10, 20, 0.25), np.arange(5, 0, -0.25)
        np.testing.assert_allclose(compute_grid_area(lat, lon), compute_grid_area(lat, lon[::-1])[:, ::-1], rtol=1e-12)

    @pytest.mark.parametrize("wrap", ["-180/180", "0/360"])
    def test_grid_across_the_date_line_or_0_360(self, wrap):
        # Continuous longitudes across the jump, then the same longitudes as stored in the data
        if wrap == "-180/180":
            lon_continuous = np.arange(170.05, 190, 0.1)
            lon_stored = np.where(lon_continuous > 180, lon_continuous - 360, lon_continuous)
        else:
            lon_continuous = np.arange(-9.95, 10, 0.1)
            lon_stored = np.mod(lon_continuous, 360)
        lat = np.arange(-20.05, 20, 0.1)
        area = compute_grid_area(lat, lon_stored)
        # Same areas as without the jump, and the exact ones
        np.testing.assert_allclose(area, compute_grid_area(lat, lon_continuous), rtol=1e-9)
        np.testing.assert_allclose(area, exact_regular_area(regular_grid(lat, lon_stored)[0], 0.1, 0.1), rtol=2.2e-6)

    def test_curvilinear_grid_across_the_date_line(self):
        # HRRR-like Lambert grid moved 82.5 degrees west: its central longitude is 180, the grid crosses the date line
        yy, xx = np.mgrid[0:200:5, 0:1800:20].astype(float)
        lat, lon = hrrr_position(xx, yy, dx=60.0)
        lon_moved = np.mod(lon - 82.5 + 180, 360) - 180
        assert lon_moved.min() < -170 and lon_moved.max() > 170
        np.testing.assert_allclose(compute_grid_area(lat, lon_moved), compute_grid_area(lat, lon), rtol=1e-9)


# ---------------------------------------------------------------------------
# Curvilinear grid: HRRR Lambert conformal projection
# ---------------------------------------------------------------------------

class TestHRRRGrid:

    def test_area_is_dx_over_map_factor_squared(self):
        # Whole HRRR grid (1799 x 1059 points, 3 km)
        yy, xx = np.mgrid[0:1059, 0:1799].astype(float)
        lat, lon = hrrr_position(xx, yy)
        area = compute_grid_area(lat, lon)
        expected = (3.0 / hrrr_map_factor(lat)) ** 2
        np.testing.assert_allclose(area, expected, rtol=1e-5)

    def test_coarse_hrrr_grid(self):
        # 30 km version of the HRRR projection: second order differences still give 1e-4
        yy, xx = np.mgrid[0:106, 0:180].astype(float)
        lat, lon = hrrr_position(xx, yy, dx=30.0)
        np.testing.assert_allclose(compute_grid_area(lat, lon), (30.0 / hrrr_map_factor(lat)) ** 2, rtol=1e-4)


# ---------------------------------------------------------------------------
# Missing coordinates and degenerate grids
# ---------------------------------------------------------------------------

class TestMissingAndDegenerate:

    @pytest.mark.parametrize("missing", ["lat", "lon", "both"])
    def test_missing_coordinates_only_affect_their_neighbours(self, missing):
        lat, lon = regular_grid(np.arange(30, 32, 0.1), np.arange(0, 2, 0.1))
        complete = compute_grid_area(lat, lon)
        # Remove the coordinates of one interior pixel
        lat_m, lon_m = lat.copy(), lon.copy()
        if missing in ("lat", "both"):
            lat_m[8, 12] = np.nan
        if missing in ("lon", "both"):
            lon_m[8, 12] = np.nan
        area = compute_grid_area(lat_m, lon_m)
        # NaN at the pixel and its 4 neighbours, the other areas unchanged
        expected_nan = np.zeros(lat.shape, bool)
        expected_nan[[8, 7, 9, 8, 8], [12, 12, 12, 11, 13]] = True
        np.testing.assert_array_equal(np.isnan(area), expected_nan)
        np.testing.assert_array_equal(area[~expected_nan], complete[~expected_nan])

    def test_missing_coordinates_at_the_domain_edge(self):
        lat, lon = regular_grid(np.arange(30, 32, 0.1), np.arange(0, 2, 0.1))
        lat[0, 5] = np.nan
        area = compute_grid_area(lat, lon)
        # NaN at the pixel, its x neighbours and the row below; the second order one-sided difference of row 0 also uses row 2,
        # but row 2 itself (centered on rows 1 and 3) stays valid
        expected_nan = np.zeros(lat.shape, bool)
        expected_nan[[0, 0, 0, 1], [4, 5, 6, 5]] = True
        np.testing.assert_array_equal(np.isnan(area), expected_nan)

    def test_single_row_and_column_get_a_one_degree_cell(self):
        # Single row: x step from the longitudes, a cell height of 1 degree of latitude (as before the change)
        lon = np.arange(0, 5, 0.5)
        area_row = compute_grid_area(np.array([45.0]), lon)
        assert area_row.shape == (1, lon.size)
        np.testing.assert_allclose(area_row, R * np.deg2rad(0.5) * np.cos(np.deg2rad(45)) * R * np.deg2rad(1.0), rtol=1e-4)
        # Single column: y step from the latitudes, a cell width of 1 degree of longitude
        lat = np.arange(10, 20, 0.5)
        area_column = compute_grid_area(lat, np.array([100.0]))
        np.testing.assert_allclose(area_column[:, 0], R * np.deg2rad(0.5) * R * np.deg2rad(1.0) * np.cos(np.deg2rad(lat)), rtol=1e-4)

    def test_mismatched_coordinates_raise(self):
        with pytest.raises(ValueError):
            compute_grid_area(np.zeros((3, 4)), np.zeros(4))
        with pytest.raises(ValueError):
            compute_grid_area(np.zeros((3, 4)), np.zeros((4, 3)))
