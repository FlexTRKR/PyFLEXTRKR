"""
Tests of the shape statistics in km on latitude/longitude grids (area_method 'latlon'): pyflextrkr.feature_shape.

Before, the major/minor axis and perimeter of clouds and precipitation features (PFs) were measured in pixels and converted with one
length, sqrt(domain-mean pixel area) (10.07 km on the 0.1 degree global grid), although a grid step in x is R cos(lat) dlon and one in y
is R dlat. The expected values here come from geometry that the code does not use: ellipses defined on the plane tangent to the Earth
at their center (azimuthal equidistant coordinates of every pixel from its latitude/longitude), so the exact axes, orientation
(from north) and perimeter are known.

  - shape_stats_km with grid steps of one unit east/north: equal to skimage regionprops (axes, orientation, eccentricity),
  - box_grid_step_vectors: equal to the vectors of the full domain, also for rolled boxes and 1D coordinates,
  - crofton_perimeter (boundary length): disks and rectangles; perimeter_km: regionprops * L for square pixels of side L (also
    rotated), so the definition of the perimeter is the one of area_method 'fixed',
  - analytic ellipses on the 0.1 degree grid at several latitudes (both hemispheres) and orientations; the old conversion fails there,
  - ellipses on the curvilinear 3 km HRRR grid (Lambert conformal, the x direction is up to 23 degrees from east),
  - matchtbpf_func.calc_pf_stats, matchtbradar_func.calc_cc_stats and trackpcp_func.precip_features: area_method 'fixed' (no grid
    steps) bit-identical to the regionprops formulas of the code before the change; with grid steps equal to feature_shape_km.
"""
import numpy as np
import pytest
from skimage.measure import label, regionprops

from pyflextrkr.feature_shape import (
    box_grid_step_vectors,
    crofton_perimeter,
    feature_shape_km,
    perimeter_km,
    regionprops_shape_km,
    shape_stats_km,
)
from pyflextrkr.ft_utilities import compute_grid_area, compute_grid_step_vectors

R = 6371.0  # Earth radius of PyFLEXTRKR [km]


# ---------------------------------------------------------------------------
# Grids and analytic shapes
# ---------------------------------------------------------------------------

def regular_grid(lat0, lon0=0.0, half_width=6.0, step=0.1):
    """
    2D latitude and longitude of a regular grid around (lat0, lon0).

    Args:
        lat0, lon0: float
            Center of the grid [degrees] (lon0 default 0).
        half_width: float, default=6.0
            Half width of the grid in latitude [degrees]; in longitude it is larger by 1 / cos(lat0) (at most 60 degrees).
        step: float, default=0.1
            Grid spacing [degrees].

    Returns:
        lat2d, lon2d: np.ndarray
            2D latitude and longitude [degrees].
    """
    half_lon = min(half_width / max(np.cos(np.deg2rad(lat0)), 0.1), 60.0)
    lat = np.arange(lat0 - half_width, lat0 + half_width + step / 2, step)
    lon = np.arange(lon0 - half_lon, lon0 + half_lon + step / 2, step)
    lon2d, lat2d = np.meshgrid(lon, lat)
    return lat2d, lon2d


def hrrr_position(x, y, dx=3.0):
    """
    Latitude and longitude of fractional grid positions on the HRRR grid: Lambert conformal, tangent at 38.5 N, central
    longitude 97.5 W, first grid point 21.138 N 122.72 W, sphere (same helper as tests/test_movement_speed_latlon.py).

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


def tangent_plane(lat2d, lon2d, lat0, lon0):
    """
    Azimuthal equidistant coordinates (east, north) [km] of every pixel on the plane tangent to the Earth at (lat0, lon0).

    Args:
        lat2d, lon2d: np.ndarray
            Latitude and longitude of the pixels [degrees].
        lat0, lon0: float
            Center of the projection [degrees].

    Returns:
        east, north: np.ndarray
            Coordinates [km]: distance along the great circle from the center, in the direction of the pixel.
    """
    la, dlo, p0 = np.deg2rad(lat2d), np.deg2rad(lon2d - lon0), np.deg2rad(lat0)
    # Angular distance from the center and the scale of the azimuthal equidistant projection
    cos_c = np.clip(np.sin(p0) * np.sin(la) + np.cos(p0) * np.cos(la) * np.cos(dlo), -1, 1)
    c = np.arccos(cos_c)
    k = np.where(c > 1e-12, c / np.where(c > 1e-12, np.sin(c), 1.0), 1.0)
    east = R * k * np.cos(la) * np.sin(dlo)
    north = R * k * (np.cos(p0) * np.sin(la) - np.sin(p0) * np.cos(la) * np.cos(dlo))
    return east, north


def ellipse_mask(east, north, a, b, theta):
    """
    Pixels inside an ellipse of the tangent plane.

    Args:
        east, north: np.ndarray
            Tangent-plane coordinates of the pixels [km] (tangent_plane).
        a, b: float
            Semi-major and semi-minor axis [km].
        theta: float
            Direction of the major axis: angle from north, positive towards east [degrees].

    Returns:
        mask: np.ndarray(bool)
            True inside the ellipse.
    """
    t = np.deg2rad(theta)
    along = east * np.sin(t) + north * np.cos(t)
    across = -east * np.cos(t) + north * np.sin(t)
    return (along / a) ** 2 + (across / b) ** 2 <= 1


def ellipse_perimeter(a, b):
    """Perimeter of an ellipse with semi-axes a and b (Ramanujan's second approximation, exact to 1e-9 here)."""
    h = ((a - b) / (a + b)) ** 2
    return np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))


def angle_difference(a, b):
    """Difference between two axis directions [degrees], modulo 180, in -90 to 90."""
    return (a - b + 90.0) % 180.0 - 90.0


def unit_vectors(shape):
    """Grid-step vectors of one unit east (x) and one unit north (y) at every pixel of a box of this shape."""
    vectors = np.zeros((4,) + tuple(shape))
    vectors[0] = 1.0
    vectors[3] = 1.0
    return vectors


def random_shapes(n=12, seed=3):
    """Some irregular connected masks (largest component of random fields), for comparisons with regionprops."""
    rng = np.random.default_rng(seed)
    masks = []
    # Loop over the shapes: smooth random fields thresholded, the largest connected component kept
    for i in range(n):
        field = rng.random((30 + i, 40 - i))
        field = (field + np.roll(field, 1, 0) + np.roll(field, 1, 1) + np.roll(field, (1, 1), (0, 1))) / 4
        labels = label(field > 0.5, connectivity=2)
        largest = max(regionprops(labels), key=lambda p: p.area)
        masks.append(labels == largest.label)
    return masks


# ---------------------------------------------------------------------------
# Identity with regionprops for square pixels
# ---------------------------------------------------------------------------

def test_unit_grid_steps_equal_regionprops():
    """With grid steps of one unit east/north the axes, orientation and eccentricity are those of regionprops."""
    # Loop over irregular shapes, a single pixel, a line and a square
    masks = random_shapes() + [np.ones((1, 1), bool), np.ones((1, 7), bool), np.ones((7, 1), bool), np.ones((4, 4), bool)]
    for mask in masks:
        rp = regionprops(mask.astype(int))[0]
        stats = feature_shape_km(mask, unit_vectors(mask.shape))
        assert stats["majoraxis"] == pytest.approx(rp.axis_major_length, rel=1e-9, abs=1e-9)
        assert stats["minoraxis"] == pytest.approx(rp.axis_minor_length, rel=1e-9, abs=1e-6)
        assert stats["eccentricity"] == pytest.approx(rp.eccentricity, rel=1e-9, abs=1e-6)
        assert stats["orientation"] == pytest.approx(np.rad2deg(rp.orientation), abs=1e-7)


def test_square_pixels_scale():
    """Square pixels of side L: axes and perimeter scale by L, orientation and eccentricity unchanged."""
    side = 7.3
    # Loop over irregular shapes
    for mask in random_shapes(6):
        unit = feature_shape_km(mask, unit_vectors(mask.shape), perimeter=True)
        scaled = feature_shape_km(mask, side * unit_vectors(mask.shape), perimeter=True)
        for name in ("majoraxis", "minoraxis", "perimeter"):
            assert scaled[name] == pytest.approx(side * unit[name], rel=1e-12)
        for name in ("orientation", "eccentricity"):
            assert scaled[name] == pytest.approx(unit[name], rel=1e-9, abs=1e-9)


def test_rotated_pixels():
    """Square pixels rotated by an angle: the axes do not change, the orientation turns by that angle."""
    rotation = 23.0
    r = np.deg2rad(rotation)
    # Loop over irregular shapes
    for mask in random_shapes(6):
        vectors = np.zeros((4,) + mask.shape)
        # x step towards rotation degrees from east to north... i.e. the grid is turned counter-clockwise on the map
        vectors[0], vectors[1] = np.cos(r), np.sin(r)
        vectors[2], vectors[3] = -np.sin(r), np.cos(r)
        unit = feature_shape_km(mask, unit_vectors(mask.shape), perimeter=True)
        turned = feature_shape_km(mask, vectors, perimeter=True)
        assert turned["majoraxis"] == pytest.approx(unit["majoraxis"], rel=1e-9)
        assert turned["minoraxis"] == pytest.approx(unit["minoraxis"], rel=1e-9, abs=1e-9)
        # the orientation (from north towards east) of the major axis decreases by the rotation (counter-clockwise turn)
        assert angle_difference(turned["orientation"], unit["orientation"] - rotation) == pytest.approx(0, abs=1e-6)
        # Square pixels, only rotated: the perimeter is the one of regionprops
        assert turned["perimeter"] == pytest.approx(unit["perimeter"], rel=1e-9)


def test_missing_vectors():
    """Pixels without grid steps are left out; none at all gives NaN."""
    mask = np.ones((5, 9), bool)
    vectors = unit_vectors(mask.shape)
    vectors[:, :, 0] = np.nan
    stats = feature_shape_km(mask, vectors)
    expected = regionprops(np.ones((5, 8), int))[0]
    assert stats["majoraxis"] == pytest.approx(expected.axis_major_length)
    empty = shape_stats_km(np.array([0, 1]), np.array([0, 0]), np.full((4, 2), np.nan))
    assert all(np.isnan(v) for v in empty.values())


# ---------------------------------------------------------------------------
# Perimeter
# ---------------------------------------------------------------------------

def test_perimeter_square_pixels_is_regionprops():
    """Square pixels of side L, also rotated: perimeter_km = regionprops perimeter * L (the definition of 'fixed')."""
    # Loop over irregular shapes and two pixel sizes / rotations
    for mask in random_shapes(8):
        rp = regionprops(mask.astype(int))[0]
        for side, rotation in ((10.0, 0.0), (3.0, 31.0)):
            r = np.deg2rad(rotation)
            vectors = np.zeros((4,) + mask.shape)
            vectors[0], vectors[1], vectors[2], vectors[3] = side * np.cos(r), side * np.sin(r), -side * np.sin(r), side * np.cos(r)
            assert perimeter_km(mask, vectors) == pytest.approx(rp.perimeter * side, rel=1e-9)
            assert perimeter_km(mask, vectors, perimeter_pixels=rp.perimeter) == pytest.approx(rp.perimeter * side, rel=1e-9)
    # A single pixel has no regionprops perimeter, an empty mask none at all
    assert perimeter_km(np.ones((1, 1), bool), unit_vectors((1, 1))) == 0
    assert np.isnan(perimeter_km(np.zeros((3, 3), bool), unit_vectors((3, 3))))


@pytest.mark.parametrize("radius", [5, 12, 40])
def test_crofton_circle(radius):
    """Digital disks on square pixels: perimeter of the disk with the same area (2 pi sqrt(npixels / pi)) within 3 % (5 % for r = 5)."""
    y, x = np.mgrid[-radius - 2:radius + 3, -radius - 2:radius + 3]
    mask = x ** 2 + y ** 2 <= radius ** 2
    expected = 2 * np.pi * np.sqrt(np.count_nonzero(mask) / np.pi)
    assert crofton_perimeter(mask, unit_vectors(mask.shape)) == pytest.approx(expected, rel=0.05 if radius < 10 else 0.03)


def test_crofton_rectangle_on_stretched_pixels():
    """An axis-parallel rectangle of pixels 2 x 1 km: the perimeter is the one in km, whatever the stretch direction."""
    mask = np.zeros((40, 60), bool)
    mask[5:25, 10:50] = True  # 20 rows x 40 columns
    vectors = np.zeros((4,) + mask.shape)
    vectors[0], vectors[3] = 2.0, 1.0  # x step 2 km east, y step 1 km north
    expected = 2 * (40 * 2.0 + 20 * 1.0)
    # (straight edges are the worst case of the Crofton formula with a few directions: -5 % here)
    assert crofton_perimeter(mask, vectors) == pytest.approx(expected, rel=0.06)
    assert crofton_perimeter(np.zeros((3, 3), bool), unit_vectors((3, 3))) == 0


# ---------------------------------------------------------------------------
# Grid-step vectors of a box
# ---------------------------------------------------------------------------

def test_box_vectors_equal_full_domain():
    """Vectors of a box equal those of the full domain (centered differences inside the domain); 1D coordinates as well."""
    lat2d, lon2d = regular_grid(45.0, half_width=3.0)
    full = compute_grid_step_vectors(lat2d, lon2d)
    # Loop over boxes inside the domain, at its edges, and one pixel wide
    for ymin, ymax, xmin, xmax in [(10, 20, 30, 45), (0, 5, 0, 7), (55, 61, 80, lat2d.shape[1]), (12, 13, 40, 41)]:
        box = box_grid_step_vectors(lat2d, lon2d, ymin, ymax, xmin, xmax)
        np.testing.assert_allclose(box, full[:, ymin:ymax, xmin:xmax], rtol=1e-9)
        box_1d = box_grid_step_vectors(lat2d[:, 0], lon2d[0], ymin, ymax, xmin, xmax)
        np.testing.assert_allclose(box_1d, box, rtol=1e-12)


def test_box_vectors_rolled_domain():
    """A box of the domain rolled across the date line (as matchtbpf_func does) has the vectors of the rolled pixels."""
    lat = np.arange(-30, 30.01, 0.5)
    lon = np.arange(-179.75, 180, 0.5)
    lon2d, lat2d = np.meshgrid(lon, lat)
    shift_x = 40
    rolled_lat, rolled_lon = np.roll(lat2d, shift_x, axis=1), np.roll(lon2d, shift_x, axis=1)
    # Box that covers the date line in the rolled domain
    ymin, ymax, xmin, xmax = 20, 40, 25, 60
    box = box_grid_step_vectors(lat2d, lon2d, ymin, ymax, xmin, xmax, shift_x=shift_x)
    expected = compute_grid_step_vectors(rolled_lat, rolled_lon)[:, ymin:ymax, xmin:xmax]
    np.testing.assert_allclose(box, expected, rtol=1e-9, atol=1e-9)
    # Regular grid: x_east = R cos(lat) dlon, y_north = R dlat
    np.testing.assert_allclose(box[0], R * np.cos(np.deg2rad(rolled_lat[ymin:ymax, xmin:xmax])) * np.deg2rad(0.5), rtol=1e-4)
    np.testing.assert_allclose(box[3], R * np.deg2rad(0.5), rtol=1e-4)


# ---------------------------------------------------------------------------
# Analytic ellipses on the 0.1 degree global grid
# ---------------------------------------------------------------------------

ELLIPSES = [(150.0, 60.0), (300.0, 100.0), (80.0, 80.0), (40.0, 20.0)]   # semi-axes [km]
LATITUDES = [0.0, 15.0, -30.0, 45.0, 50.0, -55.0, 60.0]
ORIENTATIONS = [0.0, 30.0, 45.0, 90.0, 135.0]                               # major axis from north towards east [degrees]


@pytest.mark.parametrize("lat0", LATITUDES)
def test_ellipses_regular_grid(lat0):
    """Ellipses of 40 to 600 km on the 0.1 degree grid: axes, orientation and perimeter in km at every latitude."""
    lat2d, lon2d = regular_grid(lat0)
    east, north = tangent_plane(lat2d, lon2d, lat0, 0.0)
    vectors = box_grid_step_vectors(lat2d, lon2d, 0, lat2d.shape[0], 0, lat2d.shape[1])
    # Old conversion: one length, sqrt(mean pixel area) of the 60S-60N 0.1 degree domain (10.11 km; the mean of sqrt(area) is 10.07 km)
    lat_domain = np.arange(-59.95, 60, 0.1)
    old_length = np.sqrt(np.mean(compute_grid_area(lat_domain, np.arange(-179.95, 180, 0.1))))
    assert old_length == pytest.approx(10.11, abs=0.01)
    # Loop over ellipse sizes and orientations
    for a, b in ELLIPSES:
        small = a < 50
        for theta in ORIENTATIONS:
            mask = ellipse_mask(east, north, a, b, theta)
            stats = feature_shape_km(mask, vectors, perimeter=True)
            # Axes within 2 / 3.5 % (rasterization; 12 / 16 % for the 80 x 40 km ellipse, about 8 x 4 pixels)
            assert stats["majoraxis"] == pytest.approx(2 * a, rel=0.12 if small else 0.02)
            assert stats["minoraxis"] == pytest.approx(2 * b, rel=0.16 if small else 0.035)
            # Orientation from north towards east within 1.5 degrees (7 for the small one), when the ellipse has one
            if a > b:
                assert abs(angle_difference(stats["orientation"], theta)) < (7.0 if small else 1.5)
            # Perimeter (definition of regionprops) within -2 to +5 % of the exact one (-22 to -3 % for the small one:
            # regionprops measures through the centers of the boundary pixels)
            ratio = stats["perimeter"] / ellipse_perimeter(a, b)
            assert (0.75 < ratio < 1.0) if small else (0.98 < ratio < 1.05)
            # Eccentricity of the ellipse (not for the circle: it is very sensitive near 0)
            if not small and a > b:
                assert stats["eccentricity"] == pytest.approx(np.sqrt(1 - (b / a) ** 2), abs=0.03)


def test_old_conversion_bias_regular_grid():
    """The old conversion (regionprops * 10.07 km) is 41 % too long along x and 9 % too short along y at 50 N."""
    lat0 = 50.0
    lat2d, lon2d = regular_grid(lat0)
    east, north = tangent_plane(lat2d, lon2d, lat0, 0.0)
    vectors = box_grid_step_vectors(lat2d, lon2d, 0, lat2d.shape[0], 0, lat2d.shape[1])
    old_length = 10.07
    # Expected factor of the old conversion: 10.07 / (R cos(lat) dlon) along x and 10.07 / (R dlat) along y
    step = R * np.deg2rad(0.1)
    for theta, expected in ((90.0, old_length / (step * np.cos(np.deg2rad(lat0)))), (0.0, old_length / step)):
        mask = ellipse_mask(east, north, 300.0, 100.0, theta)
        old = regionprops(mask.astype(int))[0].axis_major_length * old_length
        new = feature_shape_km(mask, vectors)["majoraxis"]
        assert old / 600.0 == pytest.approx(expected, rel=0.02)
        assert new / 600.0 == pytest.approx(1.0, rel=0.02)
    assert old_length / (step * np.cos(np.deg2rad(lat0))) == pytest.approx(1.41, abs=0.01)
    assert old_length / step == pytest.approx(0.906, abs=0.001)


def test_ellipse_across_date_line():
    """An ellipse centered on the date line, measured in a rolled box (matchtbpf_func): same as one at longitude 0."""
    lat = np.arange(-60 + 0.05, 60, 0.1)
    lon = np.arange(-180 + 0.05, 180, 0.1)
    lon2d, lat2d = np.meshgrid(lon, lat)
    lat0 = 40.0
    # Ellipse at the date line, and the same at longitude 0 for reference
    mask_dl = ellipse_mask(*tangent_plane(lat2d, lon2d, lat0, 180.0), 200.0, 80.0, 60.0)
    mask_0 = ellipse_mask(*tangent_plane(lat2d, lon2d, lat0, 0.0), 200.0, 80.0, 60.0)
    # Roll the domain so the ellipse is in one piece, then take its bounding box (as matchtbpf_func)
    shift_x = lon.size // 2
    rolled = np.roll(mask_dl, shift_x, axis=1)
    rows, cols = np.nonzero(rolled)
    ymin, ymax, xmin, xmax = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    vectors = box_grid_step_vectors(lat2d, lon2d, ymin, ymax, xmin, xmax, shift_x=shift_x)
    stats_dl = feature_shape_km(rolled[ymin:ymax, xmin:xmax], vectors, perimeter=True)
    rows0, cols0 = np.nonzero(mask_0)
    box0 = (rows0.min(), rows0.max() + 1, cols0.min(), cols0.max() + 1)
    stats_0 = feature_shape_km(mask_0[box0[0]:box0[1], box0[2]:box0[3]], box_grid_step_vectors(lat2d, lon2d, *box0), perimeter=True)
    for name in ("majoraxis", "minoraxis", "orientation", "perimeter"):
        assert stats_dl[name] == pytest.approx(stats_0[name], rel=0.01, abs=0.5)
    assert stats_dl["majoraxis"] == pytest.approx(400.0, rel=0.02)


# ---------------------------------------------------------------------------
# Curvilinear grid: HRRR (Lambert conformal, 3 km)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x0, y0", [(100, 100), (1700, 100), (900, 530), (100, 1000), (1700, 1000)])
def test_ellipses_hrrr_grid(x0, y0):
    """Ellipses on the HRRR grid (corners: the x direction is up to 23 degrees from east): axes, orientation from north, perimeter."""
    # Part of the HRRR grid around (x0, y0)
    xx, yy = np.meshgrid(np.arange(x0 - 60, x0 + 61), np.arange(y0 - 60, y0 + 61))
    lat2d, lon2d = hrrr_position(xx.astype(float), yy.astype(float))
    lat_c, lon_c = hrrr_position(float(x0), float(y0))
    east, north = tangent_plane(lat2d, lon2d, lat_c, lon_c)
    vectors = box_grid_step_vectors(lat2d, lon2d, 0, lat2d.shape[0], 0, lat2d.shape[1])
    # The grid is rotated: the x step points away from east by the convergence of the meridians
    rotation = np.rad2deg(np.arctan2(vectors[1, 60, 60], vectors[0, 60, 60]))
    if x0 in (100, 1700):
        assert abs(rotation) > 10
    # Loop over orientations of a 120 x 50 km ellipse (40 x 17 pixels)
    for theta in ORIENTATIONS:
        mask = ellipse_mask(east, north, 60.0, 25.0, theta)
        stats = feature_shape_km(mask, vectors, perimeter=True)
        assert stats["majoraxis"] == pytest.approx(120.0, rel=0.02)
        assert stats["minoraxis"] == pytest.approx(50.0, rel=0.03)
        assert abs(angle_difference(stats["orientation"], theta)) < 1.0
        assert 1.0 < stats["perimeter"] / ellipse_perimeter(60.0, 25.0) < 1.045
        # The pixel orientation of regionprops is off by the rotation of the grid
        rp = regionprops(mask.astype(int))[0]
        if x0 in (100, 1700) and theta in (0.0, 30.0):
            assert abs(angle_difference(np.rad2deg(rp.orientation), theta)) > 8


def test_regionprops_shape_km_full_domain_labels():
    """regionprops_shape_km (trackstats_func, regionprops_func): a labeled full-domain image gives the values of each feature's box."""
    lat2d, lon2d = regular_grid(52.0, half_width=4.0)
    labels = np.zeros(lat2d.shape, dtype=int)
    # Two ellipses with different orientations
    for k, (lon_c, theta) in enumerate(((-3.0, 20.0), (3.0, 110.0)), start=1):
        east, north = tangent_plane(lat2d, lon2d, 52.0, lon_c)
        labels[ellipse_mask(east, north, 120.0, 40.0, theta)] = k
    # Loop over the regions of the label image
    for region, theta in zip(regionprops(labels), (20.0, 110.0)):
        stats = regionprops_shape_km(region, lat2d, lon2d)
        assert stats["majoraxis"] == pytest.approx(240.0, rel=0.02)
        assert stats["minoraxis"] == pytest.approx(80.0, rel=0.03)
        assert abs(angle_difference(stats["orientation"], theta)) < 1.5


# ---------------------------------------------------------------------------
# The functions of the workflows: fixed pixel size unchanged, lat/lon in km
# ---------------------------------------------------------------------------

def _pf_inputs(lat0=50.0):
    """Rain-rate box with three PFs on a 0.1 degree grid near lat0, as calc_pf_stats receives them."""
    lat2d, lon2d = regular_grid(lat0, half_width=3.0)
    east, north = tangent_plane(lat2d, lon2d, lat0, 0.0)
    rain = np.zeros(lat2d.shape)
    labelmap = np.zeros(lat2d.shape, dtype=int)
    # Three elliptical PFs (largest first) with a rain-rate maximum in the middle
    for k, (dx, a, b, theta) in enumerate(((0.0, 150.0, 50.0, 70.0), (-250.0, 80.0, 40.0, 10.0), (250.0, 50.0, 30.0, 135.0)), start=1):
        mask = ellipse_mask(east - dx, north, a, b, theta)
        labelmap[mask] = k
        rain[mask] = 5.0 + 20.0 * np.exp(-((east[mask] - dx) ** 2 + north[mask] ** 2) / a ** 2)
    npix = np.array([np.count_nonzero(labelmap == k) for k in (1, 2, 3)])
    return lat2d, lon2d, rain, labelmap, npix


def _old_shape(mask, pixel_length):
    """Shape statistics of the code before the change: regionprops in pixels times one pixel length."""
    rp = regionprops(mask.astype(int))[0]
    return {
        "majoraxis": rp.axis_major_length * pixel_length,
        "minoraxis": rp.axis_minor_length * pixel_length,
        "orientation": rp.orientation * (180 / np.pi),
        "eccentricity": rp.eccentricity,
        "perimeter": rp.perimeter * pixel_length,
    }


@pytest.mark.parametrize("module_name", ["matchtbpf_func", "matchtbradar_func"])
def test_calc_pf_stats_fixed_and_latlon(module_name):
    """calc_pf_stats: without grid steps bit-identical to regionprops * pixel length; with grid steps = feature_shape_km."""
    import importlib
    module = importlib.import_module(f"pyflextrkr.{module_name}")
    lat2d, lon2d, rain, labelmap, npix = _pf_inputs()
    ny, nx = rain.shape
    common = dict(fillval=-9999, fillval_f=np.nan, heavy_rainrate_thresh=10.0, lat=lat2d, lon=lon2d, minx=0, miny=0,
                  nmaxpf=3, numpf=3, pf_npix=npix, pfnumberlabelmap=labelmap, pixel_radius=10.0, subdimx=nx, subdimy=ny,
                  sub_rainrate_map=rain)
    extra = {}
    if module_name == "matchtbradar_func":
        # The radar version also takes the SL3D and echo-top maps
        extra = {name: np.zeros_like(rain) for name in ("sub_sl3d_map", "sub_echotop10_map", "sub_echotop20_map",
                                                         "sub_echotop30_map", "sub_echotop40_map", "sub_echotop45_map",
                                                         "sub_echotop50_map")}
    vectors = box_grid_step_vectors(lat2d, lon2d, 0, ny, 0, nx)
    # Loop over the two modes: fixed pixel size (old formulas) and lat/lon grid steps
    for mode in ("fixed", "latlon"):
        kwargs = dict(mean_pixelength=10.0) if mode == "fixed" else dict(mean_pixelength=None, sub_grid_step=vectors,
                                                                            sub_pixel_area=compute_grid_area(lat2d, lon2d))
        out = module.calc_pf_stats(**common, **extra, xdim=nx, ydim=ny, **kwargs)
        for k in (1, 2, 3):
            mask = labelmap == k
            expected = _old_shape(mask, 10.0) if mode == "fixed" else feature_shape_km(mask, vectors, perimeter=True)
            for name in ("majoraxis", "minoraxis", "orientation", "eccentricity", "perimeter"):
                if mode == "fixed":
                    assert out[f"pf{name}"][k - 1] == expected[name]
                else:
                    assert out[f"pf{name}"][k - 1] == pytest.approx(expected[name], rel=1e-12)
            assert out["pfaspectratio"][k - 1] == pytest.approx(expected["majoraxis"] / expected["minoraxis"], rel=1e-12)


def test_calc_cc_stats_fixed_and_latlon():
    """matchtbradar_func.calc_cc_stats (convective cores): fixed bit-identical, lat/lon = feature_shape_km."""
    from pyflextrkr.matchtbradar_func import calc_cc_stats
    lat2d, lon2d, rain, labelmap, npix = _pf_inputs(lat0=-45.0)
    ny, nx = rain.shape
    vectors = box_grid_step_vectors(lat2d, lon2d, 0, ny, 0, nx)
    maps = [rain] + [np.zeros_like(rain)] * 6
    # Loop over the two modes
    for mode in ("fixed", "latlon"):
        kwargs = dict(mean_pixelength=10.0) if mode == "fixed" else dict(sub_grid_step=vectors,
                                                                            sub_pixel_area=compute_grid_area(lat2d, lon2d))
        out = calc_cc_stats(-9999, np.nan, lat2d, lon2d, 0, 0, 3, 3, npix, labelmap, 10.0, nx, ny, *maps,
                            xdim=nx, ydim=ny, **kwargs)
        for k in (1, 2, 3):
            mask = labelmap == k
            expected = _old_shape(mask, 10.0) if mode == "fixed" else feature_shape_km(mask, vectors, perimeter=True)
            for name in ("majoraxis", "minoraxis", "orientation", "eccentricity", "perimeter"):
                if mode == "fixed":
                    assert out[f"cc{name}"][k - 1] == expected[name]
                else:
                    assert out[f"cc{name}"][k - 1] == pytest.approx(expected[name], rel=1e-12)


def test_precip_features_fixed_and_latlon():
    """trackpcp_func.precip_features: shape_km False bit-identical to regionprops * pixel length, True = feature_shape_km."""
    from pyflextrkr.trackpcp_func import precip_features
    lat2d, lon2d, rain, labelmap, npix = _pf_inputs(lat0=35.0)
    ny, nx = rain.shape
    # The patch is a sub-box of the grid (origin y0, x0)
    y0, x0 = 3, 5
    patch = (slice(y0, ny - 2), slice(x0, nx - 4))
    swath = labelmap[patch] > 0
    conv = np.zeros_like(swath)
    area = compute_grid_area(lat2d, lon2d)
    vectors = box_grid_step_vectors(lat2d, lon2d, y0, ny - 2, x0, nx - 4)
    # Loop over the two modes
    for shape_km in (False, True):
        out = precip_features(rain[patch], swath, conv, y0, x0, lon2d, lat2d, area if shape_km else 100.0, 10.0, 2.0, 10.0, 3, 1,
                              shape_km=shape_km)
        for k in (1, 2, 3):
            mask = labelmap[patch] == k
            expected = feature_shape_km(mask, vectors, perimeter=True) if shape_km else _old_shape(mask, 10.0)
            for name in ("majoraxis", "minoraxis", "orientation", "eccentricity", "perimeter"):
                assert out[f"pf_{name}"][k - 1] == np.float32(expected[name])
