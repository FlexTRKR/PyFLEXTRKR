"""
Shape statistics of features in km on grids with a latitude and longitude at every pixel (area_method: 'latlon').

skimage.measure.regionprops measures the shape of a feature in pixel units: the major and minor axis lengths are
4 * sqrt(eigenvalues) of the second moments (inertia tensor) of the pixel positions, the perimeter is a weighted count
of boundary pixels. On a grid with square pixels of side pixel_radius these are converted to km with one factor.
On a lat/lon grid one grid step in x is R * dlon * cos(lat) and one step in y is R * dlat, so one factor cannot be
right in both directions (and on curvilinear grids, such as HRRR, the x direction is not even due east).

This module measures the same quantities in km with the local grid steps:
    - every pixel of the feature is placed on the local east/north plane in km: its offset from the centroid of the
      feature in grid steps (dx, dy) times the grid-step vectors of that pixel (ft_utilities.compute_grid_step_vectors):
          east = dx * x_east + dy * y_east,   north = dx * x_north + dy * y_north
      On a regular lat/lon grid this is east = R cos(lat) (lon - lon_c), north = R (lat - lat_c): the sinusoidal
      projection centered on the feature, which keeps distances along the parallels and meridians.
    - the major/minor axes, orientation and eccentricity follow from the second moments of these positions with the
      formulas of skimage (4 * sqrt(eigenvalue), ...): with grid steps of one unit east and north the results equal
      the ones of regionprops.
    - the perimeter keeps the definition of regionprops (in pixel units) and is converted with the mean km per pixel unit
      along the boundary of the feature: the ratio of the Cauchy-Crofton boundary lengths (8 lattice directions) with the
      local grid steps and with unit steps (perimeter_km). With square pixels this is exactly regionprops * pixel length.
The orientation is the angle between north and the major axis, positive towards the east, from -90 to 90 degrees.
On a regular grid with latitude increasing along y this is the convention of regionprops (angle from the y axis).

Runs with area_method: 'fixed' do not use this module and are unchanged.
"""
import numpy as np
from math import atan2, pi
from skimage.measure import regionprops
from pyflextrkr.ft_utilities import compute_grid_step_vectors

# Names of the shape statistics returned by shape_stats_km
SHAPE_NAMES = ("majoraxis", "minoraxis", "orientation", "eccentricity")

# Lattice directions (dx, dy) in grid steps of the Crofton perimeter (perimeter_km)
CROFTON_STEPS = ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2))


def box_grid_step_vectors(lat, lon, ymin, ymax, xmin, xmax, shift_y=0, shift_x=0):
    """
    Grid-step vectors of the pixels of a box of the domain, computed on the box and a margin of one pixel.

    The box is [ymin:ymax, xmin:xmax] of the domain rolled by (shift_y, shift_x) with the np.roll convention
    (rolled[i, j] = domain[(i - shift_y) % ny, (j - shift_x) % nx]), as matchtbpf_func does for features that cross a
    periodic boundary; with no shift it is a plain box of the domain. The margin (where the rolled domain has one) makes
    the differences at the edges of the box centered and gives a grid step to boxes one pixel wide.

    Args:
        lat: np.ndarray
            Latitude of the domain [degrees], 2D (ny, nx), or 1D (ny) for a regular grid.
        lon: np.ndarray
            Longitude of the domain [degrees], 2D (ny, nx), or 1D (nx) for a regular grid. Any convention.
        ymin, ymax: int
            First and last + 1 row of the box (in the rolled domain).
        xmin, xmax: int
            First and last + 1 column of the box (in the rolled domain).
        shift_y: int, default=0
            Roll of the domain along y (rows).
        shift_x: int, default=0
            Roll of the domain along x (columns).

    Returns:
        vectors: np.ndarray
            Array (4, ymax - ymin, xmax - xmin) in km per grid step: x_east, x_north, y_east, y_north
            (see ft_utilities.compute_grid_step_vectors). NaN where the latitude/longitude are missing.
    """
    # Size of the domain
    if np.ndim(lat) == 1:
        ny, nx = len(lat), len(lon)
    else:
        ny, nx = np.shape(lat)

    # Box with a margin of one pixel, kept inside the (rolled) domain
    y0, y1 = max(ymin - 1, 0), min(ymax + 1, ny)
    x0, x1 = max(xmin - 1, 0), min(xmax + 1, nx)

    # Rows and columns of the box in the domain (undo the roll)
    rows = (np.arange(y0, y1) - shift_y) % ny
    cols = (np.arange(x0, x1) - shift_x) % nx

    def _sub_latlon(r_idx, c_idx):
        """
        Latitude and longitude [degrees, float64] of the rows r_idx and columns c_idx of the grid (1-D axes are expanded).

        Args:
            r_idx: numpy array of int
                Row indices.
            c_idx: numpy array of int
                Column indices.

        Returns:
            lat_b, lon_b: numpy arrays [len(r_idx), len(c_idx)] of float64
        """
        if np.ndim(lat) == 1:
            lon_b, lat_b = np.meshgrid(np.asarray(lon)[c_idx].astype(np.float64), np.asarray(lat)[r_idx].astype(np.float64))
            return lat_b, lon_b
        return np.asarray(lat)[np.ix_(r_idx, c_idx)].astype(np.float64), np.asarray(lon)[np.ix_(r_idx, c_idx)].astype(np.float64)

    def _contiguous_runs(indices):
        """
        The runs of consecutive values of an index array (a box that wraps around the domain has two).

        Args:
            indices: numpy array of int
                Row or column indices of the box, in order.

        Returns:
            runs: list of (start, end, first, last + 1)
                Positions [start, end) in indices and the index range [first, last + 1) of each run.
        """
        breaks = np.flatnonzero(np.diff(indices) != 1) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(indices)]))
        return [(int(s), int(e), int(indices[s]), int(indices[e - 1]) + 1) for s, e in zip(starts, ends)]

    # Check for wrap seams (indices jumping from n-1 to 0). A global 360-deg x-seam is genuinely continuous on the
    # sphere, whereas a regional x-seam or any y-seam introduces a large coordinate jump that corrupts np.gradient.
    row_breaks = np.flatnonzero(np.diff(rows) != 1)
    col_breaks = np.flatnonzero(np.diff(cols) != 1)
    split_x = False
    if col_breaks.size > 0:
        # Test whether columns nx-1 and 0 are adjacent on the sphere (e.g. global 360-degree longitude grid)
        lat_seam, lon_seam = _sub_latlon(rows, cols)
        j = int(col_breaks[0])
        dlon_seam = np.abs(((lon_seam[:, j + 1] - lon_seam[:, j] + 180.0) % 360.0) - 180.0)
        dlat_seam = np.abs(lat_seam[:, j + 1] - lat_seam[:, j])
        interior_cols = np.arange(max(0, cols[j] - 1), min(nx, cols[j] + 1))
        if interior_cols.size >= 2:
            lat_int, lon_int = _sub_latlon(rows, interior_cols)
            dlon_int = np.nanmedian(np.abs(((lon_int[:, 1] - lon_int[:, 0] + 180.0) % 360.0) - 180.0))
            dlat_int = np.nanmedian(np.abs(lat_int[:, 1] - lat_int[:, 0]))
            step_int = max(np.hypot(dlon_int, dlat_int), 1e-6)
            step_seam = np.nanmedian(np.hypot(dlon_seam, dlat_seam))
            split_x = not np.isfinite(step_seam) or step_seam > 2.5 * step_int
        else:
            split_x = True

    if row_breaks.size == 0 and not split_x:
        # No non-spherical seam inside the box (common case, including global 360-deg date line)
        lat_box, lon_box = _sub_latlon(rows, cols)
        vectors = compute_grid_step_vectors(lat_box, lon_box)
        return vectors[:, ymin - y0:ymax - y0, xmin - x0:xmax - x0]

    # Split along non-spherical wrap seam(s) into contiguous domain segments with 1-pixel margins inside [0, n)
    row_runs = _contiguous_runs(rows) if row_breaks.size > 0 else [(0, len(rows), int(rows[0]), int(rows[-1]) + 1)]
    col_runs = _contiguous_runs(cols) if split_x else [(0, len(cols), None, None)]
    vectors = np.full((4, len(rows), len(cols)), np.nan, dtype=np.float64)
    for rs, re, r_lo, r_hi in row_runs:
        r0, r1 = max(r_lo - 1, 0), min(r_hi + 1, ny)
        r_idx = np.arange(r0, r1)
        for cs, ce, c_lo, c_hi in col_runs:
            if split_x:
                c0, c1 = max(c_lo - 1, 0), min(c_hi + 1, nx)
                c_idx = np.arange(c0, c1)
                lat_seg, lon_seg = _sub_latlon(r_idx, c_idx)
                v_seg = compute_grid_step_vectors(lat_seg, lon_seg)
                vectors[:, rs:re, cs:ce] = v_seg[:, r_lo - r0:r_hi - r0, c_lo - c0:c_hi - c0]
            else:
                lat_seg, lon_seg = _sub_latlon(r_idx, cols)
                v_seg = compute_grid_step_vectors(lat_seg, lon_seg)
                vectors[:, rs:re, :] = v_seg[:, r_lo - r0:r_hi - r0, :]
    return vectors[:, ymin - y0:ymax - y0, xmin - x0:xmax - x0]


def shape_stats_km(rows, cols, vectors):
    """
    Major/minor axis lengths, orientation and eccentricity of a feature in km, from the local grid steps.

    The formulas are those of skimage.measure.regionprops (2D), applied to the positions of the pixels on the local
    east/north plane in km instead of their row/column indices (see the module docstring).

    Args:
        rows: np.ndarray
            Row (y) indices of the pixels of the feature (1D, any origin: only differences are used).
        cols: np.ndarray
            Column (x) indices of the pixels of the feature (1D, same length as rows).
        vectors: np.ndarray
            Grid-step vectors at the pixels of the feature, array (4, npixels) [km per grid step]:
            x_east, x_north, y_east, y_north. Pixels with a missing (non-finite) vector are left out.

    Returns:
        stats: dict
            majoraxis: float, major axis length [km] (4 * sqrt of the largest eigenvalue).
            minoraxis: float, minor axis length [km] (4 * sqrt of the smallest eigenvalue, >= 0).
            orientation: float, angle between north and the major axis [degrees], positive towards the east, -90 to 90.
            eccentricity: float, sqrt(1 - smallest / largest eigenvalue), 0 for a single pixel.
            All NaN if no pixel has a valid vector.
    """
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)

    # Leave out the pixels without a grid step (missing latitude/longitude)
    valid = np.isfinite(vectors).all(axis=0)
    if not valid.any():
        return {name: np.nan for name in SHAPE_NAMES}
    rows, cols, vectors = rows[valid], cols[valid], vectors[:, valid]

    # Offset of every pixel from the centroid of the feature, in grid steps
    dy = rows - rows.mean()
    dx = cols - cols.mean()

    # Position of every pixel on the local east/north plane [km], with the grid steps of that pixel
    east = dx * vectors[0] + dy * vectors[2]
    north = dx * vectors[1] + dy * vectors[3]
    east -= east.mean()
    north -= north.mean()

    # Second moments (normalized by the number of pixels, as the central moments / mu00 of regionprops)
    var_east = np.mean(east * east)
    var_north = np.mean(north * north)
    cov = np.mean(east * north)

    # Eigenvalues of the inertia tensor [[var_east, -cov], [-cov, var_north]] (regionprops: rows -> north, cols -> east)
    half_trace = 0.5 * (var_east + var_north)
    radius = np.hypot(0.5 * (var_north - var_east), cov)
    l1 = max(half_trace + radius, 0.0)
    l2 = max(half_trace - radius, 0.0)

    # Orientation with the formula of regionprops: a = var_east, b = -cov, c = var_north
    a, b, c = var_east, -cov, var_north
    if a - c == 0:
        orientation = pi / 4.0 if b < 0 else -pi / 4.0
    else:
        orientation = 0.5 * atan2(-2 * b, c - a)

    return {
        "majoraxis": 4.0 * np.sqrt(l1),
        "minoraxis": 4.0 * np.sqrt(l2),
        "orientation": orientation * (180.0 / pi),
        "eccentricity": 0.0 if l1 == 0 else np.sqrt(1.0 - l2 / l1),
    }


def crofton_perimeter(mask, vectors):
    """
    Length of the boundary of a feature in km from the local grid steps: Cauchy-Crofton formula on 8 lattice directions.

    The Crofton formula gives the length of a curve from the number of times it is crossed by straight lines:
    L = 1/2 * integral over the line direction theta (0 to pi) and the line position p of the number of crossings.
    It is discretized with the lines of pixel centers along the lattice directions (dx, dy) = (1, 0), (0, 1), (1, 1),
    (1, -1), (2, 1), (1, 2), (2, -1), (1, -2) (in grid steps). For each direction, every pair of pixels (i, i + (dx, dy))
    with one pixel inside and one outside the feature is one crossing. Its weight is the distance between neighbouring
    lines of that direction (pixel area / length of the step, in km) times half the angle of the directions covered by it
    (half the angle between the two neighbouring directions in km), with the grid steps of the pixel inside the feature.
    Because the weights use the directions and lengths in km, the result does not depend on the shape of the pixels
    (stretched or rotated on lat/lon and curvilinear grids). On analytic ellipses of 40 to 600 km at 0 to 60 degrees
    latitude on a 0.1 degree grid it is within -5 to +3 % (-11 % for 80 x 40 km, i.e. 8 x 4 pixels) of the exact length.
    It measures the boundary halfway between the pixel centers inside and outside the feature, so it is longer than the
    perimeter of regionprops (through the centers of the boundary pixels) for small features; perimeter_km uses it only
    as a ratio.

    Args:
        mask: np.ndarray
            2D array, True (non-zero) for the pixels of the feature (a box around it).
        vectors: np.ndarray
            Grid-step vectors of the pixels of the box, array (4, ny, nx) [km per grid step]:
            x_east, x_north, y_east, y_north.

    Returns:
        perimeter: float
            Perimeter of the feature [km]. 0 if the mask is empty.
    """
    # Border of two pixels (the longest step), outside the feature; the grid steps are repeated there (never used, as
    # the weight of a crossing is the one of the pixel inside the feature)
    pad = 2
    inside = np.pad(np.asarray(mask) != 0, pad)
    x_east, x_north, y_east, y_north = np.pad(np.asarray(vectors, dtype=np.float64), ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    ny, nx = inside.shape

    # Displacement in km (east, north) of each lattice direction at every pixel, and the area of the pixel
    east = [dx * x_east + dy * y_east for dx, dy in CROFTON_STEPS]
    north = [dx * x_north + dy * y_north for dx, dy in CROFTON_STEPS]
    pixel_area = np.abs(x_east * y_north - x_north * y_east)

    # Angle of each direction (0 to pi) and half the angle between its two neighbouring directions (angular weight)
    angle = np.stack([np.mod(np.arctan2(n, e), np.pi) for e, n in zip(east, north)])
    order = np.argsort(angle, axis=0)
    sorted_angle = np.take_along_axis(angle, order, axis=0)
    next_angle = np.roll(sorted_angle, -1, axis=0)
    next_angle[-1] += np.pi
    previous_angle = np.roll(sorted_angle, 1, axis=0)
    previous_angle[0] -= np.pi
    half_span = np.empty_like(sorted_angle)
    np.put_along_axis(half_span, order, 0.5 * (next_angle - previous_angle), axis=0)

    total = 0.0
    # Loop over the lattice directions: crossings between pixel (y, x) and pixel (y + dy, x + dx)
    for k, (dx, dy) in enumerate(CROFTON_STEPS):
        # Weight of one crossing at every pixel: 1/2 * angular weight * distance between neighbouring lines [km]
        weight = 0.5 * half_span[k] * pixel_area / np.hypot(east[k], north[k])

        # The two pixels of every pair (first and second pixel) as two shifted views of the arrays
        rows_a = slice(max(0, -dy), ny - max(0, dy))
        rows_b = slice(max(0, dy), ny - max(0, -dy))
        cols_a = slice(max(0, -dx), nx - max(0, dx))
        cols_b = slice(max(0, dx), nx - max(0, -dx))
        in_a, in_b = inside[rows_a, cols_a], inside[rows_b, cols_b]

        # Crossings: one pixel of the pair inside the feature, the other outside; weight of the pixel inside
        crossing = in_a != in_b
        weight_inside = np.where(in_a, weight[rows_a, cols_a], weight[rows_b, cols_b])
        total += np.nansum(weight_inside[crossing])
    return total


def perimeter_km(mask, vectors, perimeter_pixels=None):
    """
    Perimeter of a feature in km with the definition of regionprops, converted with the local grid steps.

    perimeter_km = perimeter of regionprops [pixel units] * crofton_perimeter(mask, vectors) / crofton_perimeter(mask, unit
    steps): the perimeter of regionprops times the mean km per pixel unit along the boundary, with the direction of each part
    of the boundary. With square pixels of side L (also rotated) the factor is L, so the definition of the perimeter is the
    one of area_method 'fixed' (regionprops * pixel_radius). On analytic ellipses of 160 to 600 km at 0 to 60 degrees latitude
    on a 0.1 degree grid it is within -2 to +5 % of the exact length (regionprops itself: +1 to +4 % at the equator; the old
    conversion with one pixel length: -8 to +90 %).

    Args:
        mask: np.ndarray
            2D array, True (non-zero) for the pixels of the feature (a box around it).
        vectors: np.ndarray
            Grid-step vectors of the pixels of the box, array (4, ny, nx) [km per grid step]:
            x_east, x_north, y_east, y_north.
        perimeter_pixels: float, default=None
            Perimeter of the feature from regionprops [pixel units]. None: computed here.

    Returns:
        perimeter: float
            Perimeter of the feature [km]. 0 if the regionprops perimeter is 0 (e.g. a single pixel), NaN for an empty mask.
    """
    mask = np.asarray(mask) != 0
    if not mask.any():
        return np.nan
    # Perimeter of regionprops in pixel units
    if perimeter_pixels is None:
        perimeter_pixels = regionprops(mask.astype(np.uint8))[0].perimeter
    if perimeter_pixels == 0:
        return 0.0
    # Crop the mask and the grid steps to the bounding box of the feature plus 2 pixels (the longest lattice step of
    # crofton_perimeter), clipped to the box: the pixels further out are outside the feature and in no crossing, so the
    # result is the same, and the cost is that of the feature instead of the whole box (e.g. a cloud around a small PF)
    rows, cols = np.nonzero(mask)
    y0, y1 = max(rows.min() - 2, 0), min(rows.max() + 3, mask.shape[0])
    x0, x1 = max(cols.min() - 2, 0), min(cols.max() + 3, mask.shape[1])
    mask = mask[y0:y1, x0:x1]
    vectors = np.asarray(vectors)[:, y0:y1, x0:x1]
    # Mean km per pixel unit along the boundary: mask unit vectors where grid-step vectors are non-finite so
    # numerator and denominator sum over the exact same valid boundary crossings
    valid_vec = np.isfinite(vectors).all(axis=0)
    unit = np.zeros((4,) + mask.shape)
    unit[0] = 1.0
    unit[3] = 1.0
    if not valid_vec.all():
        unit[:, ~valid_vec] = np.nan
    denom = crofton_perimeter(mask, unit)
    if denom == 0.0 or not np.isfinite(denom):
        return np.nan
    return perimeter_pixels * crofton_perimeter(mask, vectors) / denom


def feature_shape_km(mask, vectors, perimeter=False, perimeter_pixels=None):
    """
    Shape statistics in km of the feature of a mask (shape_stats_km), and optionally its perimeter (perimeter_km).

    Args:
        mask: np.ndarray
            2D array, True (non-zero) for the pixels of the feature (a box around it).
        vectors: np.ndarray
            Grid-step vectors of the pixels of the box, array (4, ny, nx) [km per grid step]
            (box_grid_step_vectors of the same box).
        perimeter: bool, default=False
            True: also return the perimeter (perimeter_km).
        perimeter_pixels: float, default=None
            Perimeter of the feature from regionprops [pixel units], if already known. None: computed by perimeter_km.

    Returns:
        stats: dict
            majoraxis, minoraxis [km], orientation [degrees], eccentricity (see shape_stats_km), and
            perimeter [km] (perimeter_km) if perimeter is True.
    """
    # Pixels of the feature and their grid-step vectors
    rows, cols = np.nonzero(mask)
    stats = shape_stats_km(rows, cols, vectors[:, rows, cols])

    # Perimeter in km (definition of regionprops, converted with the local grid steps along the boundary)
    if perimeter:
        stats["perimeter"] = perimeter_km(mask, vectors, perimeter_pixels)
    return stats


def regionprops_shape_km(region, lat, lon):
    """
    Shape statistics in km of one region of skimage.measure.regionprops of a full-domain label image.

    Args:
        region: skimage.measure._regionprops.RegionProperties
            The region (its bbox, coords and image are used).
        lat: np.ndarray
            Latitude of the domain of the label image [degrees], 2D (ny, nx) or 1D (ny).
        lon: np.ndarray
            Longitude of the domain of the label image [degrees], 2D (ny, nx) or 1D (nx).

    Returns:
        stats: dict
            majoraxis, minoraxis [km], orientation [degrees], eccentricity (see shape_stats_km).
    """
    # Grid-step vectors of the bounding box of the region
    ymin, xmin, ymax, xmax = region.bbox
    vectors = box_grid_step_vectors(lat, lon, ymin, ymax, xmin, xmax)
    # Pixels of the region in the box
    rows = region.coords[:, 0] - ymin
    cols = region.coords[:, 1] - xmin
    return shape_stats_km(rows, cols, vectors[:, rows, cols])
