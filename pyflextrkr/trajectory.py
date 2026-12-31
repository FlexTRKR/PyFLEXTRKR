"""
Optional step after the movement speed: smooth trajectories of the tracked features that stay close to their masks.

The center of a feature mask (meanlat, meanlon) jumps when the feature merges, splits or grows on one side, although the feature itself moves
steadily. meanlat_smooth / meanlon_smooth only replace the points that need a speed above a limit, the other jumps stay. The sum of the
movements of the cross-correlation (movement_distance_x, movement_distance_y) is smooth, but it drifts away from the mask by hundreds of km
within a day: the pattern of an echo does not move like the center of its mask, and the errors add up. This step combines both. The
trajectory p of a track minimizes the sum of
    (p - mask center)^2 / position uncertainty^2                      stay close to the mask
    (step of p - measured movement)^2 / movement uncertainty^2        move like the echo (left out where there is no movement)
    (change of the step of p)^2 / acceleration scale^2                smooth, also where there is no movement
The uncertainties are fractions of the radius and of the typical speed of the track, not fixed distances and speeds (see fit_trajectory).
The first two are robust (Huber): a jump of the mask or a wrong movement pulls with a limited force. Where the result is farther from the mask
center than trajectory_max_offset times the radius of the feature, the position uncertainty is reduced until it is not. A time without a
mask (e.g. no PF) between two times with one is bridged by the movement and the smoothness. The trajectory uses the times before and after:
it is made for finished tracks, not in real time.

The step reads the pixel files for the centers of the final masks (merged and split features included) and adds to the final statistics, for
every mask <name> (default for feature_type tb_pf: ccs = cloudtracknumber and pf = track_number_for_speed; other feature types: feature =
tracknumber):
    <name>_lat_mask, <name>_lon_mask     center of the mask
    <name>_lat_track, <name>_lon_track   smooth trajectory
    <name>_track_offset                  distance between the two [km]
Documentation: docs/trajectory.md.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import logging
import sys
import time

import numpy as np
from netCDF4 import Dataset
from scipy.linalg import solveh_banded

from pyflextrkr.ft_utilities import get_pixel_area, subset_files_timerange

KM_PER_DEGREE = np.pi * 6371.0 / 180.0      # length of one degree of latitude [km]
HUBER = 1.5                                 # residuals above HUBER uncertainties pull with a constant force
MIN_STEPS = 3                               # the velocity of a track changes over at least this many time steps
END_TIMES = 3                               # the harder pull at the ends of a track fades out over this many time steps
MIN_MATCHED = 0.95                          # smallest share of the track times that must be found in the pixel files
FILES_PER_TASK = 8                          # pixel files that one Dask task reads
TRACKS_PER_TASK = 100                       # tracks that one Dask task fits


def trajectory_masks(config):
    """
    The masks that get a trajectory.

    Args:
        config: dictionary
            Config parameters: trajectory_masks (default: see the module docstring), feature_type, track_number_for_speed.

    Returns:
        masks: dictionary
            {name of the output variables: variable of the track numbers in the pixel files}.
    """
    masks = config.get("trajectory_masks", None)
    if masks:
        return dict(masks)
    if "tb_pf" in str(config.get("feature_type", "")):
        pf = config.get("track_number_for_speed", "pcptracknumber")
        # Tb-only tracking measures the speed of the cloud shield: there is no PF
        return {"ccs": "cloudtracknumber"} if pf == "cloudtracknumber" else {"ccs": "cloudtracknumber", "pf": pf}
    # Other features: the mask that the speed step uses (MCS from radar features name it in the config), else the track number
    return {"feature": config.get("track_number_for_speed", "tracknumber")}


def output_names(name):
    """
    Names of the variables of a mask.

    Args:
        name: string
            Key of trajectory_masks.

    Returns:
        names: list of strings
            Mask latitude and longitude, trajectory latitude and longitude, offset.
    """
    return [f"{name}_lat_mask", f"{name}_lon_mask", f"{name}_lat_track", f"{name}_lon_track", f"{name}_track_offset"]


def _solve(x, wx, d, wd, wa):
    """
    Minimize sum wx (p - x)^2 + sum wd (p[k+1] - p[k] - d[k])^2 + wa sum (p[k+1] - 2 p[k] + p[k-1])^2.

    Args:
        x: np.array, shape [n, 2]
            Positions (any finite value where wx is 0).
        wx: np.array, shape [n]
            Weights of the positions.
        d: np.array, shape [n - 1, 2]
            Steps k -> k + 1 (any finite value where wd is 0).
        wd: np.array, shape [n - 1]
            Weights of the steps.
        wa: float
            Weight of the change of the step.

    Returns:
        p: np.array, shape [n, 2]
    """
    n = len(x)
    # Upper band form of the normal matrix: row 2 the diagonal, rows 1 and 0 the first and the second off-diagonal
    band, rhs = np.zeros((3, n)), wx[:, None] * x
    band[2] += wx
    band[2, :-1] += wd
    band[2, 1:] += wd
    band[1, 1:] -= wd
    rhs[:-1] -= wd[:, None] * d
    rhs[1:] += wd[:, None] * d
    if n > 2:
        band[2, :-2] += wa
        band[2, 1:-1] += 4 * wa
        band[2, 2:] += wa
        band[1, 1:-1] -= 2 * wa
        band[1, 2:] -= 2 * wa
        band[0, 2:] += wa
    return solveh_banded(band, rhs)


def typical_speed(x, dx, dt, pixel_length):
    """
    Typical speed of a track, the scale of its movement and acceleration uncertainties.

    The median speed of the measured movement; with fewer than 3 of them the median speed of the mask center over a quarter of the track
    (at least 1 step), which jumps of a single time change little.

    Args:
        x: np.array, shape [n, 2]
            Mask centers [km], NaN: no mask.
        dx: np.array, shape [n - 1, 2]
            Movement from time k to k + 1 [km], NaN: none.
        dt: float
            Time step [hour].
        pixel_length: float
            Length of a pixel [km]. One pixel per time step is the smallest speed that is returned.

    Returns:
        speed: float
            [km/h]
    """
    speeds = np.hypot(*dx.T) / dt
    if np.isfinite(speeds).sum() < 3:
        lag = max(1, len(x) // 4)
        speeds = np.hypot(*(x[lag:] - x[:-lag]).T) / (lag * dt)
    speeds = speeds[np.isfinite(speeds)]
    return max(float(np.median(speeds)) if len(speeds) else 0.0, pixel_length / dt)


def fit_trajectory(x, dx, radius, dt, position_sigma=0.35, movement_sigma=1.0, acceleration_sigma=1.0, max_offset=1.0,
                   pixel_length=1.0, end_sigma=0.35):
    """
    Smooth trajectory of one track from its mask centers and its movement (see the module docstring).

    The three terms are integrals over time, so the result does not depend on the time resolution of the data (as long as it resolves the
    changes of the track). The three uncertainties are fractions of the scales of the track itself, its radius R, its typical speed V
    (typical_speed) and the time R / V in which it moves by its radius, so the same settings serve cells of a few km and waves of
    thousands of km: a track with all lengths or all times multiplied by a factor has the same trajectory, multiplied by it.

    Args:
        x: np.array, shape [n, 2]
            Mask centers [km], NaN: no mask.
        dx: np.array, shape [n, 2] or None
            Movement from time k to k + 1 [km], NaN: none; the last row is not used. None: smooth without a movement.
        radius: np.array, shape [n]
            Radius of a circle with the area of the mask [km].
        dt: float
            Time step [hour].
        position_sigma: float, default=0.35
            Uncertainty of the mask center, as a fraction of the radius.
        movement_sigma: float, default=1.0
            Uncertainty of the movement, as a fraction of the typical speed V.
        acceleration_sigma: float, default=1.0
            Normal change of the velocity while the feature moves by its radius (the time R / V, at least MIN_STEPS time steps), as a
            fraction of V. Smaller: smoother.
        max_offset: float or None, default=1.0
            Largest distance from the mask center, as a fraction of the radius (None: no limit).
        pixel_length: float, default=1.0
            Length of a pixel [km], the smallest position uncertainty and radius.
        end_sigma: float, default=0.35
            Factor of the position uncertainty at the first and the last mask; it rises to 1 within END_TIMES time steps. Nothing beyond the
            ends pulls the fit outward, so without it (1.0) the trajectory starts and ends inside the path of the mask centers.

    Returns:
        p: np.array, shape [n, 2]
            Trajectory [km]; NaN before the first and after the last time with a mask.
    """
    p = np.full(np.shape(x), np.nan)
    valid = np.where(np.isfinite(x).all(axis=1))[0]
    if len(valid) == 0:
        return p
    # Only between the first and the last mask: nothing is extrapolated
    sl = slice(valid[0], valid[-1] + 1)
    x, n = np.asarray(x, dtype=float)[sl], valid[-1] + 1 - valid[0]
    has_x = np.isfinite(x).all(axis=1)
    if n == 1:
        p[sl] = x
        return p
    radius = np.maximum(np.nan_to_num(np.asarray(radius, dtype=float)[sl]), pixel_length)
    # Position uncertainty: smaller near both ends of the track
    to_end = np.minimum(np.arange(n), np.arange(n)[::-1])
    end_factor = np.minimum(end_sigma + (1.0 - end_sigma) * to_end / END_TIMES, 1.0)
    sigma = np.maximum(position_sigma * end_factor * radius, pixel_length)
    steps = np.full((n - 1, 2), np.nan) if dx is None else np.asarray(dx, dtype=float)[sl][:-1]
    has_d = np.isfinite(steps).all(axis=1)
    x0, d0 = np.where(has_x[:, None], x, 0.0), np.where(has_d[:, None], steps, 0.0)
    # Scales of the track: speed V, radius R (median of the times with a mask) and the time R / V. Data with a coarser time step do not
    # resolve that time (small clouds in hourly data): it is then MIN_STEPS time steps
    speed = typical_speed(x, steps, dt, pixel_length)
    memory = max(np.median(radius[has_x]) / speed, MIN_STEPS * dt)                              # [hour]
    movement_sigma = movement_sigma * speed                                                    # [km/h]
    acceleration_sigma = acceleration_sigma * speed / memory                                   # [km/h per hour]
    # Weights of the integrals over time: position dt / sigma^2, movement (d/dt - v)^2 dt / sigma^2, acceleration (d2/dt2)^2 dt / sigma^2
    weight_d = has_d / (movement_sigma ** 2 * dt)
    weight_a = 1.0 / (acceleration_sigma ** 2 * dt ** 3)

    def robust(sigma):
        """
        Robust fit with the position uncertainties sigma [km], shape [n]: repeated weighted fits. Returns the positions [n, 2].
        """
        weight_x = has_x * dt / sigma ** 2
        wx, wd, q = weight_x, weight_d, None
        for _ in range(30):
            new = _solve(x0, wx, d0, wd, weight_a)
            if q is not None and np.abs(new - q).max() < 0.01 * pixel_length:
                return new
            q = new
            # Huber weights: 1 up to HUBER uncertainties, then decreasing with the residual
            res_x = np.hypot(*(q - x0).T) / sigma
            res_d = np.hypot(*(np.diff(q, axis=0) - d0).T) / (dt * movement_sigma)
            wx = weight_x * np.minimum(1.0, HUBER / np.maximum(res_x, 1e-9))
            wd = weight_d * np.minimum(1.0, HUBER / np.maximum(res_d, 1e-9))
        return q

    q = robust(sigma)
    if max_offset is not None:
        # Pull harder at the times that are too far from the mask, until none is
        for _ in range(60):
            far = has_x & (np.hypot(*(q - x0).T) > 1.02 * max_offset * radius)
            if not far.any():
                break
            sigma = np.where(far, 0.7 * sigma, sigma)
            q = robust(sigma)
        # A time that is still too far (neighbours that contradict each other): on the limit
        offset = np.hypot(*(q - x0).T)
        far = has_x & (offset > 1.02 * max_offset * radius)
        q[far] = x0[far] + (q - x0)[far] * (max_offset * radius / np.maximum(offset, 1e-9))[far, None]
    p[sl] = q
    return p


def track_trajectory(lat, lon, radius, move_x, move_y, dt, **kwargs):
    """
    fit_trajectory for positions in degrees.

    Args:
        lat, lon: np.array, shape [n]
            Mask centers [degrees], NaN: no mask. The longitudes may cross the date line.
        radius: np.array, shape [n]
            Radius of the mask [km].
        move_x, move_y: np.array, shape [n], or None
            Movement from time k to k + 1 towards the east and the north [km].
        dt: float
            Time step [hour].
        **kwargs:
            Arguments of fit_trajectory.

    Returns:
        lat_track, lon_track: np.array, shape [n]
            Trajectory [degrees], longitudes in the range of the input (-180..180 or 0..360).
        offset: np.array, shape [n]
            Distance between the trajectory and the mask center [km].
    """
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    valid = np.isfinite(lat) & np.isfinite(lon)
    if not valid.any():
        return (np.full(len(lat), np.nan),) * 3
    # Continuous longitudes, then km on a plane whose east-west scale is that of the latitude of each position
    unwrapped = np.full(len(lon), np.nan)
    unwrapped[valid] = np.unwrap(lon[valid], period=360.0)
    lat0, lon0 = lat[valid].mean(), unwrapped[valid].mean()
    scale = KM_PER_DEGREE * np.cos(np.radians(lat0))
    x = np.column_stack([(unwrapped - lon0) * scale, (lat - lat0) * KM_PER_DEGREE])
    steps = None
    if move_x is not None:
        # The movement in true km -> km of the plane (the plane has the east-west scale of lat0)
        lat_filled = np.interp(np.arange(len(lat)), np.where(valid)[0], lat[valid])
        steps = np.column_stack([move_x * np.cos(np.radians(lat0)) / np.maximum(np.cos(np.radians(lat_filled)), 0.05), move_y])
    p = fit_trajectory(x, steps, radius, dt, **kwargs)
    lat_track, lon_track = p[:, 1] / KM_PER_DEGREE + lat0, p[:, 0] / scale + lon0
    offset = np.hypot((p[:, 0] - x[:, 0]) * np.cos(np.radians(lat_track)) / np.cos(np.radians(lat0)), p[:, 1] - x[:, 1])
    # Back to the longitude range of the input
    west = 0.0 if np.nanmax(lon) > 180.0 else -180.0
    lon_track = np.where((lon_track < west) | (lon_track >= west + 360.0), (lon_track - west) % 360.0 + west, lon_track)
    return lat_track, lon_track, offset


def mask_centers(filenames, mask_varnames, config):
    """
    Centers and areas of the tracked features in pixel files.

    Args:
        filenames: list of strings
            Pixel files.
        mask_varnames: list of strings
            Variables with the track number of every pixel (0: none).
        config: dictionary
            Config parameters (pixel_radius, area_method, grid_area_file).

    Returns:
        results: list of tuples
            One per file: (base time [s], {mask variable: (track numbers, latitude, longitude, area [km^2])}).
    """
    results = []
    for filename in filenames:
        with Dataset(filename) as ds:
            base_time = float(np.ma.filled(ds["base_time" if "base_time" in ds.variables else "time"][:], np.nan).ravel()[0])
            lat, lon = np.ma.filled(ds["latitude"][:], np.nan).astype(float), np.ma.filled(ds["longitude"][:], np.nan).astype(float)
            if lat.ndim == 1:
                lon, lat = np.meshgrid(lon, lat)
            area = np.broadcast_to(get_pixel_area(config, lat, lon), lat.shape).ravel()
            lat, lon, out = lat.ravel(), lon.ravel(), {}
            # Loop over the masks: sums over the pixels of every track in one pass
            for varname in mask_varnames:
                number = np.ma.filled(ds[varname][:], 0).ravel()
                pixels = np.flatnonzero((number > 0) & np.isfinite(lat) & np.isfinite(lon))
                tracks, first, index = np.unique(number[pixels].astype(np.int64), return_index=True, return_inverse=True)
                count = np.maximum(np.bincount(index, minlength=len(tracks)), 1)
                mean = lambda values: np.bincount(index, weights=values, minlength=len(tracks)) / count
                # Longitudes relative to the first pixel of the track, for features across the date line
                reference = lon[pixels][first]
                shift = (lon[pixels] - reference[index] + 180.0) % 360.0 - 180.0
                center = reference + mean(shift)
                west = 0.0 if len(lon) and np.nanmax(lon) > 180.0 else -180.0
                center = np.where((center < west) | (center >= west + 360.0), (center - west) % 360.0 + west, center)
                out[varname] = (tracks, mean(lat[pixels]), center, np.bincount(index, weights=area[pixels], minlength=len(tracks)))
        results.append((base_time, out))
    return results


def fit_tracks(offsets, lat, lon, area, move_x, move_y, dt, settings):
    """
    Trajectories of a batch of tracks (one task of the trajectory step).

    Args:
        offsets: np.array(int), shape [tracks + 1]
            The entries of track i are offsets[i] ... offsets[i + 1] - 1.
        lat, lon, area: np.array, shape [entries]
            Mask centers [degrees] and areas [km^2], NaN: no mask.
        move_x, move_y: np.array, shape [entries], or None
            Movement to the next time [km].
        dt: float
            Time step [hour].
        settings: dictionary
            Settings of fit_trajectory.

    Returns:
        fits: np.array, shape [3, entries]
            Latitude and longitude of the trajectory [degrees], distance from the mask center [km]; NaN for a track without any mask.
    """
    fits = np.full((3, len(lat)), np.nan)
    # Loop over the tracks that have a mask at any time
    for i in range(len(offsets) - 1):
        sl = slice(offsets[i], offsets[i + 1])
        if np.isfinite(lat[sl]).any():
            fits[:, sl] = track_trajectory(lat[sl], lon[sl], np.sqrt(area[sl] / np.pi), None if move_x is None else move_x[sl],
                                           None if move_y is None else move_y[sl], dt, **settings)
    return fits


def trajectory_driver(config, trackstats_filebase=None):
    """
    Add the mask centers and the smooth trajectories to the final track statistics (dense netCDF file or row tables, see stats_format).

    Args:
        config: dictionary
            Config parameters. Of this step (all optional):
            trajectory_masks: {name: mask variable}, see trajectory_masks();
            trajectory_use_movement (default True): use the movement of the speed step if the statistics have it: <name>_movement_distance_x / _y
            of the mask itself (speed_ccs), else movement_distance_x / _y;
            trajectory_max_offset (1.0), trajectory_position_sigma (0.35), trajectory_movement_sigma (1.0),
            trajectory_acceleration_sigma (1.0), trajectory_end_sigma (0.35): see fit_trajectory.
        trackstats_filebase: string, default=None
            Base name of the statistics file; None: mcsfinal_filebase, or finalstats_filebase / trackstats_filebase of the other feature types.

    Returns:
        path: string
            The statistics file or .rows folder, with the new variables.
    """
    logger = logging.getLogger(__name__)
    from pyflextrkr.motion_steps import add_variables
    from pyflextrkr.rowstats import read_tables
    path, rows = _statistics_path(config, trackstats_filebase)
    masks, dt = trajectory_masks(config), float(config["datatimeresolution"])
    logger.info(f"Smooth trajectories of {path}: {masks}")

    # Track statistics as flat columns: the entries of track i are offsets[i] ... offsets[i + 1] - 1
    if rows:
        tables = read_tables(path)
        offsets, base_time = tables.offsets, np.asarray(tables.entries["base_time"], dtype=float)
        column = lambda name: np.asarray(tables.entries[name], dtype=float) if name in tables.entries else None
    else:
        with Dataset(path) as ds:
            ds.set_auto_scale(False)
            duration = np.ma.filled(ds["track_duration"][:], 0).astype(np.int64)
            offsets = np.concatenate(([0], np.cumsum(duration)))
            inside = np.arange(ds.dimensions[config["times_dimname"]].size)[None, :] < duration[:, None]
            read = lambda name: np.ma.filled(np.ma.asarray(ds[name][:]).astype(float), np.nan)[inside] if name in ds.variables else None
            columns = {name: read(name) for name in ["base_time"] + [f"{p}movement_distance_{c}" for p in ["", *(f"{m}_" for m in masks)] for c in "xy"]}
        base_time, column = columns["base_time"], columns.get
    ntracks = len(offsets) - 1

    # Centers of the masks in all pixel files
    files, _, _, _ = subset_files_timerange(config["pixeltracking_outpath"], config["pixeltracking_filebase"],
                                            config["start_basetime"], config["end_basetime"])
    if len(files) == 0:
        logger.critical(f"No pixel files in {config['pixeltracking_outpath']}. Tracking will now exit.")
        sys.exit(1)
    varnames = sorted(set(masks.values()))
    batches = [files[i:i + FILES_PER_TASK] for i in range(0, len(files), FILES_PER_TASK)]
    seconds = [time.time()]                     # start of reading the masks, of the fits, of writing, and the end
    if config["run_parallel"] > 0:
        import dask
    if config["run_parallel"] == 0:
        results = [mask_centers(batch, varnames, config) for batch in batches]
    else:
        results = dask.compute(*[dask.delayed(mask_centers)(batch, varnames, config) for batch in batches])
    centers = {name: _centers_of_entries(results, varname, offsets, base_time) for name, varname in masks.items()}

    # Every time of a track has a mask in the pixel files that were made from these statistics (a PF mask can be missing, so the most complete
    # mask counts). Pixel files of other statistics have other track numbers: an error, not trajectories of the wrong features
    share = max(np.isfinite(lat).mean() for lat, _, _ in centers.values()) if len(base_time) else 1.0
    if share < MIN_MATCHED:
        logger.critical(f"Only {100 * share:.1f} % of the track times of {path} were found in the masks {varnames} of the pixel files (at least "
                        f"{100 * MIN_MATCHED:.0f} % expected): were the pixel files made from other statistics? Tracking will now exit.")
        sys.exit(1)

    # Movement between the files (made by the speed step) of every mask: its own, else that of the default field; without it the trajectories
    # are only smooth
    movement = {name: None for name in masks}
    if config.get("trajectory_use_movement", True):
        for name in masks:
            prefix = next((p for p in (f"{name}_", "") if column(f"{p}movement_distance_x") is not None), None)
            if prefix is not None:
                movement[name] = prefix, column(f"{prefix}movement_distance_x"), column(f"{prefix}movement_distance_y")
        if not any(movement.values()):
            logger.warning("The statistics have no movement_distance_x / _y (run_speed): the trajectories are made without a movement.")
    settings = dict(max_offset=config.get("trajectory_max_offset", 1.0), position_sigma=config.get("trajectory_position_sigma", 0.35),
                    movement_sigma=config.get("trajectory_movement_sigma", 1.0),
                    acceleration_sigma=config.get("trajectory_acceleration_sigma", 1.0), pixel_length=float(config["pixel_radius"]),
                    end_sigma=config.get("trajectory_end_sigma", 0.35))

    # Trajectory of every track and mask
    seconds.append(time.time())
    new = {}
    for name, (lat, lon, area) in centers.items():
        prefix, move_x, move_y = movement[name] or ("", None, None)
        # Batches of tracks: the first track of each, and the end of the last
        starts = list(range(0, ntracks, TRACKS_PER_TASK)) + [ntracks]
        tasks = []
        for a, b in zip(starts[:-1], starts[1:]):
            # The entries of the tracks a ... b - 1
            part = slice(offsets[a], offsets[b])
            tasks.append((offsets[a:b + 1] - offsets[a], lat[part], lon[part], area[part], None if move_x is None else move_x[part],
                          None if move_y is None else move_y[part], dt, settings))
        if config["run_parallel"] == 0:
            fits = [fit_tracks(*task) for task in tasks]
        else:
            fits = dask.compute(*[dask.delayed(fit_tracks)(*task) for task in tasks])
        lat_track, lon_track, offset = np.concatenate(fits, axis=1) if fits else np.full((3, 0), np.nan)
        values = (lat, lon, lat_track, lon_track, offset)
        attrs = _attributes(masks[name], None if move_x is None else f"{prefix}movement_distance_x / _y", settings)
        new.update({var: (v.astype(np.float32), a) for var, v, a in zip(output_names(name), values, attrs)})
        logger.info(f"{name}: {np.isfinite(lat).sum():,} of {len(lat):,} times have a mask; distance of the trajectory from the mask center "
                    f"median {np.nanmedian(offset):.1f} km, 90 % {np.nanpercentile(offset, 90):.1f} km" if np.isfinite(lat).any()
                    else f"{name}: no time has a mask")

    # Add them to the statistics file
    seconds.append(time.time())
    add_variables(path, new, {"trajectory_created_on": time.ctime(time.time())}, config.get("tracks_dimname", "tracks"), config["times_dimname"] if not rows else "times")
    seconds.append(time.time())
    logger.info(path)
    logger.info("Time: mask centers of {:,} files {:.0f} s, fits of {:,} tracks {:.0f} s, writing {:.0f} s".format(
        len(files), seconds[1] - seconds[0], ntracks, seconds[2] - seconds[1], seconds[3] - seconds[2]))
    return path


def statistics_filebase(config):
    """
    Base name of the final statistics of a run.

    Args:
        config: dictionary
            motion_stats_filebase (set by motion_steps.motion_config) or the first of mcsfinal_filebase, finalstats_filebase and
            trackstats_filebase that the config has.

    Returns:
        filebase: string
    """
    keys = ("motion_stats_filebase", "mcsfinal_filebase", "finalstats_filebase", "trackstats_filebase")
    return next((config[key] for key in keys if config.get(key)), "trackstats_")


def _statistics_path(config, filebase=None):
    """
    The final track statistics of the run.

    Args:
        config: dictionary
            Config parameters (stats_outpath, startdate, enddate, stats_format and the file base names).
        filebase: string, default=None
            Base name of the statistics file; None: statistics_filebase(config).

    Returns:
        path, rows: string, bool
            The file or .rows folder, and whether it is a folder of row tables.
    """
    filebase = filebase or statistics_filebase(config)
    stem = f"{config['stats_outpath']}{filebase}{config['startdate']}_{config['enddate']}"
    rows = config.get("stats_format", "dense") == "rows"
    return stem + (".rows" if rows else ".nc"), rows


def _centers_of_entries(results, varname, offsets, base_time):
    """
    The mask centers of all files as flat columns in the order of the track statistics.

    Args:
        results: list of lists
            Return values of mask_centers.
        varname: string
            Mask variable.
        offsets: np.array(int), shape [ntracks + 1]
            Start of every track in the flat columns.
        base_time: np.array, shape [nentries]
            Time of every entry [s].

    Returns:
        lat, lon, area: np.array, shape [nentries]
            NaN where the track has no pixel at that time.
    """
    lat, lon, area = (np.full(len(base_time), np.nan) for _ in range(3))
    track = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    # Entries sorted by whole seconds and track number: the pixels of (time, track) are found by a binary search
    seconds = np.where(np.isfinite(base_time), np.round(base_time), -1).astype(np.int64)
    order = np.lexsort((track, seconds))
    stride = len(offsets) + 1
    times = np.unique(seconds)
    key = np.searchsorted(times, seconds[order]) * stride + track[order]
    for batch in results:
        for file_time, out in batch:
            i = np.searchsorted(times, int(round(file_time)))
            tracks = out[varname][0]
            if i == len(times) or times[i] != int(round(file_time)) or len(tracks) == 0:
                continue
            # Track numbers of the pixel files start at 1
            wanted = i * stride + tracks - 1
            position = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
            found = (key[position] == wanted) & (tracks < stride)
            for column, values in zip((lat, lon, area), out[varname][1:]):
                column[order[position[found]]] = values[found]
    return lat, lon, area


def _attributes(varname, movement_name, settings):
    """
    Attributes of the variables of one mask.

    Args:
        varname: string
            Mask variable of the pixel files.
        movement_name: string or None
            Variables of the movement that the trajectory uses, None: none.
        settings: dictionary
            Arguments of fit_trajectory.

    Returns:
        attrs: list of dictionaries, in the order of output_names
    """
    source = f"mask centers and {movement_name}" if movement_name else "mask centers only"
    text = f"Robust smooth fit to the {source}; " + ", ".join(f"{k}: {v}" for k, v in settings.items())
    lat, lon = {"units": "degrees_north"}, {"units": "degrees_east"}
    lat["_FillValue"], lon["_FillValue"] = np.nan, np.nan
    return [{"long_name": f"Mean latitude of the pixels of the track in {varname}", **lat},
            {"long_name": f"Mean longitude of the pixels of the track in {varname}", **lon},
            {"long_name": f"Latitude of the smooth trajectory of the track in {varname}", **lat, "comments": text},
            {"long_name": f"Longitude of the smooth trajectory of the track in {varname}", **lon, "comments": text},
            {"long_name": f"Distance between the smooth trajectory and the mean position in {varname}", "units": "km", "_FillValue": np.nan}]
