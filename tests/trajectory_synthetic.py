#!/usr/bin/env python
"""
Synthetic MCS with a known path, to show what the smooth trajectories do (docs/trajectory.md, tests/plot_trajectory_synthetic.py).

One MCS of 22 hours on a 0.04 degree grid. Its cloud shield and its rain have separate masks and move along slightly different known paths. Every
hour the edges of both masks change at random, and at some hours the segmentation goes wrong as it does in real data (EVENTS): another cloud
merges, only a part of the cloud or of the rain is found, a long anvil is added, the rain is missing. The files have the variables of the MCS
pixel files (cloudtracknumber, pcptracknumber, tb, precipitation) and of the track statistics (base_time, track_duration), so the speed and
trajectory steps read them like a real run.

Not a test module (no test_ prefix); imported by plot_trajectory_synthetic.py. To write only the files:

  python tests/trajectory_synthetic.py --outdir /path/to/output
"""
import argparse
import os

import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import gaussian_filter, map_coordinates

NTIMES = 22                                 # hourly times
START = np.datetime64("2024-06-01T00:00:00", "s")
DATES = ("20240601.0000", "20240602.0000")
GRID = 0.04                                 # grid spacing [degrees]
KM = 111.2                                  # length of a degree of latitude [km]
# What goes wrong with the masks: hour -> text of the figure
EVENTS_CLOUD = {8: "another cloud is part\nof the mask (7-9 h)", 13: "only the southern\npart is found", 17: "long anvil (16-18 h)"}
EVENTS_PF = {6: "stratiform rain is part\nof the mask (5-8 h)", 11: "only one end\nis found", 14: "no rain mask", 17: "second rain\narea (17-18 h)"}


def true_paths():
    """
    The known paths of the cloud shield and of the rain.

    Returns:
        cloud, rain: np.array, shape [NTIMES, 2]
            Longitude and latitude [degrees] of the center of the undisturbed cloud and rain.
    """
    t = np.arange(NTIMES)
    cloud = np.column_stack([-101.5 + 0.55 * t, 36.0 + 0.20 * t - 0.0075 * t ** 2])
    # The rain moves more to the south-east than the cloud
    return cloud, cloud + np.column_stack([0.012 * t, -0.055 * t])


def blob(lon, lat, center, a, b, angle, wiggle, rng):
    """
    Normalized distance from the center of an ellipse with an irregular edge (< 1: inside).

    Args:
        lon, lat: np.array, shape [y, x]
            Grid [degrees].
        center: sequence of 2 floats
            Longitude and latitude [degrees].
        a, b: float
            Half axes [km].
        angle: float
            Direction of the axis a [degrees], counterclockwise from east.
        wiggle: float
            Size of the irregularities, as a fraction of the axes.
        rng: np.random.Generator

    Returns:
        r: np.array, shape [y, x]
    """
    x, y = (lon - center[0]) * KM * np.cos(np.radians(lat)), (lat - center[1]) * KM
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u, v = (x * c + y * s) / a, (-x * s + y * c) / b
    theta = np.arctan2(v, u)
    # Edge: a sum of waves around the ellipse with random sizes and phases; the first wave shifts the center
    edge = 1.0 + sum(wiggle * rng.normal() / k ** 0.7 * np.cos(k * theta + rng.uniform(0, 2 * np.pi)) for k in range(1, 8))
    return np.hypot(u, v) / np.maximum(edge, 0.3)


def make_fields(seed=3):
    """
    Masks and fields of all times.

    Args:
        seed: int, default=3
            Seed of the irregular edges and of the texture.

    Returns:
        lon, lat: np.array, shape [y, x]
        cloud, rain: np.array(bool), shape [NTIMES, y, x]
            Masks of the cloud shield and of the rain.
        tb, precipitation: np.array, shape [NTIMES, y, x]
            Fields for the cross-correlation [K], [mm/h].
    """
    rng = np.random.default_rng(seed)
    lon, lat = np.meshgrid(np.arange(-107.0, -84.0, GRID), np.arange(30.0, 44.0, GRID))
    path_cloud, path_rain = true_paths()
    # Texture that moves with the cloud and with the rain: smooth noise, read at positions relative to the path
    texture = [gaussian_filter(rng.normal(size=lon.shape), s, mode="wrap") for s in (7, 4)]
    texture = [t / t.std() for t in texture]
    moved = lambda field, center: map_coordinates(field, [(lat - center[1]) / GRID + lon.shape[0] / 2, (lon - center[0]) / GRID + lon.shape[1] / 2], order=1, mode="wrap")
    cloud, rain = np.zeros((2, NTIMES) + lon.shape, dtype=bool)
    tb, precipitation = np.full(cloud.shape, 290.0), np.zeros(cloud.shape)
    for t in range(NTIMES):
        life = np.sin(np.pi * (t + 2.5) / (NTIMES + 4)) ** 0.7
        c, p = path_cloud[t], path_rain[t]
        # Cloud shield: an ellipse that grows and decays
        r = blob(lon, lat, c, 70 + 150 * life, 55 + 105 * life, 20, 0.17, rng)
        if 7 <= t <= 9:
            # Another cloud to the north-west is one feature with it
            r = np.minimum(r, blob(lon, lat, c + [-1.3, 2.3], 190, 130, 10, 0.08, rng))
        if t == 13:
            # The northern part is a feature of its own at this time
            r = np.where(lat > c[1] - 0.35, 9.0, r)
        if 16 <= t <= 18:
            # A long anvil downwind
            r = np.minimum(r, blob(lon, lat, c + [2.6, 1.0], 260, 75, 20, 0.08, rng))
        cloud[t] = r < 1
        tb[t] = np.where(cloud[t], 215 + 26 * np.minimum(r, 1) ** 2 - 5 * moved(texture[0], c), 290.0)
        # Rain: a line that is longer than wide
        q = blob(lon, lat, p, 55 + 75 * life, 25 + 28 * life, 65, 0.17, rng)
        if 5 <= t <= 8:
            # Stratiform rain behind the line
            q = np.minimum(q, blob(lon, lat, p + [-1.2, 0.5], 100, 65, 20, 0.10, rng))
        if t == 11:
            # Only the southern end of the line
            q = np.where(lat > p[1] - 0.25, 9.0, q)
        if t in (17, 18):
            # A second rain area below the anvil
            q = np.minimum(q, blob(lon, lat, p + [1.9, 1.3], 65, 40, 20, 0.10, rng))
        rain[t] = (q < 1) & (t != 14)
        precipitation[t] = np.where(rain[t], np.clip(12 - 8 * np.minimum(q, 1) + 4 * moved(texture[1], p), 1.0, None), 0.0)
    return lon, lat, cloud, rain, tb, precipitation


def write_case(folder, seed=3):
    """
    Write the pixel files and the track statistics.

    Args:
        folder: string
            Output folder: pixel/ and stats/ are made in it.
        seed: int, default=3
            Seed of make_fields.

    Returns:
        config: dictionary
            Config parameters for motion_steps.motion_steps (speed of rain and cloud shield, trajectories of both).
    """
    pixel, stats = os.path.join(folder, "pixel") + "/", os.path.join(folder, "stats") + "/"
    os.makedirs(pixel, exist_ok=True), os.makedirs(stats, exist_ok=True)
    lon, lat, cloud, rain, tb, precipitation = make_fields(seed)
    seconds = START.astype(np.int64) + 3600.0 * np.arange(NTIMES)
    for t in range(NTIMES):
        name = str(START + np.timedelta64(t, "h")).replace("-", "").replace(":", "").replace("T", "_")
        with Dataset(f"{pixel}mcstrack_{name}.nc", "w") as ds:
            for dim, size in (("time", 1), ("lat", lon.shape[0]), ("lon", lon.shape[1])):
                ds.createDimension(dim, size)
            for var in ("time", "base_time"):
                ds.createVariable(var, "f8", ("time",))[:] = seconds[t]
                ds[var].units = "seconds since 1970-01-01"
            ds.createVariable("latitude", "f4", ("lat", "lon"))[:] = lat
            ds.createVariable("longitude", "f4", ("lat", "lon"))[:] = lon
            for var, dtype, values in (("cloudtracknumber", "i4", cloud), ("pcptracknumber", "i4", rain), ("tb", "f4", tb), ("precipitation", "f4", precipitation)):
                ds.createVariable(var, dtype, ("time", "lat", "lon"), zlib=True)[:] = values[t][None]
    # One track
    with Dataset(f"{stats}mcs_tracks_final_{DATES[0]}_{DATES[1]}.nc", "w") as ds:
        ds.createDimension("tracks", 1), ds.createDimension("times", NTIMES)
        ds.createVariable("tracks", "i4", ("tracks",))[:] = 0
        ds.createVariable("times", "i4", ("times",))[:] = np.arange(NTIMES)
        ds.createVariable("base_time", "f8", ("tracks", "times"), fill_value=np.nan)[:] = seconds[None]
        ds.createVariable("track_duration", "i4", ("tracks",))[:] = NTIMES
    return dict(root_path=folder, stats_outpath=stats, pixeltracking_outpath=pixel, pixeltracking_filebase="mcstrack_", mcsfinal_filebase="mcs_tracks_final_",
                startdate=DATES[0], enddate=DATES[1], start_basetime=seconds[0], end_basetime=seconds[-1], tracks_dimname="tracks", times_dimname="times",
                feature_type="tb_pf", stats_format="dense", pixel_radius=GRID * KM * 0.9, area_method="fixed", datatimeresolution=1.0, run_parallel=0,
                lag_for_speed=1, min_size_thresh_for_speed=20, max_speed_thresh=50, track_number_for_speed="pcptracknumber",
                track_field_for_speed="precipitation", cloudtb_cloud=261.0, run_speed=True, speed_ccs=True, run_trajectory=True,
                speed_max_nan_pair_fraction=1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", required=True, help="Output folder")
    print("Files in", write_case(parser.parse_args().outdir)["root_path"])
