"""
Post-processing drivers: measure a gridded variable (typically precipitation) inside tracked features.

    compute_track_precip(config)        step 1: statistics of the variable (and, for precipitation, rain totals, convective /
                                        stratiform split and precipitation features) in the swath of every track, written into
                                        a new copy of the track statistics file and as a Parquet table
    compute_track_pixel_accum(config)   step 2: accumulated depth at every pixel of every track (Parquet long table) and
                                        per-track metrics for finding high-impact tracks
    compute_class_maps(config)          step 3: accumulated precipitation, feature counts per class on the grid

The data need not be part of the tracking: own files, own time axis (NetCDF files or a Zarr store), same grid as the
tracking assumed (checked). Each data record represents a window of track times (trackpcp_time_match, trackpcp_window_sec):
see trackpcp_func.py for the swath, convective swath and one-owner-per-pixel definitions.

Config keys (all prefixed trackpcp_; the tracking config supplies paths and dates)

  data          data_path, data_filebase, data_time_format, data_varname, data_format (null = auto), data_time_varname,
                data_scale, data_offset
  matching      time_match (prior | after | nearest), window_sec (period one record represents), tolerance_sec
  tracks        stats_filebase (input track statistics), out_filebase, mask_varname (pixel files), pixel_filebase,
                pixel_time_format, class_varname (null = no classes), classes (class values or null = all),
                class_priority (null = ascending class value), convective_varname (null = no convective split),
                convective_value
  statistics    stats (count, area, mean, median, min, max, sum, std, pNN), stats_prefix, precip (true: precipitation
                module), rain_thresh, heavy_thresh, nmaxpf, pf_min_area
  step 2        box_km (box sizes for the local metrics), accum_thresholds_mm, cluster_thresh_mm
  step 3        pcp_thresh (mm/h), coverage_varname (pixel variable whose missing values mark where the tracking input has
                no data, e.g. dbz_comp; null = off)
  output        outdir (default: stats_outpath), max_memory_gb
"""
import os
import sys
import time
import shutil
import logging
import numpy as np
import xarray as xr
import pandas as pd
import dask
import dask.array as da

from pyflextrkr.ft_utilities import (
    subset_files_timerange, data_time_windows, match_pairs_to_windows, get_pixel_area,
    compute_grid_step_vectors,
)
from pyflextrkr.trackvar_io import open_data_source, class_info
from pyflextrkr.parallel_utils import run_bounded
from pyflextrkr.rowstats import load_trackstats, stats_exists
from pyflextrkr import trackpcp_func as F

MAX_BAD_FRACTION = 0.05


########################################################################################################################
# Settings, tracks, windows
########################################################################################################################
def settings(config):
    """
    The trackpcp_* keys of the config with their defaults, as one dictionary of settings of the step.

    Args:
        config: dictionary
            Loaded config (the trackpcp_* keys; mcsrobust_filebase, pixeltracking_filebase and stats_outpath as defaults).

    Returns:
        S: dictionary
            Settings by short name (time_match, window_sec, stats_filebase, outdir, classes, period (start, end) [Epoch seconds] or
            None, ...), the output folder with a trailing slash.
    """
    g = config.get
    S = {
        "time_match": g("trackpcp_time_match", "prior"),
        "window_sec": float(g("trackpcp_window_sec", 3600.0)),
        "tolerance_sec": g("trackpcp_tolerance_sec", None),
        "stats_filebase": g("trackpcp_stats_filebase", g("mcsrobust_filebase", "mcs_tracks_final_")),
        "out_filebase": g("trackpcp_out_filebase", "trackpcp_tracks_"),
        "mask_varname": g("trackpcp_mask_varname", "cloudtracknumber"),
        "pixel_filebase": g("trackpcp_pixel_filebase", g("pixeltracking_filebase", "mcstrack_")),
        "pixel_time_format": g("trackpcp_pixel_time_format", "yyyymodd_hhmmss"),
        "class_varname": g("trackpcp_class_varname", "track_class"),
        "classes": g("trackpcp_classes", None),
        "class_priority": g("trackpcp_class_priority", None),
        "conv_varname": g("trackpcp_convective_varname", "convsf"),
        "conv_value": g("trackpcp_convective_value", 4),
        "stats": list(g("trackpcp_stats", ["mean", "median", "max", "p90", "p95", "p99"])),
        "precip": bool(g("trackpcp_precip", True)),
        "rain_thresh": float(g("trackpcp_rain_thresh", 2.0)),
        "heavy_thresh": float(g("trackpcp_heavy_thresh", 10.0)),
        "nmaxpf": int(g("trackpcp_nmaxpf", 3)),
        "pf_min_area": float(g("trackpcp_pf_min_area", 0.0)),
        "box_km": list(g("trackpcp_box_km", [15, 45, 99])),
        "accum_thresholds": list(g("trackpcp_accum_thresholds_mm", [25, 50, 100])),
        "cluster_thresh": float(g("trackpcp_cluster_thresh_mm", 50.0)),
        "pcp_thresh": float(g("trackpcp_pcp_thresh", 1.0)),
        "outdir": g("trackpcp_outdir", None) or config["stats_outpath"],
        "max_memory_gb": float(g("trackpcp_max_memory_gb", 300.0)),
        "cov_varname": g("trackpcp_coverage_varname", None),
        "lon_varname": g("trackpcp_lon_varname", "longitude"),
        "lat_varname": g("trackpcp_lat_varname", "latitude"),
        "files_per_task": int(g("trackpcp_files_per_task", 12)),
    }
    S["stats_prefix"] = g("trackpcp_stats_prefix", None) or str(g("trackpcp_data_varname", "var"))
    # optional sub-period of the tracking period (data records whose time is in it), 'YYYYMMDD.HHMM'
    S["period"] = None
    if g("trackpcp_start", None) is not None or g("trackpcp_end", None) is not None:
        from pyflextrkr.ft_utilities import get_basetime_from_string
        def date_string(v):                    # YAML reads an unquoted 20250513.0000 as a float
            """
            A date of the config as a string: YAML reads an unquoted 20250513.0000 as a float.

            Args:
                v: string or float
                    trackpcp_start or trackpcp_end.

            Returns:
                date: string 'YYYYMMDD.HHMM'
            """
            return f"{v:.4f}" if isinstance(v, float) else str(v)
        t0 = get_basetime_from_string(date_string(g("trackpcp_start", config["startdate"])))
        t1 = get_basetime_from_string(date_string(g("trackpcp_end", config["enddate"])))
        S["period"] = (float(t0), float(t1))
    if S["classes"] is not None:
        S["classes"] = [int(c) for c in S["classes"]]
    S["outdir"] = S["outdir"] if S["outdir"].endswith("/") else S["outdir"] + "/"
    return S


def stats_file_name(config, S):
    """
    The track statistics file of the run: the dense netCDF name (a row folder of the same name with .rows may be all there is).

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).

    Returns:
        path: string
    """
    return f"{config['stats_outpath']}{S['stats_filebase']}{config['startdate']}_{config['enddate']}.nc"


def track_precip_file(config, S):
    """
    Step 1 output: the track statistics with the new variables (the Parquet table has the same name with .parquet). The netCDF is
    only made if the statistics of the run exist as a dense netCDF file; with stats_format: rows (a row folder only) the Parquet
    table, which is a row table, is the output.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        S: dictionary
            Settings of the step (function settings).

    Returns:
        filename: string
    """
    return f"{S['outdir']}{S['out_filebase']}{config['startdate']}_{config['enddate']}.nc"


def pixel_accum_files(config, S):
    """
    Step 2 outputs: the pixel table, the metrics table (Parquet) and the grid file.

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).

    Returns:
        files: list of 3 strings
    """
    tag = f"{config['startdate']}_{config['enddate']}"
    return [f"{S['outdir']}trackpcp_pixels_{tag}.parquet", f"{S['outdir']}trackpcp_metrics_{tag}.parquet", f"{S['outdir']}trackpcp_grid.nc"]


def classmap_file(config, S, year=None, month=None):
    """
    Step 3 output: one file for the tracking period, or for one calendar month (year, month).

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).
        year: int (default: None)
            Year of a monthly file; None: the file of the period.
        month: int (default: None)
            Month (1 to 12) of a monthly file.

    Returns:
        path: string
    """
    tag = f"{year}{int(month):02d}" if year is not None else f"{config['startdate']}_{config['enddate']}"
    return f"{S['outdir']}trackpcp_classmaps_{tag}.nc"


# Default of monthly_min_coverage: the fraction of a calendar month that the tracking period must cover for its trailing month to get a monthly file
MONTHLY_MIN_COVERAGE = 0.8


def months_of_period(config):
    """
    The calendar months that the tracking period [start_basetime, end_basetime) touches, without a trailing sliver of a month.

    A period that contains at least one complete calendar month (a campaign) ends with a month that it covers only partly when its end is not the
    first second of a month, e.g. 00:30 on 1 January after a year with --seam-offset-minutes 30 of the campaign generator, or a run that stops on
    15 June. A monthly file of such a trailing month is not representative of the month, so that month is left out when the period covers less
    than monthly_min_coverage of it (default MONTHLY_MIN_COVERAGE = 0.8: about 24 of 30 days; files missing inside the covered part do not count
    against it). Shorter periods (no complete month, e.g. the demos and tests of a few days) keep all the months they touch, and so does a first
    month that starts late (a run that starts mid-month).

    Args:
        config: dictionary
            Loaded config (start_basetime, end_basetime [Epoch seconds]; the end is not part of the period; optional monthly_min_coverage,
            a fraction 0 to 1, default MONTHLY_MIN_COVERAGE; 0 keeps every month).

    Returns:
        months: list of (year, month), in time order
    """
    import datetime
    logger = logging.getLogger(__name__)
    utc = datetime.timezone.utc
    t0 = datetime.datetime.fromtimestamp(float(config["start_basetime"]), utc)
    t1 = datetime.datetime.fromtimestamp(float(config["end_basetime"]), utc)

    def month_bounds(year, month):
        """
        First second of the month and of the next month (UTC).

        Args:
            year: int
            month: int
                1 to 12.

        Returns:
            start, end: datetime.datetime (UTC)
        """
        start = datetime.datetime(year, month, 1, tzinfo=utc)
        end = datetime.datetime(year + (month == 12), 1 if month == 12 else month + 1, 1, tzinfo=utc)
        return start, end

    # Every month that the period touches
    months, (y, m) = [], (t0.year, t0.month)
    while datetime.datetime(y, m, 1, tzinfo=utc) < t1:
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    # Leave out a trailing sliver when the period has at least one complete month
    min_coverage = float(config.get("monthly_min_coverage", MONTHLY_MIN_COVERAGE))
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(f"monthly_min_coverage must be between 0 and 1, not {min_coverage}")
    if len(months) > 1 and min_coverage > 0:
        n_complete = sum(1 for ym in months if month_bounds(*ym)[0] >= t0 and month_bounds(*ym)[1] <= t1)
        last_start, last_end = month_bounds(*months[-1])
        coverage = (min(t1, last_end) - last_start).total_seconds() / (last_end - last_start).total_seconds()
        if n_complete >= 1 and coverage < min_coverage:
            logger.warning(f"The period covers {coverage:.1%} of {months[-1][0]}-{months[-1][1]:02d} (less than monthly_min_coverage "
                           f"{min_coverage:g}): no monthly file for that month")
            months = months[:-1]
    return months


def trackpcp_step_list(config):
    """
    The steps of the pipeline step trackpcp.

    Args:
        config: dictionary
            Loaded config (optional trackpcp_steps, default [1, 2, 3]).

    Returns:
        steps: list of int
            Sorted unique steps, each 1, 2 or 3.

    Raises:
        ValueError: a value other than 1, 2, 3, or an empty list.
    """
    steps = [int(v) for v in config.get("trackpcp_steps", None) or [1, 2, 3]]
    if not steps or any(v not in (1, 2, 3) for v in steps):
        raise ValueError(f"trackpcp_steps must be a list of 1, 2 and 3, not {config.get('trackpcp_steps')!r}")
    return sorted(set(steps))


def classmaps_by(config):
    """
    How the class maps of step 3 are split.

    Args:
        config: dictionary
            Loaded config (optional trackpcp_classmaps_by: 'period', the default, one class-map file; or 'month', one file per calendar month).

    Returns:
        by: string
            'period' or 'month'.

    Raises:
        ValueError: any other value.
    """
    by = config.get("trackpcp_classmaps_by", "period")
    if by not in ("period", "month"):
        raise ValueError(f"trackpcp_classmaps_by must be 'period' or 'month', not {by!r}")
    return by


def expected_outputs(config):
    """
    The files that the steps of trackpcp_steps make (what the output check of the pipeline step asks for).

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings
    """
    S = settings(config)
    files = []
    for step in trackpcp_step_list(config):
        if step == 1:
            nc = track_precip_file(config, S)
            files += ([nc] if os.path.isfile(stats_file_name(config, S)) else []) + [nc[:-3] + ".parquet"]
        elif step == 2:
            files += pixel_accum_files(config, S)
        elif classmaps_by(config) == "month":
            files += [classmap_file(config, S, y, m) for y, m in months_of_period(config)]
        else:
            files.append(classmap_file(config, S))
    return files


def _pixel_files(config, S):
    """
    The pixel-level files of the tracking period, in time order.

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).

    Returns:
        files: list of strings
        basetimes: numpy array of float
            Epoch seconds of the files (from their names).
    """
    files, basetimes, _, _ = subset_files_timerange(
        config["pixeltracking_outpath"], S["pixel_filebase"], config["start_basetime"], config["end_basetime"],
        time_format=S["pixel_time_format"])
    order = np.argsort(basetimes, kind="stable")
    return [files[i] for i in order], np.asarray(basetimes, dtype=float)[order]


def open_tracks(config, S):
    """
    Open the track statistics file (dense netCDF or row folder): the base times and the class information. Exits (status 1) if
    the file does not exist.

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).

    Returns:
        T: dictionary
            ds (the opened dataset of base_time, meanlon, meanlat and the class variable; the caller closes it), stats_file, basetime
            [ntracks, ntimes] (Epoch seconds), ntracks, ntimes, class_lut (class per track number, index 0 unused) or class2d (class per
            track and time) or both None, class_values, class_names.
    """
    logger = logging.getLogger(__name__)
    stats_file = stats_file_name(config, S)
    if not stats_exists(stats_file):
        logger.critical(f"{stats_file} not found. Tracking will now exit.")
        sys.exit(1)
    cv = S["class_varname"]
    # Dense netCDF file (lazy) or row folder (rebuilt as dense arrays of the variables used here)
    ds = load_trackstats(stats_file, variables=["base_time", "meanlon", "meanlat"] + ([cv] if cv else []), fragments=False,
                         mask_and_scale=False, decode_times=False)
    basetime = ds["base_time"].values.astype(float)
    ntracks, ntimes = basetime.shape
    T = {"ds": ds, "stats_file": stats_file, "basetime": basetime, "ntracks": ntracks, "ntimes": ntimes,
         "class_lut": None, "class2d": None, "class_values": None, "class_names": None}
    if cv and cv in ds:
        var = ds[cv]
        vals = var.values
        fill = var.attrs.get("_FillValue", -9999)
        valid = np.isfinite(vals) & (vals != fill)
        class_values, class_names = class_info(vals[valid], var.attrs.get("long_name"), S["classes"])
        T["class_values"], T["class_names"] = class_values, class_names
        if vals.ndim == 1:
            lut = np.zeros(ntracks + 1, dtype=np.int16)
            lut[1:] = np.where(valid, vals, 0)
            T["class_lut"] = lut
        else:
            T["class2d"] = np.where(valid, vals, 0).astype(np.int16)
    else:
        if cv:
            logger.warning(f"class variable '{cv}' is not in {stats_file}: all tracked features are one group")
        if S["classes"]:
            logger.warning("trackpcp_classes is set but there is no class variable: ignored")
    return T


def select_basetime(T, S):
    """
    base_time with NaN where a (track, time) is not of a selected class.

    Args:
        T: dictionary
            Tracks of open_tracks.
        S: dictionary
            Settings of the step (classes: list of int or None = all).

    Returns:
        basetime: numpy array [ntracks, ntimes] of float
            Epoch seconds, NaN where not selected.
    """
    bt = T["basetime"]
    if not S["classes"]:
        return bt
    if T["class_lut"] is not None:
        keep = np.isin(T["class_lut"][1:], S["classes"])
        return np.where(keep[:, None], bt, np.nan)
    if T["class2d"] is not None:
        return np.where(np.isin(T["class2d"], S["classes"]), bt, np.nan)
    return bt


def plan_windows(config, S, T, source, pixel_files, pixel_bt, include_empty=False, period=None):
    """
    One task per data record: the pixel files of its window and the tracks that are present.

    Returns tasks (list of dict) and diagnostics. A task has window (index in the source), data_index, data_time,
    files, tracks (track numbers, int32), place_itime (time index at which each track's record is stored),
    pair_nsteps, class_at (2-D class variable only).

    Args:
        config: dictionary
            Dictionary containing config parameters.
        S: dictionary
            Settings of the step (function settings).
        T: object
            Track statistics (function open_tracks).
        source: object
            Data source (trackvar_io.open_data_source).
        pixel_files: list of strings
            Pixel-level files in time order.
        pixel_bt: np.ndarray
            Epoch time of the pixel-level files [s].
        include_empty: bool
            Also make tasks for the windows without tracks or pixel files (default False).
        period: tuple of 2 numbers
            Only the data times inside this range [Epoch seconds] (default: None = all).
    """
    logger = logging.getLogger(__name__)
    wstart, wend, closed = data_time_windows(source.times, S["time_match"], S["window_sec"], S["tolerance_sec"])
    bt_sel = select_basetime(T, S)
    pairs = match_pairs_to_windows(bt_sel, wstart, wend, closed)
    side = "right" if closed == "right" else "left"
    fa = np.searchsorted(pixel_bt, wstart, side=side)
    fb = np.searchsorted(pixel_bt, wend, side=side)
    tasks, n_nofile, n_pairs = [], 0, 0
    for w in range(len(source.times)):
        if period is not None:
            t = source.times[w]
            inside = (period[0] < t <= period[1]) if closed == "right" else (period[0] <= t < period[1])
            if not inside:
                continue
        it, jt = pairs[w]
        files = [pixel_files[i] for i in range(fa[w], fb[w])]
        if it.size == 0 and not include_empty:
            continue
        if it.size and not files:
            n_nofile += it.size
            if not include_empty:
                continue
        n_pairs += it.size
        task = {"window": w, "data_index": w, "data_time": float(source.times[w]), "files": files,
                "tracks": np.zeros(0, np.int32), "place_itime": np.zeros(0, np.int32), "pair_nsteps": np.zeros(0, np.int32)}
        if it.size:
            tracks, first, counts = np.unique(it, return_index=True, return_counts=True)   # it is sorted by track
            t_pair = T["basetime"][it, jt]
            if S["time_match"] == "prior":
                pick = first + counts - 1
            elif S["time_match"] == "after":
                pick = first
            else:
                diff = np.abs(t_pair - source.times[w])
                order = np.lexsort((diff, it))
                pick = order[np.r_[True, it[order][1:] != it[order][:-1]]]
            task["tracks"] = (tracks + 1).astype(np.int32)
            task["place_itime"] = jt[pick].astype(np.int32)
            task["pair_nsteps"] = counts.astype(np.int32)
            if T["class2d"] is not None:
                task["class_at"] = T["class2d"][tracks, jt[pick]]
        tasks.append(task)
    if n_nofile:
        logger.warning(f"{n_nofile} (track, time) pairs have no pixel file in their window and are left out")
    return tasks, {"n_pairs": n_pairs, "n_pairs_no_file": n_nofile}


def grid_step_lengths(lat, lon):
    """
    Lengths [km] of one grid step in x and in y at every pixel (ft_utilities.compute_grid_step_vectors).

    Args:
        lat, lon: np.ndarray (2D)
            Latitude and longitude of the grid [degrees].

    Returns:
        (lx, ly): tuple of np.ndarray (2D float32)
            km of one step in x and in y.
    """
    x_east, x_north, y_east, y_north = compute_grid_step_vectors(lat, lon)
    return np.hypot(x_east, x_north).astype(np.float32), np.hypot(y_east, y_north).astype(np.float32)


def build_static(config, S, T, source, pixel_files, extra=None):
    """
    Read-only data shared by all tasks: the grid, the pixel areas, the box sizes of the local metrics and the thresholds. Exits
    (status 1) if the grid of the data differs from the tracking grid.

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).
        T: dictionary
            Tracks of open_tracks.
        source: data source of open_data_source (grid_shape).
        pixel_files: list of strings
            Pixel-level files (the first one gives the grid).
        extra: dictionary (default: None)
            More entries for the result.

    Returns:
        static: dictionary
    """
    logger = logging.getLogger(__name__)
    with xr.open_dataset(pixel_files[0], decode_times=False, mask_and_scale=False) as dsp:
        lon = np.asarray(dsp[S["lon_varname"]].values, dtype=np.float64).squeeze()
        lat = np.asarray(dsp[S["lat_varname"]].values, dtype=np.float64).squeeze()
    if tuple(lon.shape) != tuple(source.grid_shape):
        logger.critical(f"data grid {tuple(source.grid_shape)} differs from the tracking grid {tuple(lon.shape)}: "
                        f"remap the data to the tracking grid first. Tracking will now exit.")
        sys.exit(1)
    area = get_pixel_area(config, lat, lon)
    pixel_length = float(np.sqrt(np.nanmean(area))) if np.ndim(area) else float(config["pixel_radius"])
    mean_area = float(np.nanmean(area)) if np.ndim(area) else float(area)
    dx = pixel_length
    static = {
        "source": source, "mask_varname": S["mask_varname"], "conv_varname": S["conv_varname"] or None,
        "cov_varname": S["cov_varname"] or None,
        "conv_value": S["conv_value"], "nlut": T["ntracks"] + 1, "class_lut": T["class_lut"],
        "class_values": S["classes"], "class_priority": S["class_priority"] or (
            T["class_values"] if T["class_values"] is not None else None),
        "pixel_area": area, "pixel_length": pixel_length, "window_sec": S["window_sec"], "stats": S["stats"],
        # shape statistics of the PFs in km from the local grid steps on lat/lon grids (2D pixel area: area_method latlon)
        "shape_km": bool(np.ndim(area)),
        "stats_prefix": S["stats_prefix"], "precip": S["precip"], "rain_thresh": S["rain_thresh"],
        "heavy_thresh": S["heavy_thresh"], "nmaxpf": S["nmaxpf"],
        "pf_min_npix": int(np.ceil(S["pf_min_area"] / mean_area)) if S["pf_min_area"] > 0 else 1,
        "lon": lon, "lat": lat,
        # (label, odd number of pixels) of the boxes of the local metrics, e.g. ("45km", 15)
        "boxes": [(f"{k:g}km", max(1, int(round(k / dx))) | 1) for k in S["box_km"]],
        "accum_thresholds": S["accum_thresholds"], "cluster_thresh": S["cluster_thresh"], "nx": lon.shape[1],
        "pcp_thresh": S["pcp_thresh"],
        # Minimum PF area [km^2]: per PF with its own mean pixel area on lat/lon grids (precip_features)
        "pf_min_area": float(S["pf_min_area"]) if S["pf_min_area"] > 0 else None,
        # Lat/lon grids: box sizes [km] and lengths of one grid step in x and y [km] for boxes of L km at each track
        # (trackpcp_func.local_box_sizes); None on uniform grids (square boxes of static["boxes"])
        "box_km": [(f"{k:g}km", float(k)) for k in S["box_km"]],
        "step_len": grid_step_lengths(lat, lon) if np.ndim(area) else None,
    }
    if extra:
        static.update(extra)
    return static


def _check_failures(failed, ntasks, what):
    """
    Log the failed tasks, and exit (status 1) if more than MAX_BAD_FRACTION of them failed.

    Args:
        failed: list
            The failed tasks.
        ntasks: int
            Number of tasks.
        what: string
            What the tasks are (for the messages), e.g. "windows".

    Returns:
        None
    """
    logger = logging.getLogger(__name__)
    if failed:
        logger.warning(f"{len(failed)} of {ntasks} {what} failed; their values are NaN / missing")
    if ntasks and len(failed) / ntasks > MAX_BAD_FRACTION:
        logger.critical(f"More than {MAX_BAD_FRACTION:.0%} of the {what} failed. Tracking will now exit.")
        sys.exit(1)


def _source_for(config, S, period=None):
    """
    Data source of the steps: the records of the tracking period, or of period = (start, end) [Epoch seconds] if given
    (a month of a year run does not list the data records of the whole year), with a margin of the time window.

    Args:
        config: dictionary
            Loaded config of the run.
        S: dictionary
            Settings of the step (settings(config)).
        period: tuple of 2 floats (default: None)
            (start, end) [Epoch seconds]; None: the tracking period.

    Returns:
        source: the data source of open_data_source.
    """
    margin = S["window_sec"] + (S["tolerance_sec"] or 0.0) + 1.0
    start, end = (config["start_basetime"], config["end_basetime"]) if period is None else period
    return open_data_source(config, start - margin, end + margin)


########################################################################################################################
# Step 1
########################################################################################################################
VAR_UNITS = {
    "total_rain": ("Sum of the rain rates of the pixels in the swath", "mm/h"),
    "conv_rain": ("Sum of the rain rates of the convective swath", "mm/h"),
    "strat_rain": ("Sum of the rain rates of the stratiform part of the swath", "mm/h"),
    "total_volrain": ("Volumetric rain rate of the swath: sum of rain rate x pixel area", "mm/h km^2"),
    "conv_volrain": ("Volumetric rain rate of the convective swath", "mm/h km^2"),
    "strat_volrain": ("Volumetric rain rate of the stratiform part of the swath", "mm/h km^2"),
    "total_rainvolume": ("Water volume that fell on the swath during the window", "10^6 m^3"),
    "conv_rainvolume": ("Water volume that fell on the convective swath during the window", "10^6 m^3"),
    "strat_rainvolume": ("Water volume that fell on the stratiform part of the swath during the window", "10^6 m^3"),
    "pcp_area": ("Area of the swath", "km^2"),
    "pcp_conv_area": ("Area of the convective swath", "km^2"),
    "pcp_strat_area": ("Area of the stratiform part of the swath", "km^2"),
    "total_heavyrain": ("Sum of the rain rates above the heavy-rain threshold", "mm/h"),
    "total_heavyvolrain": ("Volumetric rain rate above the heavy-rain threshold", "mm/h km^2"),
    "rainrate_heavyrain": ("Mean rain rate above the heavy-rain threshold", "mm/h"),
    "pcp_valid_frac": ("Fraction of the swath pixels with a valid data value", "unitless"),
    "pcp_nsteps": ("Number of tracking steps of the track in the window", "unitless"),
    "pcp_time": ("Valid time of the data record this row is for", "seconds since 1970-01-01"),
    "pf_npf": ("Number of precipitation features (PF) in the swath", "unitless"),
}


def _attrs(name, S, window_h):
    """
    The attributes (long_name, units, comments) of an output variable of the track statistics.

    Args:
        name: string
            Variable name.
        S: dictionary
            Settings of the step (stats_prefix, time_match, window_sec).
        window_h: float
            Time window [hour].

    Returns:
        attrs: dictionary
    """
    if name in VAR_UNITS:
        long_name, units = VAR_UNITS[name]
    elif name.startswith("pf_"):
        units = "km^2" if "area" in name else ("degrees" if ("lon" in name or "lat" in name or "orientation" in name) else (
            "unitless" if name in ("pf_skewness", "pf_aspectratio", "pf_eccentricity") else (
                "km" if ("axis" in name or "perimeter" in name) else "mm/h")))
        long_name = f"Precipitation feature statistic {name}"
    else:
        units = "same as the data variable (area: km^2, count: unitless)"
        long_name = f"Statistic of {S['stats_prefix']} in the swath: {name}"
    return {"long_name": long_name, "units": units,
            "comments": (f"Per tracking time; set only at the track's step nearest the data time in the window "
                         f"({S['time_match']}, {S['window_sec']:g} s), NaN at other steps. Swath, owner and convective "
                         f"swath definitions: pyflextrkr/trackpcp_func.py.")}


def _fill_block(itrack, itime, values, nrows, ntimes, dtype):
    """
    One block of a dense array: NaN with the record values set.

    Args:
        itrack: numpy array of int
            Track index of each record, relative to the first track of the block.
        itime: numpy array of int
            Time index of each record.
        values: numpy array [nrecords] or [nrecords, ncol]
            Record values.
        nrows: int
            Number of tracks of the block.
        ntimes: int
            Number of times.
        dtype: numpy dtype
            Data type of the block.

    Returns:
        block: numpy array [nrows, ntimes(, ncol)]
    """
    extra = values.shape[1:] if values.ndim == 2 else ()
    block = np.full((nrows, ntimes) + tuple(extra), np.nan, dtype=dtype)
    block[itrack, itime] = values
    return block


def dense_from_records(itrack, itime, values, ntracks, ntimes, rows_per_block=1024, dtype=np.float32):
    """
    Lazy dense (ntracks, ntimes[, ncol]) array of NaN with the record values set, built block by block when it is written (the
    sparse records stay small).

    Args:
        itrack: numpy array of int
            Track index of each record, sorted ascending.
        itime: numpy array of int
            Time index of each record.
        values: numpy array [nrecords] or [nrecords, ncol]
            Record values.
        ntracks: int
            Number of tracks.
        ntimes: int
            Number of times.
        rows_per_block: int (default: 1024)
            Tracks per block.
        dtype: numpy dtype (default: np.float32)
            Data type of the array.

    Returns:
        array: dask array [ntracks, ntimes(, ncol)]
    """
    extra = (values.shape[1],) if values.ndim == 2 else ()
    if ntracks == 0:
        return da.empty((0, ntimes) + extra, dtype=dtype)
    blocks = []
    for a in range(0, ntracks, rows_per_block):
        b = min(a + rows_per_block, ntracks)
        lo, hi = np.searchsorted(itrack, [a, b])
        blk = dask.delayed(_fill_block)(itrack[lo:hi] - a, itime[lo:hi], values[lo:hi], b - a, ntimes, dtype)
        blocks.append(da.from_delayed(blk, shape=(b - a, ntimes) + extra, dtype=dtype))
    return da.concatenate(blocks, axis=0)


def run_tasks(func, tasks, static, config, label, consume=None, retries=1):
    """
    Run the tasks of a step, in parallel (Dask, run_parallel >= 1) or serially, with a bounded number in flight.

    Args:
        func: callable
            The task function, func(task, static).
        tasks: list
            The tasks.
        static: dictionary
            Read-only data shared by all tasks (build_static).
        config: dictionary
            Loaded config (run_parallel).
        label: string
            Name of the tasks in the log.
        consume: callable (default: None)
            consume(i, result), called for each result as it arrives; None: the results are returned.
        retries: int (default: 1)
            Retries of a failed task.

    Returns:
        The return value of parallel_utils.run_bounded (the results, or None with consume, and the failed tasks).
    """
    run_parallel = config.get("run_parallel", 0)
    return run_bounded(func, tasks, static=static, run_parallel=1 if run_parallel >= 1 else 0, retries=retries,
                       label=label, consume=consume)


def compute_track_precip(config):
    """
    Step 1: statistics of the data inside every track at every data time, added to the track statistics file.

    Each data record is stored at one tracking step of each track present in its window (the step nearest the data time
    inside the window), NaN at the other steps; pcp_nsteps and pcp_time say how many steps the record covers and when
    it is valid. The same rows are written as a Parquet table (output file name with .parquet). The netCDF file is only made if
    the statistics of the run are a dense netCDF file; with stats_format: rows the Parquet table is the output.

    Returns the output file name (the netCDF name, also when only the Parquet table was written).

    Args:
        config: dictionary
            Dictionary containing config parameters.
    """
    logger = logging.getLogger(__name__)
    S = settings(config)
    t0 = time.time()
    logger.info("Track-matched statistics: reading the tracks and planning the windows")
    T = open_tracks(config, S)
    source = _source_for(config, S, S["period"])
    pixel_files, pixel_bt = _pixel_files(config, S)
    if source.nrecords == 0 or len(pixel_files) == 0:
        logger.critical(f"No data records ({source.nrecords}) or pixel files ({len(pixel_files)}) in the period. Exiting.")
        sys.exit(1)
    tasks, diag = plan_windows(config, S, T, source, pixel_files, pixel_bt, period=S["period"])
    static = build_static(config, S, T, source, pixel_files)
    ntracks, ntimes = T["ntracks"], T["ntimes"]
    n_valid = int(np.isfinite(select_basetime(T, S)).sum())
    logger.info(f"{ntracks} tracks, {n_valid} (track, time) pairs selected; {len(tasks)} windows with tracks "
                f"({diag['n_pairs']} pairs matched to windows, {n_valid - diag['n_pairs']} outside the data period); "
                f"{len(pixel_files)} pixel files, {source.nrecords} data records")

    results, failed = run_tasks(F.trackpcp_stats_window, tasks, static, config, "windows")
    _check_failures(failed, len(tasks), "windows")
    done = [i for i in range(len(tasks)) if results[i] is not None]
    if not done:
        logger.critical("No window finished. Tracking will now exit.")
        sys.exit(1)

    # sparse records, sorted by track
    itrack = np.concatenate([tasks[i]["tracks"].astype(np.int64) - 1 for i in done])
    itime = np.concatenate([tasks[i]["place_itime"].astype(np.int64) for i in done])
    data_time = np.concatenate([np.full(tasks[i]["tracks"].size, tasks[i]["data_time"]) for i in done])
    names = list(results[done[0]]["vars"].keys())
    values = {n: np.concatenate([results[i]["vars"][n] for i in done], axis=0) for n in names}
    o = np.argsort(itrack, kind="stable")
    itrack, itime, data_time = itrack[o], itime[o], data_time[o]
    values = {n: v[o] for n, v in values.items()}
    contested = sum(results[i]["diag"]["n_pixels_contested"] for i in done)
    npixels = sum(results[i]["diag"]["n_pixels"] for i in done)
    logger.info(f"{itrack.size} records; {contested} of {npixels} owner pixels of the windows were claimed by more than one track")

    # per-track totals
    totals = {}
    for name in ("total_rainvolume", "conv_rainvolume", "strat_rainvolume"):
        if name in values:
            fin = np.isfinite(values[name])
            tot = np.bincount(itrack[fin], weights=values[name][fin], minlength=ntracks)
            seen = np.bincount(itrack[fin], minlength=ntracks) > 0
            totals[f"track_{name}"] = np.where(seen, tot, np.nan).astype(np.float32)
    nwin = np.bincount(itrack, minlength=ntracks).astype(np.float32)
    totals["track_pcp_nwindows"] = np.where(nwin > 0, nwin, np.nan).astype(np.float32)
    if "total_rainvolume" in values:
        fin = np.isfinite(values["total_rainvolume"])
        mx = np.full(ntracks, -np.inf)
        np.maximum.at(mx, itrack[fin], values["total_rainvolume"][fin])
        totals["track_max_window_rainvolume"] = np.where(np.isfinite(mx), mx, np.nan).astype(np.float32)

    # the new variables only, built block by block when written; the output file starts as a copy of the input file
    # (a byte copy: the existing variables are not read and compressed again) and the new variables are appended to it
    tdim, timedim = config.get("tracks_dimname", "tracks"), config.get("times_dimname", "times")
    comp = dict(zlib=True, complevel=4, _FillValue=np.float32(np.nan), dtype="float32")
    encoding = {}
    window_h = S["window_sec"] / 3600.0
    dnew = xr.Dataset()
    for name in names:
        arr = values[name]
        if arr.ndim == 2 and name != "pf_npf":
            dnew[name] = ([tdim, timedim, "pf"], dense_from_records(itrack, itime, arr.astype(np.float32), ntracks, ntimes),
                          _attrs(name, S, window_h))
            encoding[name] = dict(comp, chunksizes=(min(512, ntracks), ntimes, arr.shape[1]))
        else:
            dnew[name] = ([tdim, timedim], dense_from_records(itrack, itime, arr.astype(np.float32), ntracks, ntimes),
                          _attrs(name, S, window_h))
            encoding[name] = dict(comp, chunksizes=(min(512, ntracks), ntimes))
    dnew["pcp_time"] = ([tdim, timedim], dense_from_records(itrack, itime, data_time, ntracks, ntimes, dtype=np.float64),
                        {"long_name": VAR_UNITS["pcp_time"][0], "units": VAR_UNITS["pcp_time"][1]})
    encoding["pcp_time"] = dict(comp, dtype="float64", _FillValue=np.nan, chunksizes=(min(512, ntracks), ntimes))
    for name, arr in totals.items():
        dnew[name] = ([tdim], arr, {"long_name": f"Track total of {name[6:]} over the data windows",
                                    "units": "10^6 m^3" if "volume" in name else "unitless"})
    dnew.attrs["trackpcp_time_match"] = S["time_match"]
    dnew.attrs["trackpcp_window_sec"] = S["window_sec"]
    dnew.attrs["trackpcp_data_path"] = str(config.get("trackpcp_data_path", ""))
    dnew.attrs["trackpcp_data_varname"] = str(config.get("trackpcp_data_varname", ""))
    dnew.attrs["trackpcp_classes"] = np.array(S["classes"] if S["classes"] else [], dtype=np.int32)
    dnew.attrs["trackpcp_n_windows_failed"] = len(failed)
    dnew.attrs["trackpcp_created_on"] = time.ctime(time.time())

    os.makedirs(S["outdir"], exist_ok=True)
    outfile = track_precip_file(config, S)
    if os.path.isfile(T["stats_file"]) and os.path.abspath(outfile) == os.path.abspath(T["stats_file"]):
        T["ds"].close()
        logger.critical(f"trackpcp output file {outfile} would overwrite input stats file {T['stats_file']}. "
                        f"Set a distinct trackpcp_out_filebase or trackpcp_outdir. Exiting.")
        sys.exit(1)
    if os.path.isfile(outfile):
        os.remove(outfile)
    T["ds"].close()
    if os.path.isfile(T["stats_file"]):
        logger.info(f"Writing {outfile}")
        shutil.copyfile(T["stats_file"], outfile)
        with dask.config.set(scheduler="threads"):
            dnew.to_netcdf(path=outfile, mode="a", format="NETCDF4", encoding=encoding)
    else:
        logger.info("The statistics are a row folder (stats_format: rows): no dense netCDF is made, the records are the Parquet table")

    # the same records as a Parquet table
    cols = {"track_number": (itrack + 1).astype(np.int32), "time_index": itime.astype(np.int32),
            "base_time": T["basetime"][itrack, itime], "data_time": data_time}
    for name in names:
        arr = values[name]
        if arr.ndim == 2 and name != "pf_npf":
            for k in range(arr.shape[1]):
                cols[f"{name}_{k + 1}"] = arr[:, k]
        else:
            cols[name] = arr
    df = pd.DataFrame(cols)
    pq_file = outfile[:-3] + ".parquet"
    df.to_parquet(pq_file, engine="pyarrow", compression="zstd", index=False)
    logger.info(f"{pq_file}: {len(df)} rows, {len(df.columns)} columns; {(time.time() - t0) / 60:.1f} min in total")
    return outfile


########################################################################################################################
# Step 2
########################################################################################################################
def compute_track_pixel_accum(config):
    """
    Step 2: accumulated depth [mm] at every pixel of every selected track over its lifetime, and per-track metrics.

    Writes (in outdir)
      trackpcp_pixels_START_END.parquet   long table sorted by track: track_number, pix_index (flat iy * nx + ix of the
                                          tracking grid), accum_mm, rate_mm_day (accum / lifetime in days), max_1h_mm
                                          (largest single-window depth), n_windows
      trackpcp_metrics_START_END.parquet  one row per track: times, duration, class, volume, maxima, areas above
                                          thresholds, local_depth_mm_<L>km (largest mean depth in a box of about L x L km),
                                          local_rate_mm_h_<L>km (largest box-mean hourly rain), cluster area / volume
      trackpcp_grid.nc                    latitude / longitude of the grid

    Args:
        config: dictionary
            Dictionary containing config parameters.
    """
    logger = logging.getLogger(__name__)
    S = settings(config)
    t0 = time.time()
    T = open_tracks(config, S)
    try:
        source = _source_for(config, S, S["period"])
        pixel_files, pixel_bt = _pixel_files(config, S)
        if source.nrecords == 0 or len(pixel_files) == 0:
            logger.critical(f"No data ({source.nrecords} records) or pixel files ({len(pixel_files)}) in the period. Exiting.")
            sys.exit(1)
        tasks, diag = plan_windows(config, S, T, source, pixel_files, pixel_bt, period=S["period"])
        static = build_static(config, S, T, source, pixel_files)
    finally:
        T["ds"].close()
    ntracks = T["ntracks"]
    nx = static["nx"]
    logger.info(f"Pixel accumulation: {len(tasks)} windows, classes {S['classes'] or 'all'}, boxes {static['boxes']}")

    merged = None
    local = {label: np.full(ntracks + 1, -np.inf) for label, _ in static["boxes"]}
    buffer = []
    stats = {"contested": 0}

    def reduce_buffer():
        """
        Merge the buffered accumulations of the windows into the running total (merged) and empty the buffer.

        Returns:
            None
        """
        nonlocal merged, buffer
        merged = F.merge_accumulations(([merged] if merged is not None else []) + buffer)
        buffer = []

    def consume(i, res):
        """
        Add the result of one window: buffer its accumulation (merged every 48 windows), keep the largest local rate per track and count
        the contested pixels.

        Args:
            i: int
                Task index.
            res: dictionary
                Result of the window task.

        Returns:
            None
        """
        buffer.append({"trk": res["trk"], "pix": res["pix"], "depth": res["depth"]})
        for label, _ in static["boxes"]:
            np.maximum.at(local[label], res["local_tracks"], res["local_rate"][label])
        stats["contested"] += res["n_pixels_contested"]
        if len(buffer) >= 48:
            reduce_buffer()

    _, failed = run_tasks(F.trackpcp_accum_window, tasks, static, config, "windows", consume=consume)
    _check_failures(failed, len(tasks), "windows")
    reduce_buffer()
    if merged is None or merged["trk"].size == 0:
        logger.critical("No pixel accumulations. Exiting.")
        sys.exit(1)
    logger.info(f"{merged['trk'].size} (track, pixel) rows for {np.unique(merged['trk']).size} tracks; "
                f"{stats['contested']} owner pixels were claimed by more than one track")

    # metrics, in blocks of tracks
    tr_u, first = np.unique(merged["trk"], return_index=True)
    offsets = np.r_[first, merged["trk"].size]
    block = 2000
    mtasks = []
    for a in range(0, tr_u.size, block):
        b = min(a + block, tr_u.size)
        mtasks.append({"tracks": tr_u[a:b], "offsets": offsets[a:b + 1] - offsets[a],
                       "pix": merged["pix"][offsets[a]:offsets[b]], "accum": merged["accum"][offsets[a]:offsets[b]]})
    mres, mfailed = run_tasks(F.trackpcp_metrics_block, mtasks, static, config, "track blocks")
    _check_failures(mfailed, len(mtasks), "track blocks")
    metrics = {"track_number": np.concatenate([r["tracks"] for r in mres if r is not None])}
    for name in mres[[i for i, r in enumerate(mres) if r is not None][0]]["metrics"]:
        metrics[name] = np.concatenate([r["metrics"][name] for r in mres if r is not None])
    mdf = pd.DataFrame(metrics)
    for label, _ in static["boxes"]:
        rate = local[label][mdf["track_number"].values]
        mdf[f"local_rate_mm_h_{label}"] = np.where(np.isfinite(rate), rate, np.nan).astype(np.float32)
    # track information
    ds = T["ds"]
    idx = mdf["track_number"].values - 1
    bt = T["basetime"]
    with np.errstate(all="ignore"):
        first_t = np.nanmin(bt[idx], axis=1)
        last_t = np.nanmax(bt[idx], axis=1)
    mdf["start_time"] = first_t
    mdf["end_time"] = last_t
    duration_h = (last_t - first_t) / 3600.0 + float(config.get("datatimeresolution", 0.0))
    mdf["duration_h"] = duration_h.astype(np.float32)
    if T["class_lut"] is not None:
        mdf["class_value"] = T["class_lut"][mdf["track_number"].values]
    for name, col in (("meanlon", "start_lon"), ("meanlat", "start_lat")):
        if name in ds:
            mdf[col] = ds[name].values[idx, 0].astype(np.float32)
    # rate per pixel over the track lifetime (days)
    days = pd.Series(duration_h / 24.0, index=mdf["track_number"].values)
    rate_mm_day = merged["accum"] / days.reindex(merged["trk"]).values.astype(np.float32)
    os.makedirs(S["outdir"], exist_ok=True)
    pix_file, met_file, grid_file = pixel_accum_files(config, S)
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({
        "track_number": merged["trk"].astype(np.int32), "pix_index": merged["pix"].astype(np.int32),
        "accum_mm": merged["accum"].astype(np.float32), "rate_mm_day": rate_mm_day.astype(np.float32),
        "max_1h_mm": merged["max_1h"].astype(np.float32), "n_windows": merged["nwin"].astype(np.int16)})
    ny = static["lon"].shape[0]
    meta = {b"grid_ny": str(ny).encode(), b"grid_nx": str(nx).encode(),
            b"pix_index": b"flat index iy * nx + ix on the tracking grid (row-major)",
            b"accum_mm": b"depth accumulated over the track lifetime, one owner per pixel and window",
            b"rate_mm_day": b"accum_mm / track lifetime in days",
            b"window": f"{S['time_match']} {S['window_sec']:g} s".encode()}
    table = table.replace_schema_metadata(meta)
    pq.write_table(table, pix_file, compression="zstd", row_group_size=1_000_000)
    mdf.to_parquet(met_file, engine="pyarrow", compression="zstd", index=False)
    xr.Dataset({"latitude": (["y", "x"], static["lat"]), "longitude": (["y", "x"], static["lon"])}).to_netcdf(grid_file)
    logger.info(f"{pix_file}, {met_file}: {len(mdf)} tracks; {(time.time() - t0) / 60:.1f} min in total")
    return pix_file, met_file


def track_pixels_to_map(df, track_number, ny, nx, column="accum_mm"):
    """
    2-D map (ny, nx) of one track's pixel values from the long table (rows of that track).

    Args:
        df: pandas DataFrame
            Pixel table (track_number, pix_index and the value column).
        track_number: int
            Track number.
        ny, nx: int
            Grid size.
        column: string (default: "accum_mm")
            The value column.

    Returns:
        map: numpy array [ny, nx] of float32 (NaN outside the track).
    """
    rows = df[df["track_number"] == track_number] if "track_number" in df else df
    out = np.full(ny * nx, np.nan, dtype=np.float32)
    out[rows["pix_index"].values] = rows[column].values
    return out.reshape(ny, nx)


########################################################################################################################
# Step 3
########################################################################################################################
def compute_class_maps(config, year=None, month=None, outfile=None, tracks=None):
    """
    Step 3: accumulated precipitation (mm), feature counts and precipitation counts per class on the grid, for the
    tracking period of the config (or one calendar month of it).

    Output NetCDF with dimension class (coordinates class_value, class_name) and y, x.

    Args:
        config: dictionary
            Loaded config with the trackpcp_* keys.
        year, month: int (default: None)
            One calendar month of the tracking period (both or none).
        outfile: string (default: None)
            Output file (default: classmap_file, in trackpcp_outdir).
        tracks: dictionary (default: None)
            The opened tracks (open_tracks) of a previous call, to make several months from one reading of the statistics.

    Returns:
        outfile: string
    """
    logger = logging.getLogger(__name__)
    S = settings(config)
    t0 = time.time()
    owns_tracks = tracks is None
    T = tracks if tracks is not None else open_tracks(config, S)
    try:
        pixel_files, pixel_bt = _pixel_files(config, S)
        period = S["period"] or (float(config["start_basetime"]), float(config["end_basetime"]))
        if year is not None and month is not None:
            import calendar
            import datetime
            m0 = calendar.timegm(datetime.datetime(int(year), int(month), 1).timetuple())
            ny_, nm_ = (int(year) + (int(month) == 12), 1 if int(month) == 12 else int(month) + 1)
            m1 = calendar.timegm(datetime.datetime(ny_, nm_, 1).timetuple())
            # the part of the month that is inside the period (a run of two days has two days of May, not 744 windows)
            period = (max(float(m0), period[0]), min(float(m1), period[1]))
            if period[0] >= period[1]:
                raise ValueError(f"{year}-{int(month):02d} is outside the tracking period of the config ({config['startdate']} to {config['enddate']})")
        source = _source_for(config, S, period)          # only the data records of the period (one month of a year run)
        if source.nrecords == 0 or len(pixel_files) == 0:
            logger.critical(f"Class maps: no data ({source.nrecords} records) or pixel files ({len(pixel_files)}) in the period. Exiting.")
            sys.exit(1)
        tasks, diag = plan_windows(config, S, T, source, pixel_files, pixel_bt, include_empty=True, period=period)
        if T["class_values"] is None:
            class_values, class_names = [1], ["all"]
            extra = {"class_lut": np.where(np.arange(T["ntracks"] + 1) > 0, 1, 0).astype(np.int16)}
        else:
            class_values, class_names = T["class_values"], T["class_names"]
            extra = {}
        static = build_static(config, S, T, source, pixel_files, extra={"class_values": class_values, **extra})
    finally:
        if owns_tracks:
            T["ds"].close()
    ny, nx = static["lon"].shape
    ncls = len(class_values)
    nwindows = len(tasks)
    logger.info(f"Class maps: {nwindows} windows, classes {dict(zip(class_values, class_names))}")
    nblocks = int(config.get("trackpcp_nblocks", config.get("nprocesses", 8)))
    nblocks = max(1, min(nblocks, max(1, nwindows)))
    edges = np.linspace(0, nwindows, nblocks + 1).astype(int)
    btasks = [{"windows": tasks[edges[k]:edges[k + 1]]} for k in range(nblocks) if edges[k + 1] > edges[k]]

    npix = ny * nx
    acc = {
        "nwindows": 0, "contested": 0,
        "precip": np.zeros((ncls, npix), dtype=np.float64),
        "cloud_count": np.zeros((ncls, npix), dtype=np.int32),
        "precip_count": np.zeros((ncls, npix), dtype=np.int32),
        "total_precip": np.zeros(npix, dtype=np.float64),
        "total_precip_count": np.zeros(npix, dtype=np.int32),
    }
    if static.get("conv_varname"):
        acc["precip_conv"] = np.zeros((ncls, npix), dtype=np.float64)
        acc["precip_strat"] = np.zeros((ncls, npix), dtype=np.float64)
    if static.get("cov_varname"):
        acc["precip_uncovered"] = np.zeros(npix, dtype=np.float64)

    def consume(i, res):
        """
        Add the result of one task to the class maps (acc): the counts of windows and contested pixels, and the sums of the arrays.

        Args:
            i: int
                Task index.
            res: dictionary or None
                Result of the task (None: nothing to add).

        Returns:
            None
        """
        if res is None:
            return
        for k, v in res.items():
            if k == "nwindows":
                acc["nwindows"] += v
            elif k == "n_pixels_contested":
                acc["contested"] += v
            else:
                if k not in acc:
                    acc[k] = np.zeros_like(v)
                acc[k] += v

    _, failed = run_tasks(F.trackpcp_classmap_block, btasks, static, config, "blocks", consume=consume, retries=1)
    _check_failures(failed, len(btasks), "blocks")
    n = acc["nwindows"]
    shape3 = (ncls, ny, nx)
    ds = xr.Dataset(coords={"class": np.arange(ncls), "class_value": ("class", np.array(class_values, dtype=np.int32)),
                            "class_name": ("class", np.array(class_names)), "y": np.arange(ny), "x": np.arange(nx)})
    ds["latitude"] = (["y", "x"], static["lat"])
    ds["longitude"] = (["y", "x"], static["lon"])
    ds["precip"] = (["class", "y", "x"], acc["precip"].reshape(shape3).astype(np.float32),
                    {"long_name": "Precipitation accumulated while the pixel is in a feature of the class", "units": "mm"})
    ds["cloud_count"] = (["class", "y", "x"], acc["cloud_count"].reshape(shape3).astype(np.int32),
                         {"long_name": "Number of data windows in which the pixel is in a feature of the class",
                          "units": "windows"})
    ds["precip_count"] = (["class", "y", "x"], acc["precip_count"].reshape(shape3).astype(np.int32),
                          {"long_name": f"Number of windows with precipitation >= {S['pcp_thresh']:g} mm/h in the class",
                           "units": "windows"})
    if "precip_conv" in acc:
        ds["precip_conv"] = (["class", "y", "x"], acc["precip_conv"].reshape(shape3).astype(np.float32),
                             {"long_name": "Precipitation in the convective swath of the class", "units": "mm"})
        ds["precip_strat"] = (["class", "y", "x"], acc["precip_strat"].reshape(shape3).astype(np.float32),
                              {"long_name": "Precipitation in the stratiform part of the swath of the class", "units": "mm"})
    ds["total_precip"] = (["y", "x"], acc["total_precip"].reshape(ny, nx).astype(np.float32),
                          {"long_name": "Total precipitation", "units": "mm"})
    ds["total_precip_count"] = (["y", "x"], acc["total_precip_count"].reshape(ny, nx).astype(np.int32),
                                {"long_name": f"Number of windows with precipitation >= {S['pcp_thresh']:g} mm/h",
                                 "units": "windows"})
    if static.get("cov_varname"):
        ds["precip_uncovered"] = (["y", "x"], acc["precip_uncovered"].reshape(ny, nx).astype(np.float32),
                                  {"long_name": f"Precipitation where {static['cov_varname']} has no value in any step of the window "
                                                "(outside the coverage of the tracking input)", "units": "mm"})
    ds["ntimes"] = ((), np.int32(n), {"long_name": "Number of data windows in the period", "units": "windows"})
    ds.attrs.update({"title": "Precipitation by tracked feature class", "time_match": S["time_match"],
                     "window_sec": S["window_sec"], "pcp_thresh_mm_h": S["pcp_thresh"],
                     "class_variable": S["class_varname"] or "none",
                     "owner_rule": "one owner per pixel and window: best class, most steps, lowest track number",
                     "n_pixels_contested": int(acc.get("contested", 0)), "n_blocks_failed": len(failed),
                     "created_on": time.ctime(time.time())})
    os.makedirs(S["outdir"], exist_ok=True)
    if outfile is None:
        outfile = classmap_file(config, S, year, month)
    enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars if ds[v].ndim >= 2}
    ds.to_netcdf(outfile, mode="w", format="NETCDF4", encoding=enc)
    logger.info(f"{outfile}: {n} windows, {(time.time() - t0) / 60:.1f} min")
    return outfile


def compute_class_maps_monthly(config):
    """
    Step 3 for every calendar month of the tracking period: one trackpcp_classmaps_<YYYYMM>.nc each, the statistics of the tracks
    are read once (a year run has millions of tracks).

    Args:
        config: dictionary
            Loaded config with the trackpcp_* keys.

    Returns:
        files: list of strings, the class-map files in time order
    """
    S = settings(config)
    tracks = open_tracks(config, S)
    return [compute_class_maps(config, year=y, month=m, tracks=tracks) for y, m in months_of_period(config)]


def trackpcp_driver(config):
    """
    The pipeline step trackpcp (run_mcs_radar3d.py, run_trackpcp: True): the steps of trackpcp_steps (default 1, 2, 3) with the
    keys trackpcp_* of the config, on the finished tracking. Step 3 makes one file for the period, or one per calendar month with
    trackpcp_classmaps_by: month. Uses the Dask client of the run (config run_parallel).

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings, the files that the steps wrote (expected_outputs)
    """
    steps = trackpcp_step_list(config)
    classmaps_by(config)                              # a typo stops here, before step 1 has run for an hour
    if 1 in steps:
        compute_track_precip(config)
    if 2 in steps:
        compute_track_pixel_accum(config)
    if 3 in steps:
        if classmaps_by(config) == "month":
            compute_class_maps_monthly(config)
        else:
            compute_class_maps(config)
    return expected_outputs(config)
