"""
Rain rate matched to convective cell tracks (pipeline step `cellpcp` of run_celltracking.py, after trackstats and mapfeature).

For every track at every time the rain rate of the same time (e.g. 5-minute data) is measured inside the cell mask of the pixel-level
file. It follows the MCS step trackpcp (trackpcp_driver.py: own data source, matched in time, statistics per track) without what hourly data
need: here one rain field belongs to one tracking time, so there is no window, no swath and no owner rule (a pixel has one track number).

Output: a row-statistics folder <stats_outpath><cellpcp_out_filebase><startdate>_<enddate>.rows (docs/rowstats.md), one row per (track, time) with
all variables of the cell statistics file and the rain variables below; read it with pyflextrkr.rowstats.load_trackstats. The dense
trackstats_*.nc is not changed.

    rain_mean, rain_max, rain_p95, rain_p99   [mm/h]       over all pixels of the mask with a valid rain rate, pixels without rain included
    rain_volume                               [mm/h km^2]  sum of rain rate x pixel area (1 mm/h km^2 = 1000 m^3/h)
    rain_area                                 [km^2]       area of the pixels with rain rate > cellpcp_rain_thresh
    rain_mask_area                            [km^2]       area of the mask
    rain_valid_frac                           [1]          fraction of the mask pixels with a valid rain rate
    track_rain_volume (per track)             [10^6 m^3]   rain_volume x time step, summed over the life of the track

Config keys (all optional but run_cellpcp)

    run_cellpcp                 default False; the step needs trackstats_*.nc (trackstats_dense_netcdf: 1) and the pixel files
    cellpcp_mask_varname        default 'conv_mask_inflated': the expanded cell mask used for the tracking; 'conv_mask' = the cell before the
                                expansion (the mask of cell_area). Any pixel-file variable: the mask is where it is > 0
    cellpcp_track_varname       default 'tracknumber'
    cellpcp_rain_thresh         default 0.1 [mm/h], for rain_area
    cellpcp_stats               default [mean, max, p95, p99]; also median, min, std, count, sum, any pNN
    cellpcp_valid_min           default 0.0 [mm/h]: lower values are missing data (special values such as -1, -3)
    cellpcp_time_tolerance_sec  default half the tracking time step: a larger time difference is no match
    cellpcp_data_path, _filebase, _time_format, _subdir_format    default: the input files of the tracking (clouddata_path, databasename, ...)
    cellpcp_data_varname        default 'PrecipRate'
    cellpcp_data_scale          default 1.0 (factor to mm/h)
    cellpcp_out_filebase        default 'trackstats_rain_'
"""
import logging
import os
import shutil
import sys
import time

import numpy as np
import xarray as xr

from pyflextrkr.ft_utilities import get_pixel_area, match_pairs_to_files, subset_files_timerange
from pyflextrkr.parallel_utils import run_bounded
from pyflextrkr.rowstats import dense_to_rows, load_trackstats, stats_exists, write_rows
from pyflextrkr.trackpcp_func import group_by_track, parse_stat, reduce_by_track
from pyflextrkr.trackvar_io import NetCDFFileSource

MAX_BAD_FRACTION = 0.05     # the step stops when more than this fraction of the times has no rain data or failed


def settings(config):
    """
    The cellpcp_* keys with their defaults.

    Args:
        config: dictionary
            Loaded config.

    Returns:
        S: dictionary
            Settings of the step (see the module docstring).
    """
    g = config.get
    S = {
        "mask_varname": g("cellpcp_mask_varname", "conv_mask_inflated"),
        "track_varname": g("cellpcp_track_varname", "tracknumber"),
        "rain_thresh": float(g("cellpcp_rain_thresh", 0.1)),
        "stats": list(g("cellpcp_stats", ["mean", "max", "p95", "p99"])),
        "valid_min": float(g("cellpcp_valid_min", 0.0)),
        "tolerance": float(0.5 * float(config["datatimeresolution"]) * 3600.0
                           if g("cellpcp_time_tolerance_sec", None) is None else g("cellpcp_time_tolerance_sec")),
        "path": g("cellpcp_data_path", None) or config["clouddata_path"],
        "filebase": g("cellpcp_data_filebase", None) or config["databasename"],
        "time_format": g("cellpcp_data_time_format", None) or config["time_format"],
        "subdir_format": g("cellpcp_data_subdir_format", g("clouddata_subdir_format", None)),
        "varname": g("cellpcp_data_varname", "PrecipRate"),
        "scale": float(g("cellpcp_data_scale", 1.0)),
        "out_filebase": g("cellpcp_out_filebase", "trackstats_rain_"),
    }
    # An unknown statistic stops here, before the files are read
    for name in S["stats"]:
        parse_stat(name)
    return S


def output_folder(config):
    """
    Name of the output row folder of a config.

    Args:
        config: dictionary
            Loaded config (stats_outpath, startdate, enddate and the cellpcp_* keys).

    Returns:
        folder: string
    """
    return f"{config['stats_outpath']}{settings(config)['out_filebase']}{config['startdate']}_{config['enddate']}.rows"


def rain_stats_in_masks(tracknumber, mask, rain, area, tracks, stats, rain_thresh):
    """
    Rain statistics inside the mask of every track at one time.

    Args:
        tracknumber: np.array int (ny, nx)
            Track number of every pixel (0 = none).
        mask: np.array (ny, nx)
            The pixels that are used: > 0.
        rain: np.array float32 (ny, nx)
            Rain rate [mm/h], NaN = missing.
        area: float or np.array (ny, nx)
            Pixel area [km^2].
        tracks: np.array int (ntr,)
            Track numbers that are asked for, sorted.
        stats: list of strings
            Statistics of trackpcp_func.parse_stat.
        rain_thresh: float
            rain_area is the area of the pixels with a rain rate above it [mm/h].

    Returns:
        out: dictionary {name: np.array float32 (ntr,)}, NaN for a track without a mask pixel or without valid rain
    """
    ntr = len(tracks)
    nan = np.full(ntr, np.nan, dtype=np.float32)
    out = {f"rain_{s}": nan.copy() for s in stats}
    out.update({name: nan.copy() for name in ("rain_volume", "rain_area", "rain_mask_area", "rain_valid_frac")})
    # Pixels of the mask with a track number, grouped by track
    flat = tracknumber.ravel()
    pix = np.flatnonzero((flat > 0) & (np.ravel(mask) > 0))
    trk_s, pix_s, conv_s, starts, ends = group_by_track(flat[pix], pix, np.zeros(pix.size, dtype=bool))
    if starts.size == 0:
        return out
    found = trk_s[starts]
    pos = np.minimum(np.searchsorted(tracks, found), ntr - 1)
    keep = tracks[pos] == found
    # Distribution statistics (shared with trackpcp)
    values = reduce_by_track(trk_s, pix_s, conv_s, starts, ends, rain.ravel(), np.ravel(area) if np.ndim(area) else area, stats, False)
    for s in stats:
        out[f"rain_{s}"][pos[keep]] = values[("", s)][keep]
    # Sums over the pixels: volume = rate x area, area above the threshold, mask area, valid pixels
    r = rain.ravel()[pix_s].astype(np.float64)
    a = np.ravel(area)[pix_s].astype(np.float64) if np.ndim(area) else np.full(r.size, float(area))
    valid = np.isfinite(r)
    rate = np.where(valid, r, 0.0)
    nvalid = np.add.reduceat(valid.astype(np.int64), starts)
    sums = {"rain_volume": np.add.reduceat(rate * a, starts), "rain_area": np.add.reduceat(np.where(rate > rain_thresh, a, 0.0), starts)}
    for name, v in sums.items():
        out[name][pos[keep]] = np.where(nvalid > 0, v, np.nan)[keep]
    out["rain_mask_area"][pos[keep]] = np.add.reduceat(a, starts)[keep]
    out["rain_valid_frac"][pos[keep]] = (nvalid / (ends - starts))[keep]
    return out


def cellpcp_time(task, static):
    """
    Worker: rain statistics of the tracks of one pixel-level file.

    Args:
        task: dictionary
            pixel_file (string), data_index (record of the rain source), tracks (sorted track numbers at this time).
        static: dictionary
            source (trackvar_io source), area, and the settings S.

    Returns:
        out: dictionary {name: np.array float32}, see rain_stats_in_masks
    """
    S = static["S"]
    with xr.open_dataset(task["pixel_file"], decode_times=False, mask_and_scale=False) as ds:
        tracknumber = np.nan_to_num(np.asarray(ds[S["track_varname"]].values).squeeze()).astype(np.int64)
        mask = np.asarray(ds[S["mask_varname"]].values).squeeze()
    rain = static["source"].read(task["data_index"])
    if rain.shape != tracknumber.shape:
        raise ValueError(f"rain grid {rain.shape} differs from the tracking grid {tracknumber.shape}")
    # Special values (e.g. -1, -3) are missing data
    rain = np.where(rain >= S["valid_min"], rain, np.nan)
    return rain_stats_in_masks(tracknumber, np.nan_to_num(mask), rain, static["area"], task["tracks"], S["stats"], S["rain_thresh"])


def variable_attrs(S):
    """
    Attributes of the output variables.

    Args:
        S: dictionary, settings(config)

    Returns:
        attrs: function name -> dictionary (long_name, units, comments)
    """
    where = f"mask: {S['mask_varname']} > 0 of the track; data: {S['varname']} at the tracking time"
    table = {
        "rain_volume": ("Rain volume rate: sum of rain rate x pixel area", "mm/h km^2"),
        "rain_area": (f"Area with rain rate > {S['rain_thresh']:g} mm/h", "km^2"),
        "rain_mask_area": ("Area of the mask used for the rain statistics", "km^2"),
        "rain_valid_frac": ("Fraction of the mask pixels with a valid rain rate", "unitless"),
        "rain_count": ("Number of mask pixels with a valid rain rate", "unitless"),
        "rain_sum": ("Sum of the rain rates of the mask pixels", "mm/h"),
    }

    def attrs(name):
        """
        The attributes of an output variable (long_name, units, comments).

        Args:
            name: string
                Variable name (rain_*).

        Returns:
            attrs: dictionary
        """
        long_name, units = table.get(name, (f"Rain rate in the cell mask: {name[5:]} (pixels without rain included)", "mm/h"))
        return {"long_name": long_name, "units": units, "comments": where}
    return attrs


def cellpcp_driver(config):
    """
    The pipeline step cellpcp: match the rain rate to the cell tracks and write the row-statistics folder.

    Args:
        config: dictionary
            Loaded config; run_parallel >= 1 uses the Dask client of the run.

    Returns:
        folder: string
            Output row folder.
    """
    logger = logging.getLogger(__name__)
    t0 = time.time()
    S = settings(config)
    trackstats_filebase = config.get("trackstats_filebase", "trackstats_")
    stats_file = f"{config['stats_outpath']}{trackstats_filebase}{config['startdate']}_{config['enddate']}.nc"
    if not stats_exists(stats_file):
        logger.critical(f"{stats_file} (or .rows folder) not found (cellpcp needs trackstats_dense_netcdf: 1 or stats_format: rows). Tracking will now exit.")
        sys.exit(1)

    # Tracks, pixel files and rain records of the period (accepts dense .nc or .rows folder)
    ds = load_trackstats(stats_file, mask_and_scale=False, decode_times=False).load()
    ds.close()
    tdim, timedim = config.get("tracks_dimname", "tracks"), config.get("times_dimname", "times")
    ntracks, ntimes = ds.sizes[tdim], ds.sizes[timedim]
    pixel_files, pixel_time, _, _ = subset_files_timerange(
        config["pixeltracking_outpath"], config["pixeltracking_filebase"], config["start_basetime"], config["end_basetime"])
    source = NetCDFFileSource(
        S["path"], S["filebase"], time_format=S["time_format"], varname=S["varname"], subdir_format=S["subdir_format"],
        start_basetime=config["start_basetime"] - S["tolerance"], end_basetime=config["end_basetime"] + S["tolerance"], scale=S["scale"])
    if len(pixel_files) == 0 or source.nrecords == 0:
        logger.critical(f"cellpcp: {len(pixel_files)} pixel files, {source.nrecords} rain records in the period. Tracking will now exit.")
        sys.exit(1)

    # One task per pixel file: the (track, time) entries at its time and the nearest rain record
    pixel_time = np.asarray(pixel_time, dtype=float)
    pairs = match_pairs_to_files(ds["base_time"].values.astype(float), pixel_time, config.get("match_pixel_dt_thresh", 60.0))
    tasks, places, no_rain = [], [], []
    for ifile, (itrack, itime) in enumerate(pairs):
        if itrack.size == 0:
            continue
        irec = int(np.argmin(np.abs(source.times - pixel_time[ifile])))
        if abs(source.times[irec] - pixel_time[ifile]) > S["tolerance"]:
            no_rain.append(pixel_files[ifile])
            continue
        tasks.append({"pixel_file": pixel_files[ifile], "data_index": irec, "tracks": itrack + 1})
        places.append((itrack, itime))
    nneeded = len(tasks) + len(no_rain)
    if no_rain:
        logger.warning(f"cellpcp: {len(no_rain)} of {nneeded} times have no rain record within {S['tolerance']:g} s: NaN")

    # Pixel area (number, or a map with area_method: latlon)
    with xr.open_dataset(pixel_files[0], decode_times=False) as dsp:
        area = get_pixel_area(config, dsp["latitude"].values.squeeze(), dsp["longitude"].values.squeeze())
    results, failed = run_bounded(cellpcp_time, tasks, static={"source": source, "area": area, "S": S},
                                  run_parallel=1 if config.get("run_parallel", 0) >= 1 else 0, label="cellpcp times")
    if nneeded == 0 or (len(failed) + len(no_rain)) / nneeded > MAX_BAD_FRACTION:
        logger.critical(f"cellpcp: {len(failed)} times failed and {len(no_rain)} have no rain, of {nneeded}. Tracking will now exit.")
        sys.exit(1)

    # Dense arrays of the new variables; loop over the times and put the values of the tracks at their time index
    names = [f"rain_{s}" for s in S["stats"]] + ["rain_volume", "rain_area", "rain_mask_area", "rain_valid_frac"]
    arrays = {name: np.full((ntracks, ntimes), np.nan, dtype=np.float32) for name in names}
    for (itrack, itime), res in zip(places, results):
        if res is None:
            continue
        for name in names:
            arrays[name][itrack, itime] = res[name]
    attrs = variable_attrs(S)
    for name in names:
        ds[name] = ((tdim, timedim), arrays[name], attrs(name))
    # Rain volume of the life of the track: mm/h km^2 x h x 1000 m^3 = 10^-3 x 10^6 m^3
    total = np.nansum(arrays["rain_volume"].astype(np.float64), axis=1) * float(config["datatimeresolution"]) * 1e-3
    total[~np.isfinite(arrays["rain_volume"]).any(axis=1)] = np.nan
    ds["track_rain_volume"] = ((tdim,), total.astype(np.float32), {
        "long_name": "Rain volume of the track: rain_volume x time step, summed over its life", "units": "10^6 m^3"})
    ds.attrs.update({f"cellpcp_{k}": (v if isinstance(v, (int, float, str)) else str(v)) for k, v in S.items()})
    ds.attrs["cellpcp_n_times_without_rain"] = len(no_rain) + len(failed)

    folder = output_folder(config)
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    write_rows(dense_to_rows(ds, tracks_dim=tdim, times_dim=timedim), folder)
    n_entries = int(np.isfinite(ds["base_time"].values.astype(float)).sum())
    n_rain = int(np.isfinite(arrays["rain_volume"]).sum())
    logger.info(f"{folder}: {ntracks} tracks, {n_entries} (track, time) entries, {n_rain} with rain data; {(time.time() - t0) / 60:.1f} min")
    return folder
