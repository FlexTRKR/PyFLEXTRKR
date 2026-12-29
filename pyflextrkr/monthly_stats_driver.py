"""
Monthly maps of the precipitation and the track statistics of the MCS and of isolated deep convection (IDC): the optional pipeline step
monthly_stats (run_monthly_stats: True), after speed. It needs the row tables of the final statistics (stats_format: rows).

It replaces the IMERG and GridRad scripts map_imerg_mcs_stats_byday.py and map_mcs_stats_bymonth.py and the NCL script of the IDL MCS-IDC
data. Those open the pixel file of every time of every track (a file with 300 tracks is read 300 times) and keep one map per track. Here
every pixel file is read once, the statistics of all its tracks are put on the map with a table lookup by track number, and the maps that
count a track once over its lifetime (the swaths) come from the list of the distinct (track, pixel) pairs.

    <stats_outpath>monthly/mcs_statsmap_<YYYYMM>.nc

For every type x (mcs, and idc with track_idc: True), hours and amounts are those inside the calendar month:

    x_precipitation [mm], x_precipitation_count [h]   inside the cold cloud shield (CCS), rain above monthly_pcp_thresh
    x_conv_precipitation, x_strat_precipitation [mm]  by the SL3D class (if the pixel files have sl3d)
    x_cloud_count, x_pf_count [h]                     hours with a CCS / a PF (pcptracknumber)
    x_number_ccs, x_number_pf                         swaths: number of tracks whose CCS / PF passed, every track counted once
    x_lifetime_mean, x_lifetime_pct [h]               lifetime of the tracks whose CCS passed (every track once)
    x_tb_mean [K]                                     Tb inside the CCS
    x_ccs_area_mean, x_pf_area_mean, ...              statistics of the track at that hour, mean over the hours with a CCS / a PF
    x_speed_mean, x_uspeed_mean, x_vspeed_mean [m/s]  movement, mean over the hours that have a speed (x_speed_count)
    x_initiation_ccs                                  CCS at the first time of the tracks that did not start from a split
    mcs_genesis_ccs, mcs_speed_mcsstage_mean, ...     CCS at the first hour / movement at the hours of the robust MCS status

and precipitation, precipitation_count for all the rain.

monthly_stats_level: 'basic' makes only the amounts and the counts: precipitation, precipitation_count, and for every type x_precipitation,
x_precipitation_count, x_cloud_count, x_pf_count, x_number_ccs, x_number_pf. It reads three variables of the pixel files instead of five and
does not need the statistics of the tracks at every hour. Differences from the old scripts: a track that lives in two months is counted in
both (with its hours in each), not in the month of its first time; and the mean speed is divided by the hours that have a speed (the old
scripts divide by all the PF hours, which makes the mean too small where some hours have no speed).

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import calendar
import datetime
import logging
import os
import time
import warnings

import dask
import numpy as np
import xarray as xr

from pyflextrkr.ft_utilities import match_pairs_to_files
from pyflextrkr.identifymcs_tb_rows import TRACK_TYPE_IDC, TRACK_TYPE_MCS
from pyflextrkr.rainmap_driver import (_PIXEL_FILE_LOCK, check_rate_units, check_time_step, file_times, pixel_files_of_month,
                                       time_resolution_hours)
from pyflextrkr.rowstats import RowStats
from pyflextrkr.trackpcp_driver import months_of_period

PERCENTILES = (50, 75, 90, 95)
# Statistics of the track at every hour that are put on the CCS and on the PF: {name of the map: (column of the statistics, long name, units)}
CCS_STATS = {
    "ccs_area": ("ccs_area", "area of the cold cloud shield", "km^2"),
    "total_volrain": ("total_volrain", "volumetric rain under the cold cloud shield", "mm/h km^2"),
    "total_heavyvolrain": ("total_heavyvolrain", "volumetric heavy rain under the cold cloud shield", "mm/h km^2"),
    "rainrate_heavyrain": ("rainrate_heavyrain", "mean heavy rain rate under the cold cloud shield", "mm/h"),
}
PF_STATS = {
    "pf_area": ("pf_area__0", "area of the largest PF", "km^2"),
    "pf_rainrate": ("pf_rainrate__0", "mean rain rate of the largest PF", "mm/h"),
    "pf_maxrainrate": ("pf_maxrainrate", "maximum rain rate of the PFs", "mm/h"),
    "pf_corearea": ("pf_corearea__0", "area of the largest convective core", "km^2"),
    "pf_coremajoraxis": ("pf_coremajoraxis__0", "major axis of the largest convective core", "km"),
}


def statsmap_file(config, year, month):
    """
    The file of one month: <stats_outpath>monthly/mcs_statsmap_<YYYYMM>.nc (monthly_stats_outdir of the config replaces the folder).

    Args:
        config: dictionary
            Loaded config.
        year, month: int
            Calendar month.

    Returns:
        path: string
    """
    folder = config.get("monthly_stats_outdir") or f"{config['stats_outpath']}monthly/"
    return os.path.join(folder, f"mcs_statsmap_{int(year)}{int(month):02d}.nc")


def expected_outputs(config):
    """
    The files that the step makes: one for every calendar month of the period that has pixel-level files.

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings
            In time order.
    """
    return [statsmap_file(config, y, m) for y, m in months_of_period(config) if pixel_files_of_month(config, y, m)]


def read_track_statistics(config):
    """
    The statistics that the maps need, from the row tables of the final statistics (mcsfinal_filebase).

    Args:
        config: dictionary
            Loaded config.

    Returns:
        tracks: dictionary of arrays [ntracks]
            type (1 MCS, 2 IDC), lifetime [hours], from_split (the track started from a split).
        entries: dictionary of arrays [nentries]
            track (0-based), base_time, first (first time of the track), genesis (first time of the MCS status), and the columns of
            CCS_STATS and PF_STATS that the tables have, speed, uspeed, vspeed [m/s], mcsstage (robust MCS status).
    """
    folder = f"{config['stats_outpath']}{config['mcsfinal_filebase']}{config['startdate']}_{config['enddate']}.rows"
    rs = RowStats.open(folder)
    meta = rs.meta
    offsets, duration = rs.offsets, rs.duration
    ntracks = len(duration)
    # Read only the variables that are needed and that the tables have
    wanted = [column.split("__")[0] for column, _, _ in (*CCS_STATS.values(), *PF_STATS.values())]
    wanted += ["base_time", "movement_speed", "movement_distance", "movement_distance_x", "movement_distance_y", "pf_mcsstatus"]
    have = set(meta["vars_2d"]) | set(meta["vars_entry3d"])
    tables = rs.tables(variables=[v for v in dict.fromkeys(wanted) if v in have], index_columns=True, fragments=False)
    columns = tables.entries

    # Tracks
    dt_hours = time_resolution_hours(config)
    track_type = np.asarray(tables.tracks["track_type"]) if "track_type" in tables.tracks else np.full(ntracks, TRACK_TYPE_MCS)
    split = np.asarray(tables.tracks.get("start_split_cloudnumber", np.zeros(ntracks)), dtype=float)
    tracks = {"type": track_type.astype(np.int8), "lifetime": (duration * dt_hours).astype(np.float32),
              "from_split": np.nan_to_num(split, nan=0) > 0}

    # Entries: the statistics of every track at every time
    nentries = int(offsets[-1])
    entries = {"track": np.asarray(columns["track"]).astype(np.int64), "base_time": np.asarray(columns["base_time"], dtype=float)}
    first = np.zeros(nentries, dtype=bool)
    first[offsets[:-1][duration > 0]] = True
    entries["first"] = first
    # Loop over the mapped statistics: one column, or the largest of the PFs for the variables that have no slot in the name
    for name, (column, _, _) in (*CCS_STATS.items(), *PF_STATS.items()):
        if column in columns:
            values = np.asarray(columns[column], dtype=np.float32)
        elif f"{column}__0" in columns:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                values = np.nanmax(np.stack([columns[f"{column}__{j}"] for j in range(meta["vars_entry3d"][column])]), axis=0)
        else:
            continue
        entries[name] = values
    # Movement: the components have the direction of the displacement and the magnitude of the speed
    if "movement_speed" in columns:
        speed, distance = np.asarray(columns["movement_speed"], dtype=float), np.asarray(columns["movement_distance"], dtype=float)
        entries["speed"] = speed
        for name, component in (("uspeed", "movement_distance_x"), ("vspeed", "movement_distance_y")):
            ratio = np.divide(np.asarray(columns[component], dtype=float), distance, out=np.zeros(nentries), where=distance > 0)
            entries[name] = np.where(np.isfinite(speed), speed * ratio, np.nan)
    # Robust MCS status, and its first time in every track
    if "pf_mcsstatus" in columns:
        stage = np.asarray(columns["pf_mcsstatus"]) == 1
        entries["mcsstage"] = stage
        genesis = np.zeros(nentries, dtype=bool)
        position = np.flatnonzero(stage)
        _, where_first = np.unique(entries["track"][position], return_index=True)
        genesis[position[where_first]] = True
        entries["genesis"] = genesis
    return tracks, entries


def stats_level(config):
    """
    How many maps are made (config monthly_stats_level).

    Args:
        config: dictionary
            monthly_stats_level: string (default: 'all'), 'all' for every map, 'basic' for the precipitation amounts, the hours with rain, with a
            CCS and with a PF, and the number of tracks whose CCS / PF passed.

    Returns:
        basic: bool
            True for 'basic'.

    Raises:
        ValueError: another value.
    """
    level = config.get("monthly_stats_level", "all")
    if level not in ("all", "basic"):
        raise ValueError(f"monthly_stats_level must be 'all' or 'basic', not {level!r}")
    return level == "basic"


def map_names(type_name, entries, has_sl3d, basic=False):
    """
    The accumulated maps of one type: sums over the hours, and the numbers of hours they are divided by.

    Args:
        type_name: string
            'mcs' or 'idc'.
        entries: collection of strings
            The statistics that are available (keys of read_track_statistics).
        has_sl3d: bool
            The pixel files have the SL3D class.
        basic: bool (default: False)
            Only the rain amounts and the hours (stats_level).

    Returns:
        names: list of strings
    """
    names = ["precipitation", "precipitation_count", "cloud_count", "pf_count"]
    if basic:
        return names
    names += ["tb_sum", "tb_count", "initiation_ccs"]
    names += ["conv_precipitation", "strat_precipitation"] if has_sl3d else []
    # (a sum and a count for every statistic: hours without a value are not part of its mean)
    names += [f"{s}_{what}" for s in (*CCS_STATS, *PF_STATS) if s in entries for what in ("sum", "count")]
    if "speed" in entries:
        names += ["speed_sum", "uspeed_sum", "vspeed_sum", "speed_count"]
    if type_name == "mcs" and "genesis" in entries:
        names += ["genesis_ccs"]
        if "speed" in entries:
            names += ["speed_mcsstage_sum", "uspeed_mcsstage_sum", "vspeed_mcsstage_sum", "speed_mcsstage_count"]
    return names


def accumulate_files(files, file_entries, track_type, type_names, pcp_thresh, basic=False):
    """
    The sums over some pixel files (one Dask task; every file is read once).

    Args:
        files: list of strings
            Pixel-level files.
        file_entries: list of dictionaries
            For every file the statistics of its tracks: 'track' (0-based) and the other keys of read_track_statistics (not used with basic).
        track_type: int8 array [ntracks]
            1 MCS, 2 IDC.
        type_names: dictionary
            {type number: name}, e.g. {1: 'mcs', 2: 'idc'}.
        pcp_thresh: float
            Rain above this [mm/h] counts as rain.
        basic: bool (default: False)
            Only the rain amounts, the hours and the swaths (stats_level): Tb and SL3D are not read.

    Returns:
        maps: dictionary of float32 arrays [y, x]
            The sums: '<type>_<name>' (map_names), 'precipitation', 'precipitation_count'.
        swaths: dictionary of int64 arrays
            'ccs', 'pf': the distinct (track, pixel) pairs, as track * number of pixels + pixel.
    """
    maps, pairs = {}, {"ccs": [], "pf": []}
    ntracks = len(track_type)
    # Loop over the files
    for path, stats in zip(files, file_entries):
        with _PIXEL_FILE_LOCK, xr.open_dataset(path, mask_and_scale=False, decode_times=False) as ds:
            cloud = ds["cloudtracknumber"].values.ravel()
            pf = ds["pcptracknumber"].values.ravel()
            rain = ds["precipitation"].values.ravel()
            tb = None if basic else ds["tb"].values.ravel()
            sl3d = ds["sl3d"].values.ravel() if "sl3d" in ds and not basic else None
            shape = (ds.sizes["lat"], ds.sizes["lon"])
        npix = cloud.size
        if not maps:
            # The maps of every type and of all the rain
            for code, name in type_names.items():
                maps.update({f"{name}_{m}": np.zeros(npix, np.float32) for m in map_names(name, stats, sl3d is not None, basic)})
            maps.update(precipitation=np.zeros(npix, np.float32), precipitation_count=np.zeros(npix, np.float32))

        # All the rain (missing and negative values are no rain)
        with np.errstate(invalid="ignore"):
            raining = rain > pcp_thresh
        maps["precipitation"][raining] += rain[raining]
        maps["precipitation_count"][raining] += 1

        # The pixels of the tracks: the CCS, and the PF inside it
        in_ccs = np.flatnonzero(cloud > 0)
        track = cloud[in_ccs].astype(np.int64) - 1
        kind = track_type[track]
        is_pf = pf[in_ccs] > 0
        pairs["ccs"].append(track * npix + in_ccs)
        pairs["pf"].append((track * npix + in_ccs)[is_pf])
        # Position of the statistics of the track of every pixel (-1: the track has none at this time)
        position_of = np.full(ntracks, -1, dtype=np.int64)
        if not basic:
            position_of[stats["track"]] = np.arange(len(stats["track"]))
        position = position_of[track]

        # Loop over the types: add this hour to the maps of the type
        for code, name in type_names.items():
            here = (kind == code)
            pix, pos, pf_here = in_ccs[here], position[here], is_pf[here]
            if len(pix) == 0:
                continue
            # (a pixel belongs to one track at most, so that += on the indices adds every value)
            maps[f"{name}_cloud_count"][pix] += 1
            maps[f"{name}_pf_count"][pix[pf_here]] += 1
            wet = raining[pix]
            maps[f"{name}_precipitation"][pix[wet]] += rain[pix[wet]]
            maps[f"{name}_precipitation_count"][pix[wet]] += 1
            if basic:
                continue
            good = np.isfinite(tb[pix])
            maps[f"{name}_tb_sum"][pix[good]] += tb[pix[good]]
            maps[f"{name}_tb_count"][pix[good]] += 1
            if sl3d is not None:
                # Convective (1, 2) and stratiform (3) rain
                conv, strat = wet & (sl3d[pix] >= 1) & (sl3d[pix] <= 2), wet & (sl3d[pix] == 3)
                maps[f"{name}_conv_precipitation"][pix[conv]] += rain[pix[conv]]
                maps[f"{name}_strat_precipitation"][pix[strat]] += rain[pix[strat]]
            matched = pos >= 0

            def add(target, source, where, count=None):
                """
                Add the statistic `source` of the track of every pixel to the map `target` (and 1 to the map `count`) at the pixels `where`
                where it is finite.
                """
                use = where & matched
                values = stats[source][pos[use]]
                finite = np.isfinite(values)
                at = pix[use][finite]
                maps[f"{name}_{target}"][at] += values[finite]
                if count is not None:
                    maps[f"{name}_{count}"][at] += 1

            everywhere = np.ones(len(pix), dtype=bool)
            # Loop over the statistics on the CCS and on the PF
            for group, where in ((CCS_STATS, everywhere), (PF_STATS, pf_here)):
                for s in group:
                    if s in stats:
                        add(f"{s}_sum", s, where, f"{s}_count")
            add("initiation_ccs", "started", everywhere)
            if "speed" in stats:
                for j, s in enumerate(("speed", "uspeed", "vspeed")):
                    add(f"{s}_sum", s, pf_here, "speed_count" if j == 0 else None)
            if f"{name}_genesis_ccs" in maps:
                add("genesis_ccs", "genesis", everywhere)
                if "speed" in stats:
                    stage = pf_here & matched
                    stage[stage] = stats["mcsstage"][pos[stage]]
                    for j, s in enumerate(("speed", "uspeed", "vspeed")):
                        add(f"{s}_mcsstage_sum", s, stage, "speed_mcsstage_count" if j == 0 else None)
    swaths = {k: np.unique(np.concatenate(v)) if v else np.zeros(0, np.int64) for k, v in pairs.items()}
    return {k: v.reshape(shape) for k, v in maps.items()}, swaths


def add_results(a, b):
    """
    Add two results of accumulate_files.

    Args:
        a, b: tuples (maps, swaths)
            a is changed.

    Returns:
        result: tuple (maps, swaths)
            The sums of the maps and the distinct pairs of both.
    """
    maps = {name: a[0][name] + b[0][name] for name in a[0]}
    return maps, {k: np.union1d(a[1][k], b[1][k]) for k in a[1]}


def swath_maps(pairs, shape, track_type, lifetime, type_names, percentiles=None):
    """
    Number of tracks that passed over every pixel (every track counted once), and the statistics of their lifetime.

    Args:
        pairs: int64 array
            Distinct (track, pixel) pairs, track * number of pixels + pixel.
        shape: tuple of int
            Size of the maps (y, x).
        track_type: int8 array [ntracks]
            1 MCS, 2 IDC.
        lifetime: float32 array [ntracks]
            Lifetime [hours].
        type_names: dictionary
            {type number: name}.
        percentiles: tuple of numbers (default: None)
            Percentiles of the lifetime; None: no lifetime maps.

    Returns:
        maps: dictionary
            {'<type>': {'number': [y, x], 'lifetime_mean': [y, x], 'lifetime_pct': [percentiles, y, x]}}.
    """
    npix = shape[0] * shape[1]
    track, pixel = np.divmod(pairs, npix)
    out = {}
    # Loop over the types
    for code, name in type_names.items():
        use = track_type[track] == code
        pix, life = pixel[use], lifetime[track[use]]
        number = np.bincount(pix, minlength=npix)
        maps = {"number": number.reshape(shape).astype(np.float32)}
        if percentiles is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                maps["lifetime_mean"] = (np.bincount(pix, weights=life, minlength=npix) / number).reshape(shape).astype(np.float32)
            # The lifetimes of every pixel are one block of the list sorted by pixel and lifetime: the percentile is interpolated between
            # two values of the block, as numpy.percentile does
            life = life[np.lexsort((life, pix))]
            begin = np.cumsum(number) - number
            has = np.flatnonzero(number > 0)
            pct = np.full((len(percentiles), npix), np.nan, dtype=np.float32)
            for i, p in enumerate(percentiles):
                rank = (number[has] - 1) * p / 100.0
                low = np.floor(rank).astype(np.int64)
                high = np.minimum(low + 1, number[has] - 1)
                v0, v1 = life[begin[has] + low], life[begin[has] + high]
                pct[i, has] = v0 + (v1 - v0) * (rank - low)
            maps["lifetime_pct"] = pct.reshape((len(percentiles),) + shape)
        out[name] = maps
    return out


def map_coordinates(ds):
    """
    The coordinates of the maps, from a pixel file with 1D or 2D coordinates (e.g., the grid of WRF).

    Args:
        ds: Xarray Dataset
            Pixel-level file with lat and lon, 1D or 2D. The files of idfeature and mapfeature have 1D lat and lon (the first column and
            row of the grid) and the 2D latitude and longitude.

    Returns:
        lat, lon: arrays [y], [x]
            Coordinates of the dimensions: for 2D coordinates those of the first column and row (as in the pixel files of idfeature).
        coords_2d: dictionary
            The 2D coordinates as latitude and longitude for the output Dataset; empty for a regular
            grid, where the 1D coordinates say everything.
    """
    lat, lon = np.squeeze(ds["lat"].values), np.squeeze(ds["lon"].values)
    if lat.ndim == 1:
        if "latitude" not in ds or "longitude" not in ds:
            return lat, lon, {}
        # The 2D coordinates of the same grid: not needed if every row has one latitude and every column one longitude
        lat, lon = np.squeeze(ds["latitude"].values), np.squeeze(ds["longitude"].values)
        if lat.ndim != 2 or (np.allclose(lat, lat[:, :1], rtol=0, atol=1e-4) and np.allclose(lon, lon[:1, :], rtol=0, atol=1e-4)):
            return np.squeeze(ds["lat"].values), np.squeeze(ds["lon"].values), {}
    return lat[:, 0], lon[0, :], {"latitude": (("lat", "lon"), lat, {"long_name": "Latitude", "units": "degrees_north"}),
                                  "longitude": (("lat", "lon"), lon, {"long_name": "Longitude", "units": "degrees_east"})}


def compute_monthly_stats(config, year, month, tracks, entries):
    """
    The maps of one month, written to statsmap_file(config, year, month).

    Args:
        config: dictionary
            Loaded config. monthly_pcp_thresh: float (default: 0.01), rain above this [mm/h] counts as rain (as in the IDL MCS-IDC data);
            monthly_stats_level: string (default: 'all'), see stats_level; monthly_files_per_task: int (default: 16), pixel files that one
            task reads (smaller: more workers share a month); track_idc, run_parallel, match_pixel_dt_thresh.
        year, month: int
            Calendar month.
        tracks, entries: dictionaries
            Track statistics (read_track_statistics); entries are not used with monthly_stats_level: 'basic'.

    Returns:
        outfile: string or None
            The file that was written; None (with a warning) if the month has no pixel-level file.
    """
    logger = logging.getLogger(__name__)
    t0 = time.time()
    files = pixel_files_of_month(config, year, month)
    if len(files) == 0:
        logger.warning(f"No pixel-level files of {year}-{int(month):02d}: no statistics map")
        return None
    dt_hours = time_resolution_hours(config)
    check_time_step(files, dt_hours)
    pcp_thresh = config.get("monthly_pcp_thresh", 0.01)
    basic = stats_level(config)
    type_names = {TRACK_TYPE_MCS: "mcs"}
    if config.get("track_idc", False):
        type_names[TRACK_TYPE_IDC] = "idc"

    #########################################################################
    # The statistics of the tracks of every file, and the sums over the files
    #########################################################################
    columns = {}
    if not basic:
        entry_of_file = match_pairs_to_files(entries["base_time"][None, :], file_times(files), config["match_pixel_dt_thresh"])
        # A track starts (initiation) at its first time if it did not split from another one
        started = np.where(entries["first"] & ~tracks["from_split"][entries["track"]], 1.0, np.nan).astype(np.float32)
        columns = {k: v for k, v in entries.items() if k not in ("base_time", "first", "genesis")}
        columns["started"] = started
        if "genesis" in entries:
            columns["genesis"] = np.where(entries["genesis"], 1.0, np.nan).astype(np.float32)
    # Loop over blocks of files: one task each
    nblock = int(config.get("monthly_files_per_task", 16))
    run_parallel = config.get("run_parallel", 0)
    results = []
    for i in range(0, len(files), nblock):
        stats = [{k: v[entry_of_file[j][1]] for k, v in columns.items()} if columns else {} for j in range(i, min(i + nblock, len(files)))]
        args = (files[i:i + nblock], stats, tracks["type"], type_names, pcp_thresh, basic)
        results.append(dask.delayed(accumulate_files)(*args) if run_parallel >= 1 else accumulate_files(*args))
    # Add the results two by two, so that the workers share the additions
    add = dask.delayed(add_results) if run_parallel >= 1 else add_results
    while len(results) > 1:
        results = [add(*results[i:i + 2]) if len(results[i:i + 2]) == 2 else results[i] for i in range(0, len(results), 2)]
    maps, swaths = dask.compute(results[0])[0] if run_parallel >= 1 else results[0]
    t1 = time.time()

    #########################################################################
    # Amounts in mm, counts in hours, means over the hours with a value
    #########################################################################
    with xr.open_dataset(files[0]) as ds:
        lat, lon, coords_2d = map_coordinates(ds)
        check_rate_units(ds["precipitation"].attrs.get("units"))
    shape = (len(lat), len(lon))
    nc = {"precipitation": (maps["precipitation"] * dt_hours, "Total precipitation", "mm"),
          "precipitation_count": (maps["precipitation_count"] * dt_hours, f"Hours with precipitation > {pcp_thresh} mm/h", "hour")}
    ccs_swath = swath_maps(swaths["ccs"], shape, tracks["type"], tracks["lifetime"], type_names, None if basic else PERCENTILES)
    pf_swath = swath_maps(swaths["pf"], shape, tracks["type"], tracks["lifetime"], type_names)
    # Loop over the types: the output maps of the type
    for name in type_names.values():
        label, m = name.upper(), lambda key: maps[f"{name}_{key}"]
        nc[f"{name}_precipitation"] = (m("precipitation") * dt_hours, f"{label} precipitation", "mm")
        nc[f"{name}_precipitation_count"] = (m("precipitation_count") * dt_hours, f"Hours with {label} precipitation > {pcp_thresh} mm/h", "hour")
        if f"{name}_conv_precipitation" in maps:
            nc[f"{name}_conv_precipitation"] = (m("conv_precipitation") * dt_hours, f"{label} convective precipitation (SL3D)", "mm")
            nc[f"{name}_strat_precipitation"] = (m("strat_precipitation") * dt_hours, f"{label} stratiform precipitation (SL3D)", "mm")
        nc[f"{name}_cloud_count"] = (m("cloud_count") * dt_hours, f"Hours with a {label} cold cloud shield", "hour")
        nc[f"{name}_pf_count"] = (m("pf_count") * dt_hours, f"Hours with a {label} precipitation feature", "hour")
        nc[f"{name}_number_ccs"] = (ccs_swath[name]["number"], f"Number of {label} whose cold cloud shield passed (each track once)", "count")
        nc[f"{name}_number_pf"] = (pf_swath[name]["number"], f"Number of {label} whose precipitation feature passed (each track once)", "count")
        if basic:
            continue
        nc[f"{name}_lifetime_mean"] = (ccs_swath[name]["lifetime_mean"], f"Mean lifetime of the {label} that passed", "hour")
        nc[f"{name}_lifetime_pct"] = (ccs_swath[name]["lifetime_pct"], f"Percentiles of the lifetime of the {label} that passed", "hour")
        nc[f"{name}_initiation_ccs"] = (m("initiation_ccs"), f"Number of {label} cold cloud shields at the first time of the track", "count")
        with np.errstate(invalid="ignore", divide="ignore"):
            nc[f"{name}_tb_mean"] = (m("tb_sum") / m("tb_count"), f"Mean Tb inside the {label} cold cloud shield", "K")
            # Loop over the statistics of the tracks
            for s, (_, long_name, units) in (*CCS_STATS.items(), *PF_STATS.items()):
                if f"{name}_{s}_sum" in maps:
                    nc[f"{name}_{s}_mean"] = (m(f"{s}_sum") / m(f"{s}_count"), f"{label} mean {long_name}", units)
            # Movement: all the hours, and for the MCS the hours of the robust MCS status
            for stage in ("", "_mcsstage"):
                if f"{name}_speed{stage}_count" not in maps:
                    continue
                note = " at the hours of the MCS status" if stage else ""
                nc[f"{name}_speed{stage}_count"] = (m(f"speed{stage}_count") * dt_hours, f"Hours with a {label} movement speed{note}", "hour")
                for s, long_name in (("speed", "movement speed"), ("uspeed", "eastward movement speed"), ("vspeed", "northward movement speed")):
                    nc[f"{name}_{s}{stage}_mean"] = (m(f"{s}{stage}_sum") / m(f"speed{stage}_count"), f"{label} mean {long_name}{note}", "m/s")
        if f"{name}_genesis_ccs" in maps:
            nc[f"{name}_genesis_ccs"] = (m("genesis_ccs"), f"Number of {label} cold cloud shields at the first hour of the MCS status", "count")

    #########################################################################
    # Write the file
    #########################################################################
    t2 = time.time()
    start = calendar.timegm(datetime.datetime(int(year), int(month), 1).timetuple())
    month_hours = calendar.monthrange(int(year), int(month))[1] * 24.0
    variables = {}
    for var, (values, long_name, units) in nc.items():
        dims = ("time", "percentiles", "lat", "lon") if values.ndim == 3 else ("time", "lat", "lon")
        variables[var] = (dims, values[None].astype(np.float32), {"long_name": long_name, "units": units})
    variables["ntimes"] = (("time",), np.array([len(files)]), {"long_name": "Number of pixel-level files in the month", "units": "count"})
    dsout = xr.Dataset(variables, coords={
        **coords_2d,
        "time": (("time",), [start], {"long_name": "First second of the month", "units": "seconds since 1970-01-01 00:00:00"}),
        "lat": (("lat",), lat, {"long_name": "Latitude", "units": "degrees_north"}),
        "lon": (("lon",), lon, {"long_name": "Longitude", "units": "degrees_east"}),
        "percentiles": (("percentiles",), list(PERCENTILES), {"long_name": "Percentile", "units": "%"})}, attrs={
        "title": "Monthly maps of the MCS" + (" and IDC" if len(type_names) > 1 else "") + " precipitation and track statistics",
        "time_resolution_hour": dt_hours, "time_coverage": min(1.0, len(files) * dt_hours / month_hours),
        "precipitation_threshold": pcp_thresh, "comments": "Hours and amounts inside the calendar month; a track that lives in two months is "
        "counted in both. The track statistics are means over the hours that have a value.",
        "contact": "Zhe Feng, zhe.feng@pnnl.gov", "created_on": time.ctime(time.time())})
    outfile = statsmap_file(config, year, month)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    encoding = {v: dict(zlib=True, _FillValue=np.float32(np.nan)) for v in nc}
    # (written to a temporary name, so that a killed run leaves no incomplete file with the final name)
    dsout.to_netcdf(outfile + ".tmp", unlimited_dims="time", encoding=encoding)
    os.replace(outfile + ".tmp", outfile)
    logger.info(f"{outfile}: {len(files)} files, {time.time() - t0:.0f} s (read and add up the files {t1 - t0:.1f} s, "
                f"swath and lifetime maps {t2 - t1:.1f} s, write {time.time() - t2:.1f} s)")
    return outfile


def monthly_stats_driver(config):
    """
    The pipeline step monthly_stats (run_monthly_stats: True): the maps of every calendar month that has pixel-level files.

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings
            The files that were written.
    """
    logger = logging.getLogger(__name__)
    months = months_of_period(config)
    logger.info(f"Monthly maps of the track statistics for {len(months)} month(s)")
    tracks, entries = read_track_statistics(config)
    # Loop over the months: the workers share the files of a month
    for year, month in months:
        compute_monthly_stats(config, year, month, tracks, entries)
    return expected_outputs(config)
