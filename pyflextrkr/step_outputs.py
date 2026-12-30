"""
Are the outputs of a pipeline step complete? Used by run_mcs_radar3d.py and run_mcs_tbpf_unified.py in two ways (config keys, both
optional):

  verify_step_outputs: True (default)   after every step, its outputs are checked and the run stops with exit code 1 if they are
                                        not complete. A Slurm job whose last step failed without an error message (the speed step
                                        of June 2025 ended in a lost worker and the job still showed COMPLETED) now fails.
  skip_completed_steps: False           a step whose outputs are already complete is not run again; the first step that has to
                                        run makes all later steps run (they depend on its output). With it a job that ran out of time or
                                        failed is continued by submitting it again, without editing the run_* flags.

The checks look at the files of the run (names from the config), not at the logs: cloudid files against the input files, the
pairwise track files against the pairs that tracksingle makes, the last file of the track numbers, the statistics files, the
attributes of the robust file (n_pairs_not_computed, n_pairs_area_mismatch), the pixel files and the speed variables.

Frames without features and skipped frames: idfeature_radar3d writes a cloudid file for a frame without features (it ends the tracks,
a missing file would look like a data gap); a frame skipped by the optional miss_thresh guard has no file. idfeature_driver records
the number of skipped frames in idfeature_manifest.json (radar_feature), so the skip decision "one cloudid file per input file" counts
them. A period in which no cloudid file has a feature has no tracks: trackstats writes an empty file, the checks pass with a warning
and the steps after trackstats are skipped (state["empty"]).

Tb+PF MCS tracking (feature_type containing tb_pf) has its own checks for identifymcs (the Tb statistics of the MCS), matchpf (the PF
statistics, with the fraction of entries that were matched to a cloudid file) and robustmcs (the robust MCS), and writes the same idfeature
manifest (the all-missing first hour of a model run is a legitimate skipped frame). The optional remap step checks the remapped files. The steps that only convert or regrid (preprocess,
remap_healpix, regrid_mask) have no check: they run whenever their flag is on and are never skipped.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from pyflextrkr.ft_utilities import elapsed_seconds, get_calendar, subset_files_timerange
from pyflextrkr.rowstats import stats_exists
from pyflextrkr.step_timing import timed_step

STEPS = ("idfeature", "tracksingle", "gettracks", "trackstats", "identifymcs", "matchpf", "robustmcs", "regionprops", "mapfeature",
         "speed", "trajectory", "dense_netcdf", "rainmap", "monthly_stats", "trackpcp", "preprocess", "remap", "remap_healpix", "regrid_mask")


def track_file_name(new_basetime, filebase="track_"):
    """
    Name of the pairwise track file of a pair, the way tracksingle names it: <filebase><date>_<time of the NEW file>.nc

    Args:
        new_basetime: int
            Epoch time [s] of the second (new) file of the pair.
        filebase: string (default: 'track_')
            Prefix of the track files.

    Returns:
        name: string
            e.g. 'track_20250601_000040.nc'.
    """
    stamp = pd.to_datetime(new_basetime, unit="s")
    return f"{filebase}{stamp.strftime('%Y%m%d')}_{stamp.strftime('%H%M%S')}.nc"


def find_missing_pairs(cloudid_files, cloudid_basetimes, existing_names, timegap_hours, filebase="track_", calendar="standard"):
    """
    Pairs of consecutive cloudid files that should have a track file but have none.

    Args:
        cloudid_files: list of strings
            Cloudid files in time order.
        cloudid_basetimes: array-like of int
            Epoch time [s] of each file.
        existing_names: set of strings
            File names that exist in the tracking folder.
        timegap_hours: float
            Pairs further apart than this get no track file (tracksingle would not link them either).
        filebase: string (default: 'track_')
            Prefix of the track files.
        calendar: string (default: 'standard')
            Calendar of the data (ft_utilities.get_calendar): the time between two files is measured in it, as tracksingle does.

    Returns:
        pairs: list of tuples
            (reference file, new file, reference basetime, new basetime) of each missing pair, in time order.
    """
    times = np.asarray(cloudid_basetimes)
    missing = []
    for i in range(len(cloudid_files) - 1):
        hours = float(elapsed_seconds(times[i + 1], times[i], calendar)) / 3600.0
        if 0 < hours < timegap_hours and track_file_name(times[i + 1], filebase) not in existing_names:
            missing.append((cloudid_files[i], cloudid_files[i + 1], int(times[i]), int(times[i + 1])))
    return missing


def _stats_file(config, filebase):
    """
    Path of a statistics file: <stats_outpath><filebase><startdate>_<enddate>.nc

    Args:
        config: dictionary
            Loaded config (stats_outpath, startdate, enddate).
        filebase: string
            Basename of the statistics file.

    Returns:
        path: string
    """
    return f"{config['stats_outpath']}{filebase}{config['startdate']}_{config['enddate']}.nc"


def rows_mode(config):
    """
    Are the statistics of the MCS steps (identifymcs, regionprops, speed) row tables (config stats_format: rows)?

    Args:
        config: dictionary
            Loaded config.

    Returns:
        rows: bool
            False for the dense netCDF files (stats_format: dense, the default).
    """
    return config.get("stats_format", "dense") == "rows"


def stats_output(config, filebase):
    """
    Path of the statistics file or row folder of a step: <stats_outpath><filebase><startdate>_<enddate> plus .nc (dense) or
    .rows (stats_format: rows).

    Args:
        config: dictionary
            Loaded config.
        filebase: string
            File base name (mcsradarstats_filebase, mcsrobust_filebase or mcsfinal_filebase).

    Returns:
        path: string
    """
    return f"{config['stats_outpath']}{filebase}{config['startdate']}_{config['enddate']}" + (".rows" if rows_mode(config) else ".nc")


def _open_rows(folder):
    """
    Open a row folder for a check.

    Args:
        folder: string
            Path of the .rows folder.

    Returns:
        rs: RowStats or None
            The opened folder; None if it does not exist or cannot be read.
        message: string
            Empty if opened, otherwise why not.
    """
    if not os.path.isdir(folder):
        return None, f"{os.path.basename(folder)} does not exist"
    try:
        from pyflextrkr.rowstats import RowStats
        return RowStats.open(folder), ""
    except (OSError, ValueError, KeyError) as err:
        return None, f"{os.path.basename(folder)} cannot be read ({err})"


def _cloudid_files(config):
    """
    Cloudid files of the period and their times.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        files, times: list of strings, numpy array of int
    """
    files, times, _, _ = subset_files_timerange(config["tracking_outpath"], config["cloudid_filebase"],
                                                config["start_basetime"], config["end_basetime"])
    return files, np.asarray(times)


def _open(path):
    """
    Open a netCDF file for a check.

    Args:
        path: string
            Path of the netCDF file.

    Returns:
        ds: netCDF4.Dataset or None
            The opened file (the caller closes it); None if it does not exist or cannot be read.
        message: string
            Empty if opened, otherwise why not.
    """
    if not os.path.isfile(path):
        return None, f"{os.path.basename(path)} does not exist"
    try:
        return Dataset(path), ""
    except OSError as err:
        return None, f"{os.path.basename(path)} cannot be read ({err})"


def idfeature_manifest_path(config):
    """
    Path of the manifest that idfeature_driver writes (radar_feature): <tracking_outpath>idfeature_manifest.json

    Args:
        config: dictionary
            Loaded config (tracking_outpath).

    Returns:
        path: string
    """
    return os.path.join(config["tracking_outpath"], "idfeature_manifest.json")


def write_idfeature_manifest(config, n_inputs, returned):
    """
    Record how many input frames idfeature wrote a cloudid file for and how many it skipped (miss_thresh), so that the check
    "one cloudid file per input file" can count the skipped frames.

    Args:
        config: dictionary
            Loaded config (tracking_outpath, miss_thresh, start_basetime, end_basetime).
        n_inputs: int
            Number of input files (calls of the feature identification function).
        returned: list
            What the calls returned: the cloudid file name(s), or None when every time of the call was skipped.
    """
    skipped = sum(1 for r in returned if r is None)
    as_number = lambda v: None if v is None else float(v)
    manifest = {"n_inputs": int(n_inputs), "n_calls_written": len(returned) - skipped, "n_calls_skipped": skipped,
                "miss_thresh": as_number(config.get("miss_thresh")), "start_basetime": as_number(config.get("start_basetime")),
                "end_basetime": as_number(config.get("end_basetime"))}
    with open(idfeature_manifest_path(config), "w") as f:
        json.dump(manifest, f)


def read_idfeature_manifest(config, n_inputs):
    """
    The manifest of idfeature if it belongs to this period.

    Args:
        config: dictionary
            Loaded config.
        n_inputs: int
            Number of input files in the period now.

    Returns:
        manifest: dictionary or None
            None if there is none, it cannot be read, or it was written for another period or number of inputs.
    """
    try:
        with open(idfeature_manifest_path(config)) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and float(a) == float(b))
    if manifest.get("n_inputs") != n_inputs or not same(manifest.get("start_basetime"), config.get("start_basetime")) \
            or not same(manifest.get("end_basetime"), config.get("end_basetime")):
        return None
    return manifest


def period_has_no_features(config):
    """
    Do all the cloudid files of the period have zero features? (A period or a small domain without any feature has no tracks.)

    Only the cloudid files are read, one after the other, until one has a feature, so a normal period costs one file.

    Args:
        config: dictionary
            Loaded config (nfeature_varname, default 'nfeatures').

    Returns:
        empty: bool
            True if there is at least one cloudid file and none has a feature; False if one has a feature or if a file cannot be
            read (cannot tell).
    """
    try:
        files, _ = _cloudid_files(config)
    except OSError:
        return False
    if not files:
        return False
    name = config.get("nfeature_varname", "nfeatures")
    for path in files:
        try:
            with Dataset(path) as ds:
                if int(np.max(np.ma.filled(ds[name][:], 0))) > 0:
                    return False
        except (OSError, KeyError, IndexError, ValueError):
            return False
    return True


def trackstats_ntracks(config):
    """
    Number of tracks in the sparse trackstats file.

    Args:
        config: dictionary
            Loaded config (stats_outpath, trackstats_sparse_filebase, startdate, enddate, optional tracks_dimname, default "tracks").

    Returns:
        ntracks: int or None
            Number of tracks; None if the file does not exist or cannot be read.
    """
    ds, _ = _open(_stats_file(config, config["trackstats_sparse_filebase"]))
    if ds is None:
        return None
    with ds:
        return ds.dimensions[config.get("tracks_dimname", "tracks")].size


EMPTY_NOTE = "no tracks: none of the cloudid files of the period has a feature"


# After a step that ran: a smaller fraction of its outputs than this is an error, and anything less than nearly all is a warning.
# Frames that were skipped on purpose (miss_thresh, idclouds_hourly) count as done, so what is missing was lost
MIN_FRACTION, WARN_FRACTION = 0.95, 0.995


def _enough(n_ok, n_all, what):
    """
    Did a step that just ran make enough of its outputs? A single file that cannot be read is
    tolerated in a long run, a step that lost more of its work is not.

    Args:
        n_ok, n_all: int
            Number of outputs that are there and that were expected.
        what: string
            Text for the warning.

    Returns:
        ok: bool
            False below MIN_FRACTION, or if there is no output; a warning in the log below WARN_FRACTION.
    """
    fraction = n_ok / max(n_all, 1)
    if n_ok > 0 and MIN_FRACTION <= fraction < WARN_FRACTION:
        logging.getLogger(__name__).warning(f"{what}: only {n_ok} of {n_all} ({100 * fraction:.1f} %), check the log of the step")
    return n_ok > 0 and fraction >= MIN_FRACTION


def _check_idfeature(config, strict):
    """
    The cloudid files of idfeature: one per input file, or time step of a zarr store, of the period (frames skipped by miss_thresh,
    which the manifest counts, excepted) when strict, at least MIN_FRACTION of them otherwise.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    files, _ = _cloudid_files(config)
    # Files, or time steps of a zarr store
    from pyflextrkr.idfeature_driver import count_input_frames
    n_input = count_input_frames(config)
    # Frames skipped by the miss_thresh guard have no cloudid file: the manifest of idfeature_driver says how many
    manifest = read_idfeature_manifest(config, n_input)
    skipped = int(manifest["n_calls_skipped"]) if manifest is not None else 0
    inputs = "time steps of the zarr input" if config.get("input_format", "netcdf").lower() == "zarr" else "input files"
    message = f"{len(files)} cloudid files for {n_input} {inputs}" + (f" ({skipped} frames skipped by miss_thresh)" if skipped else "")
    if strict:
        return len(files) + skipped == n_input and n_input > 0, message
    # Inputs that cannot be read (or have no feature file) leave gaps, which the step logs: a warning, and an error below MIN_FRACTION
    return len(files) > 0 and _enough(len(files) + skipped, n_input, f"{inputs} with a cloudid file"), message


def _check_tracksingle(config, strict):
    """
    The track files of tracksingle: one for every pair of consecutive cloudid files (no more than timegap apart).

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    files, times = _cloudid_files(config)
    base = config.get("singletrack_filebase", "track_")
    names = {n for n in os.listdir(config["tracking_outpath"]) if n.startswith(base)}
    missing = find_missing_pairs(files, times, names, config["timegap"], base, get_calendar(config))
    if missing:
        return False, f"{len(missing)} pair(s) of cloudid files without a track file, the first {os.path.basename(missing[0][1])}"
    return len(files) > 1, f"track files for all {max(len(files) - 1, 0)} pairs of the {len(files)} cloudid files"


def _check_gettracks(config, strict):
    """
    The track numbers file of gettracks: it exists, has tracks, and ends with the last cloudid file of the period (a
    last file after a genuine time gap excepted).

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    ds, message = _open(_stats_file(config, config["tracknumbers_filebase"]))
    if ds is None:
        return False, message
    with ds:
        ds.set_auto_maskandscale(False)
        last = b"".join(np.asarray(ds["cloudid_files"][-1]).ravel().tolist()).decode().strip("\x00 ")
        n_breaks = int(ds.getncattr("n_chain_breaks")) if "n_chain_breaks" in ds.ncattrs() else 0
        ntracks = int(np.asarray(ds["ntracks"][:]).ravel()[0])
    files, times = _cloudid_files(config)
    # The last cloudid file of the period is the last file of the track numbers, except when it is a genuine gap after the file before it
    # (more than timegap later): it starts no pair, so tracksingle writes no track file for it and it is not in the track numbers
    note = ""
    if files and os.path.basename(files[-1]) != last and len(files) > 1 and os.path.basename(files[-2]) == last:
        calendar = get_calendar(config)
        gap_hours = float(elapsed_seconds(times[-1], times[-2], calendar)) / 3600.0
        if gap_hours >= config["timegap"]:
            note = f", the last cloudid file {os.path.basename(files[-1])} is {gap_hours:.1f} h after the one before (a gap): it starts no pair"
            # A model with no 29 February (E3SM) looks like a gap of 25 h in a leap year when the calendar is the standard one
            if calendar == "standard" and float(elapsed_seconds(times[-1], times[-2], "noleap")) / 3600.0 < config["timegap"]:
                logging.getLogger(__name__).warning(
                    f"The last cloudid file {os.path.basename(files[-1])} is {gap_hours:.1f} h after the one before, but it is "
                    f"{float(elapsed_seconds(times[-1], times[-2], 'noleap')) / 3600.0:.1f} h in a calendar without 29 February: "
                    f"if the data have a noleap calendar (E3SM), set `calendar: noleap`, or their tracks are cut at 29 February.")
            files = files[:-1]
    if not files or os.path.basename(files[-1]) != last:
        return False, f"the last file of the track numbers is {last}, the last cloudid file is {os.path.basename(files[-1]) if files else None}"
    if ntracks <= 1 and period_has_no_features(config):
        return True, f"{EMPTY_NOTE}, last file {last}"
    return ntracks > 1, f"{ntracks - 1} track numbers, last file {last}" + (f", {n_breaks} chain break(s)" if n_breaks else "") + note


def _check_trackstats(config, strict):
    """
    The track statistics: the sparse file exists and has tracks (a period without features has none), and with
    trackstats_dense_netcdf: 1 the trackstats file exists as a dense netCDF file or, with stats_format: rows, as its .rows folder.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    ds, message = _open(_stats_file(config, config["trackstats_sparse_filebase"]))
    if ds is None:
        return False, message
    with ds:
        ntracks = ds.dimensions[config.get("tracks_dimname", "tracks")].size
    # A period without features has no tracks and no dense file: trackstats writes only the empty sparse file
    if ntracks == 0 and period_has_no_features(config):
        return True, EMPTY_NOTE
    # The trackstats file is the dense netCDF file, or its .rows folder with stats_format: rows
    if config.get("trackstats_dense_netcdf", 0) == 1 and not stats_exists(_stats_file(config, config["trackstats_filebase"])):
        return False, "the trackstats file (dense netCDF or .rows folder) does not exist"
    return ntracks > 0, f"{ntracks} tracks"


def _check_identifymcs(config, strict):
    """
    The MCS statistics of identifymcs (radar_feature): the file or .rows folder has is_mcs, track_class and
    track_duration and at least one track.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    if rows_mode(config):
        rs, message = _open_rows(stats_output(config, config.get("mcsradarstats_filebase", "mcs_tracks_")))
        if rs is None:
            return False, message
        missing = [v for v in ("is_mcs", "track_class", "track_duration") if v not in rs.tracks]
        ntracks = len(rs.duration)
        return (not missing and ntracks > 0), (f"variables {missing} are missing" if missing else f"{ntracks} tracks")
    ds, message = _open(_stats_file(config, config.get("mcsradarstats_filebase", "mcs_tracks_")))
    if ds is None:
        return False, message
    with ds:
        missing = [v for v in ("is_mcs", "track_class", "track_duration") if v not in ds.variables]
        ntracks = ds.dimensions[config.get("tracks_dimname", "tracks")].size
    return (not missing and ntracks > 0), (f"variables {missing} are missing" if missing else f"{ntracks} tracks")


def _check_regionprops(config, strict):
    """
    The robust MCS statistics of regionprops (radar_feature): the file or .rows folder exists and its attributes say
    that every pair of the merge/split region properties was computed and no area mismatched.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    if rows_mode(config):
        rs, message = _open_rows(stats_output(config, config["mcsrobust_filebase"]))
        if rs is None:
            return False, message
        attrs = {k: rs.meta["global_attrs"][k] for k in ("n_pairs_not_computed", "n_pairs_area_mismatch") if k in rs.meta["global_attrs"]}
    else:
        ds, message = _open(_stats_file(config, config["mcsrobust_filebase"]))
        if ds is None:
            return False, message
        with ds:
            attrs = {k: ds.getncattr(k) for k in ("n_pairs_not_computed", "n_pairs_area_mismatch") if k in ds.ncattrs()}
    bad = {k: int(v) for k, v in attrs.items() if int(v) != 0}
    if bad or len(attrs) < 2:
        return False, f"attributes {bad or 'n_pairs_*'}: pairs without a merged mask or with a merged mask area different from total_area"
    return True, "all (track, time) pairs have a merged mask"


def _check_mapfeature(config, strict):
    """
    The pixel-level files of mapfeature: one for every cloudid file of the period.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    files, _ = _cloudid_files(config)
    pixel, _, _, _ = subset_files_timerange(config["pixeltracking_outpath"], config["pixeltracking_filebase"],
                                            config["start_basetime"], config["end_basetime"]) \
        if os.path.isdir(config["pixeltracking_outpath"]) else ([], 0, 0, 0)
    return (len(pixel) == len(files) and len(files) > 0), f"{len(pixel)} pixel files for {len(files)} cloudid files"


def _check_speed(config, strict):
    """
    The final statistics of the speed step: the file or .rows folder has movement_speed with at least one finite value (for
    convective cells and generic features also without one: all of them can be too small or too short-lived in a short run).

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    none_ok = not strict and "mcsfinal_filebase" not in config
    # speed_ccs: the movement of the cloud shield must be there too (it can be turned on after a first run)
    needed = {"movement_speed"} | ({"ccs_movement_speed"} if config.get("speed_ccs", False) else set())
    if rows_mode(config):
        rs, message = _open_rows(stats_output(config, config.get("motion_stats_filebase") or config["mcsfinal_filebase"]))
        if rs is None:
            return False, message
        if not needed <= set(rs.meta["vars_2d"]):
            return False, ", ".join(sorted(needed - set(rs.meta["vars_2d"]))) + " is not in the file"
        n_finite = int(np.isfinite(np.asarray(rs["movement_speed"].flat, dtype=float)).sum())
        return n_finite > 0 or none_ok, f"{n_finite} finite speeds"
    ds, message = _open(_stats_file(config, config.get("motion_stats_filebase") or config["mcsfinal_filebase"]))
    if ds is None:
        return False, message
    with ds:
        if not needed <= set(ds.variables):
            return False, ", ".join(sorted(needed - set(ds.variables))) + " is not in the file"
        n_finite = int(np.isfinite(np.ma.filled(ds["movement_speed"][:], np.nan).astype(float)).sum())
    return n_finite > 0 or none_ok, f"{n_finite} finite speeds"


def _check_trackpcp(config, strict):
    """
    The files of the steps in trackpcp_steps exist and are not empty (the names come from
    trackpcp_driver.expected_outputs).

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    from pyflextrkr.trackpcp_driver import expected_outputs
    files = expected_outputs(config)
    missing = [f for f in files if not os.path.isfile(f) or os.path.getsize(f) == 0]
    if missing:
        return False, f"{len(missing)} of {len(files)} files are missing or empty, e.g. {missing[0]}"
    return True, f"{len(files)} files"


CHECKS = {"idfeature": _check_idfeature, "tracksingle": _check_tracksingle, "gettracks": _check_gettracks,
          "trackstats": _check_trackstats, "identifymcs": _check_identifymcs, "regionprops": _check_regionprops,
          "mapfeature": _check_mapfeature, "speed": _check_speed, "trackpcp": _check_trackpcp}


########################################################################################################################
# Tb+PF MCS tracking: the checks of the steps that are specific to it
########################################################################################################################
def _variables_and_tracks(config, filebase):
    """
    The variable names and the number of tracks of a Tb+PF statistics file (dense netCDF or row folder, as stats_format says).

    Args:
        config: dictionary
            Loaded config.
        filebase: string
            File base name (mcstbstats_filebase, mcspfstats_filebase or mcsrobust_filebase).

    Returns:
        names, ntracks, message: set of strings, int, string
            The variables of the file (the [tracks, times, n] PF variables included) and its number of tracks; (None, 0, message)
            if the file does not exist or cannot be read.
    """
    path = stats_output(config, filebase)
    if rows_mode(config):
        rs, message = _open_rows(path)
        if rs is None:
            return None, 0, message
        names = set(rs.meta["vars_1d"]) | set(rs.meta["vars_2d"]) | set(rs.meta.get("vars_entry3d", {}))
        return names, len(rs.duration), ""
    ds, message = _open(path)
    if ds is None:
        return None, 0, message
    with ds:
        return set(ds.variables), ds.dimensions[config.get("tracks_dimname", "tracks")].size, ""


def _check_identifymcs_tb(config, strict):
    """
    The Tb statistics of the MCS: the variables of identifymcs_tb are there and there is at least one MCS track.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    names, ntracks, message = _variables_and_tracks(config, config["mcstbstats_filebase"])
    if names is None:
        return False, message
    needed = ("mcs_status", "ccs_area", "track_duration") + (("track_type",) if config.get("track_idc", False) else ())
    missing = [v for v in needed if v not in names]
    return (not missing and ntracks > 0), (f"variables {missing} are missing" if missing else
                                         f"{ntracks} MCS " + ("and IDC tracks" if config.get("track_idc", False) else "tracks"))


def _check_matchpf(config, strict):
    """
    The PF statistics of the MCS: the variables of the step are there and some (track, time) entries were matched to a cloudid file.

    total_rain is set (0 or more) for every entry that was matched to a cloud of a cloudid file, so the fraction of entries with a
    finite total_rain is the matched fraction. A step that found no cloudid file for any entry has made a file that is complete in
    the variables and empty in the values, and must not pass on its exit code.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        strict: bool
            True: the question is whether the step can be skipped; False: whether the step that just ran made its outputs.

    Returns:
        ok: bool
            True if the outputs are complete.
        message: string
            What was found.
    """
    names, ntracks, message = _variables_and_tracks(config, config["mcspfstats_filebase"])
    if names is None:
        return False, message
    missing = [v for v in ("pf_area", "total_rain", "pf_npf") if v not in names]
    if missing:
        return False, f"variables {missing} are missing"
    # total_rain of every entry: the flat column of a row folder, or the padded [tracks, times] array of a dense file
    path = stats_output(config, config["mcspfstats_filebase"])
    if rows_mode(config):
        rs, _ = _open_rows(path)
        total, n_entries = np.asarray(rs["total_rain"].flat, dtype=float), int(rs.duration.sum())
    else:
        ds, _ = _open(path)
        with ds:
            total = np.ma.filled(ds["total_rain"][:], np.nan).astype(float)
            n_entries = int(np.ma.filled(ds["track_duration"][:], 0).sum())
    n_matched = int(np.isfinite(total).sum())
    return _enough(n_matched, n_entries, "entries of the tracks with PF statistics"), f"{n_matched} of {n_entries} entries ({100.0 * n_matched / max(n_entries, 1):.1f} %) have PF statistics"


def _check_robustmcs(config, strict):
    """
    The robust MCS: the variables of the step are there and there is at least one robust MCS track.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    names, ntracks, message = _variables_and_tracks(config, config["mcsrobust_filebase"])
    if names is None:
        return False, message
    needed = ("pf_mcsstatus", "pf_lifetime", "track_duration") + (("track_type", "idc_source", "mcs_number") if config.get("track_idc", False) else ())
    # (the row tables of the radar definition have the lifecycle stages; the dense step writes them too)
    needed += ("lifecycle_stage",) if config.get("robustmcs_definition") == "radar" else ()
    missing = [v for v in needed if v not in names]
    if missing:
        return False, f"variables {missing} are missing"
    if not config.get("track_idc", False):
        return ntracks > 0, f"{ntracks} robust MCS tracks"
    # With IDC the tracks are both types (only in row tables): count the MCS. A period without any can be right (e.g., a winter month)
    rs, message = _open_rows(stats_output(config, config["mcsrobust_filebase"]))
    if rs is None:
        return False, message
    nmcs = int(np.sum(np.asarray(rs["track_type"]) == 1))
    if nmcs == 0 and ntracks > 0:
        logging.getLogger(__name__).warning("robustmcs: no robust MCS in this period, only IDC")
    return ntracks > 0, f"{nmcs} robust MCS and {ntracks - nmcs} IDC tracks"


def _check_rainmap(config, strict):
    """
    The monthly maps: one file for every calendar month of the period that has pixel-level files (without a trailing
    sliver of a month, see trackpcp_driver.months_of_period), none of them empty.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    from pyflextrkr.rainmap_driver import expected_outputs
    files = expected_outputs(config)
    if not files:
        return False, "no pixel-level files in the period"
    missing = [f for f in files if not os.path.isfile(f) or os.path.getsize(f) == 0]
    if missing:
        return False, f"{len(missing)} of {len(files)} monthly files are missing or empty, e.g. {missing[0]}"
    return True, f"{len(files)} monthly files"


def _check_monthly_stats(config, strict):
    """
    The monthly statistics maps: one file for every calendar month of the period that has pixel-level files (monthly_stats_driver).

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped: the files must also be newer than the row tables of the final
            statistics; False: whether the step that just ran produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    from pyflextrkr.monthly_stats_driver import expected_outputs, stats_level
    files = expected_outputs(config)
    missing = [f for f in files if not os.path.isfile(f) or os.path.getsize(f) == 0]
    if missing or not files:
        return False, f"{len(missing)} of {len(files)} monthly files are missing or empty"
    # Every file opens and has the maps of the level (basic: amounts and counts; all: also the statistics) for every type
    needed = [f"{name}_{v}" for name in (("mcs", "idc") if config.get("track_idc", False) else ("mcs",))
              for v in ("precipitation", "number_pf") + (() if stats_level(config) else ("lifetime_mean",))]
    for path in files:
        ds, message = _open(path)
        if ds is None:
            return False, message
        with ds:
            absent = [v for v in needed if v not in ds.variables]
        if absent:
            return False, f"{os.path.basename(path)}: variables {absent} are missing"
    # Maps that are older than the statistics were made before the last run of the steps before
    changed = _rows_mtime(stats_output(dict(config, stats_format="rows"), config["mcsfinal_filebase"])) if strict else None
    old = [f for f in files if changed is not None and os.path.getmtime(f) < changed]
    if old:
        return False, f"{len(old)} of {len(files)} monthly files are older than the row tables"
    return True, f"{len(files)} monthly files"


def _rows_mtime(folder):
    """
    Time of the last change of the row tables.

    Args:
        folder: string
            Path of the .rows folder.

    Returns:
        mtime: float or None
            None if the folder has no tables or cannot be read.
    """
    try:
        paths = [os.path.join(folder, name) for name in ("meta.json", "tracks.parquet", "entries.parquet")]
        return max((os.path.getmtime(p) for p in paths if os.path.isfile(p)), default=None)
    except OSError:
        return None


def _check_dense_netcdf(config, strict):
    """
    The dense netCDF file of the final statistics (stats_format: rows): it opens, has the tracks and the times of the row folder and the
    variables that were asked for; for the question "can the step be skipped" (strict) it must also be newer than the row tables, which
    the speed step changes. With stats_format: dense the final file is the dense file and only has to open.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        strict: bool
            True: the question is whether the step can be skipped; False: whether the step that just ran made its outputs.

    Returns:
        ok: bool
            True if the outputs are complete.
        message: string
            What was found.
    """
    from pyflextrkr.dense_netcdf_driver import expected_output, source_folder
    if not rows_mode(config):
        ds, message = _open(_stats_file(config, config["mcsfinal_filebase"]))
        if ds is None:
            return False, message
        ds.close()
        return True, "stats_format dense: the final statistics file is the dense file"
    # The row folder (the source) and the dense file next to it
    rs, message = _open_rows(source_folder(config))
    if rs is None:
        return False, message
    path = expected_output(config)
    ds, message = _open(path)
    if ds is None:
        return False, message
    with ds:
        # The size of the arrays against the row folder, and the variables that the config asked for
        tracks_dim, times_dim = rs.meta["tracks_dim"], rs.meta["times_dim"]
        ntracks, width = rs.meta["dims"][tracks_dim], rs.meta["dims"][times_dim]
        if tracks_dim not in ds.dimensions or times_dim not in ds.dimensions:
            return False, f"{os.path.basename(path)} has no {tracks_dim} / {times_dim} dimension"
        if ds.dimensions[tracks_dim].size != ntracks or ds.dimensions[times_dim].size != width:
            return False, (f"{os.path.basename(path)} has {ds.dimensions[tracks_dim].size} tracks x {ds.dimensions[times_dim].size} times, "
                           f"the row folder {ntracks} x {width}")
        missing = [v for v in (config.get("dense_netcdf_variables") or []) if v not in ds.variables]
        if missing:
            return False, f"variables {missing} are missing"
    # A dense file that is older than the row tables was made before the last step that changed them
    if strict:
        changed = _rows_mtime(source_folder(config))
        if changed is None or os.path.getmtime(path) < changed:
            return False, f"{os.path.basename(path)} is older than the row tables"
    return True, f"{ntracks} tracks x {width} times"


def _check_remap(config, strict):
    """
    The remapped input files of the period (remap_driver): all the files in the report of the step exist, and the report
    is of this period and of these settings.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    from pyflextrkr.remap_driver import check_outputs
    return check_outputs(config)


def _check_unchecked(config, strict):
    """
    A step whose outputs are not checked (a conversion or a regridding): it is never skipped (strict: the question "can
    it be skipped" is no) and its outputs pass the check after it ran.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            True: the question is whether the step can be skipped (its outputs are complete); False: whether the step that just ran
            produced its outputs.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    return (not strict), "its outputs are not checked"


def _check_trajectory(config, strict):
    """
    The smooth trajectories (pyflextrkr/trajectory.py): the final statistics have the variables of every mask.

    Args:
        config: dictionary
            Loaded config of the run.
        strict: bool
            Not used: the question "can the step be skipped" and the check after the step are the same.

    Returns:
        ok: bool
            True if the outputs pass the check.
        message: string
            What was found (shown in the log).
    """
    from pyflextrkr.trajectory import _statistics_path, output_names, trajectory_masks
    path, rows = _statistics_path(config)
    ds, message = _open_rows(path) if rows else _open(path)
    if ds is None:
        return False, message
    if rows:
        names = set(ds.meta["vars_2d"])
    else:
        with ds:
            names = set(ds.variables)
    missing = [v for name in trajectory_masks(config) for v in output_names(name) if v not in names]
    return not missing, f"variables {missing} are missing" if missing else "all the trajectory variables are in the file"


CHECKS["trajectory"] = _check_trajectory
CHECKS["dense_netcdf"] = _check_dense_netcdf
CHECKS_TBPF = {"identifymcs": _check_identifymcs_tb, "matchpf": _check_matchpf, "robustmcs": _check_robustmcs, "rainmap": _check_rainmap,
               "monthly_stats": _check_monthly_stats, "dense_netcdf": _check_dense_netcdf, "remap": _check_remap, "preprocess": _check_unchecked, "remap_healpix": _check_unchecked,
               "regrid_mask": _check_unchecked}


def _checks_for(config):
    """
    The check of every step for the feature type of the config: CHECKS, with the Tb+PF versions for feature_type containing tb_pf.

    Args:
        config: dictionary
            Loaded config (feature_type).

    Returns:
        checks: dictionary
            {step: check function(config, strict)}.
    """
    checks = dict(CHECKS)
    if "tb_pf" in str(config.get("feature_type", "")):
        checks.update(CHECKS_TBPF)
    return checks


def check_step_outputs(step, config, strict=True):
    """
    Are the outputs of a step complete?

    Args:
        step: string
            One of STEPS.
        config: dictionary
            Loaded config (load_config).
        strict: bool (default: True)
            True: the question "can this step be skipped" (idfeature must have a cloudid file for every input file).
            False: the check after a step has run (idfeature may have gaps that it logged).

    Returns:
        ok, message: bool, string
            Whether the outputs are complete and what was found.
    """
    checks = _checks_for(config)
    if step not in checks:
        raise ValueError(f"unknown step '{step}', the steps are {STEPS}")
    return checks[step](config, strict)


def run_step(step, config, state, func, client=None, **kwargs):
    """
    Run one pipeline step if its run_<step> flag is on: time it, skip it if its outputs are complete (skip_completed_steps), verify
    its outputs afterwards (verify_step_outputs).

    Args:
        step: string
            One of STEPS.
        config: dictionary
            Loaded config.
        state: dictionary
            {'stale': bool}, shared by the steps of one run: once a step has run, the later steps are not skipped.
        func: callable
            func(config, **kwargs) runs the step.
        client: dask.distributed.Client (default: None)
            Client of the run (for the timing record).
        **kwargs:
            Passed to func.

    Returns:
        result: the return value of func, or None if the step is off or skipped.
    """
    logger = logging.getLogger(__name__)
    if not config.get(f"run_{step}", False):
        return None
    if step in STEPS_AFTER_TRACKSTATS and "empty" not in state and not config.get("run_trackstats", False):
        # Split-job workflows may start after trackstats: detect an empty trackstats file from the earlier job
        if {"trackstats_sparse_filebase", "stats_outpath", "startdate", "enddate"} <= set(config):
            is_empty = trackstats_ntracks(config) == 0 and period_has_no_features(config)
            if is_empty:
                logger.warning(f"{EMPTY_NOTE}: the steps after trackstats are skipped")
            state["empty"] = is_empty
    if state.get("empty") and step in STEPS_AFTER_TRACKSTATS:
        logger.warning(f"Step {step} skipped: {EMPTY_NOTE}")
        return None
    if config.get("skip_completed_steps", False) and not state["stale"]:
        ok, message = check_step_outputs(step, config, strict=True)
        if ok:
            logger.info(f"Step {step} skipped: its outputs are complete ({message})")
            _note_empty(step, config, state)
            return None
        logger.info(f"Step {step} runs: its outputs are not complete ({message})")
    state["stale"] = True
    with timed_step(step, config, client):
        result = func(config, **kwargs)
    if config.get("verify_step_outputs", True):
        ok, message = check_step_outputs(step, config, strict=False)
        if not ok:
            logger.critical(f"Step {step} did not make complete outputs: {message}. Tracking will now exit.")
            sys.exit(1)
        logger.info(f"Step {step} outputs verified: {message}")
    _note_empty(step, config, state)
    return result


STEPS_AFTER_TRACKSTATS = ("identifymcs", "matchpf", "robustmcs", "regionprops", "mapfeature", "speed", "trajectory", "dense_netcdf", "rainmap",
                          "monthly_stats", "trackpcp",
                          "remap_healpix", "regrid_mask")


def _note_empty(step, config, state):
    """
    After trackstats: a period without any tracked feature has nothing for the later steps; remember it in state["empty"].

    Args:
        step: string
            The step that just finished or was skipped.
        config: dictionary
            Loaded config.
        state: dictionary
            Shared state of the run; gets state["empty"] = True when trackstats made zero tracks and no cloudid file has a feature.
    """
    if step == "trackstats" and trackstats_ntracks(config) == 0 and period_has_no_features(config):
        logging.getLogger(__name__).warning(f"{EMPTY_NOTE}: the steps after trackstats are skipped")
        state["empty"] = True
