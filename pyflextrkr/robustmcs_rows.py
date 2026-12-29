"""
Rows-mode robust MCS for Tb+PF tracking (config stats_format: rows).

The robust MCS identification from the PF statistics of robustmcspf.py (Feng et al. 2021: criteria on the PF area, rain rate, skewness
and heavy rain ratio fitted to the duration) and of robustmcspf_saag.py (MCSMIP: PF major axis, heavy rain rate and rain volume), with
row tables as input (the output of matchtbpf_rows) and as output. The definition is chosen by the config key robustmcs_definition:

    feng21   the definition of robustmcspf.define_robust_mcs_pf   (coefs_pf_area, coefs_pf_rr, coefs_pf_skew, coefs_pf_heavyratio, ...)
    mcsmip   the definition of robustmcspf_saag.define_robust_mcs_pf   (mcs_min_rainvol_thresh, heavy_rainrate_thresh, ...)
    radar    the definition of robustmcs_radar.define_robust_mcs_radar, for feature_type tb_pf_radar3d: the largest PF has a major axis of
             at least mcs_pf_majoraxis_thresh and convective echo of 45 dBZ or more for at least mcs_pf_durationthresh hours (Feng et al. 2019).
             The MCS are staged into lifecycle stages (Feng et al. 2019, pyflextrkr/mcs_lifecycle.py): see radar_lifecycle.

With track_idc: True (definition radar) the tables also hold isolated deep convection (IDC, track_type 2 of identifymcs_tb_rows): a
track with a convective core and a PF at the same time for at least idc_pf_durationthresh hours (idc_periods). An MCS from Tb that fails the
radar test is tested as IDC too. Track variables: track_type (1 MCS, 2 IDC), idc_source (0 for an MCS, 1 for IDC from Tb, 2 for an MCS
from Tb that failed the radar MCS test) and mcs_number (1, 2, 3, ... for the MCS in the order of the tracks, 0 for IDC, as in identifymcs_radar).

The tests of the two dense steps are applied to the flat arrays of every track (one position for every valid (track, time) entry of
every track), expression by expression as in the dense modules, so the result is that of the dense step including its behaviour for
NaN values and for a 0 / 0 heavy rain ratio (not an MCS). pf_lifetime counts the times with a PF major axis of at least
mcs_pf_majoraxis_for_lifetime (idc_pf_majoraxis_for_lifetime for IDC). tests/test_robustmcs_rows.py checks that the tables equal what rowstats.dense_to_rows
makes of the dense file of the dense step. The robust tracks are selected from all the tracks and renumbered.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import logging
import os
import shutil
import time
import warnings

import numpy as np

from pyflextrkr.ft_utilities import get_calendar, time_steps
from pyflextrkr.identifymcs_radar import mcs_params_from_config, number_mcs_tracks
from pyflextrkr.identifymcs_tb_rows import TRACK_TYPE_IDC, TRACK_TYPE_MCS
from pyflextrkr.mcs_lifecycle import (_time_axis, classify_lifecycle, effective_constants_text, lifecycle_global_attrs, lifecycle_method,
                                      lifecycle_tracks, lifecycle_variable_attrs, mature_segments, n_lifecycle_stages, upscale_growth)
from pyflextrkr.rowstats import TableBuilder, gather_index, read_tables, subset_tracks, write_rows

DEFINITIONS = ("feng21", "mcsmip", "radar")
# Inputs of the lifecycle staging of the radar definition (Feng et al. 2019): the line is the major axis of the largest convective core,
# the convective and stratiform areas are summed over the PFs of the cold cloud shield (with its merging and splitting clouds)
LIFECYCLE_INPUTS = "line: pf_coremajoraxis__0; convective area: sum of pf_ccarea; stratiform area: sum of pf_sfarea"


def feng21_mcs_periods(pf_majoraxis, pf_area, pf_rainrate, pf_skewness, volrain_all, volrain_heavy, time_res, params, steps=None):
    """
    The robust MCS test of one track by the definition of Feng et al. (2021): at which times is it an MCS?

    The times with a PF major axis in [mcs_pf_majoraxis_thresh, max_pf_majoraxis_thresh] are split into periods where the next one is more than
    mcs_pf_gap time steps later (1: a period has no missing time); a period lasting at least mcs_pf_durationthresh hours is an MCS period if the PF area, rain rate and
    skewness are above the values fitted to its duration (coefs_pf_area, coefs_pf_rr, coefs_pf_skew) for at least that many hours and
    the heavy rain makes more than the fitted fraction (coefs_pf_heavyratio) of the rain volume.

    Args:
        pf_majoraxis, pf_area, pf_rainrate, pf_skewness: float32 arrays [duration]
            Statistics of the largest PF at every time of the track.
        volrain_all, volrain_heavy: float32 arrays [duration]
            Rain volume of all the PF (pf_accumrain summed over the PF) and of their heavy rain (pf_accumrainheavy summed).
        time_res: float
            Hours per time step.
        params: dictionary
            mcs_pf_majoraxis_thresh, max_pf_majoraxis_thresh, mcs_pf_durationthresh, mcs_pf_gap, coefs_pf_area, coefs_pf_rr,
            coefs_pf_skew, coefs_pf_heavyratio.
        steps: int array [duration] (default: None = 0, 1, 2, ...)
            Time step number of every time of the track (ft_utilities.time_steps): hours without data are gaps.

    Returns:
        status: bool array [duration]
            True at the times of the MCS periods.
    """
    status = np.zeros(len(pf_majoraxis), dtype=bool)
    steps = np.arange(len(pf_majoraxis)) if steps is None else steps
    # PF major axis length criteria
    ipfmcs = np.flatnonzero((pf_majoraxis >= params["mcs_pf_majoraxis_thresh"]) & (pf_majoraxis <= params["max_pf_majoraxis_thresh"]))
    nipfmcs = len(ipfmcs)
    # Duration threshold on the whole set of times (strictly longer)
    if nipfmcs == 0 or not nipfmcs * time_res > params["mcs_pf_durationthresh"]:
        return status
    # Periods of consecutive times
    groups = np.split(ipfmcs, np.where(np.diff(steps[ipfmcs]) > params["mcs_pf_gap"])[0] + 1)
    # Loop over the periods: the duration test and the criteria fitted to the duration
    for group in groups:
        # Duration of the period: last step - first step + 1 time steps, in hours
        igroup_duration = np.multiply(steps[group[-1]] - steps[group[0]] + 1, time_res)
        if not igroup_duration >= params["mcs_pf_durationthresh"]:
            continue
        # The PF area, rain rate, skewness and heavy rain ratio that a period of this duration has to exceed
        coefs_area, coefs_rr = params["coefs_pf_area"], params["coefs_pf_rr"]
        coefs_skew, coefs_heavy = params["coefs_pf_skew"], params["coefs_pf_heavyratio"]
        mcs_pfarea = coefs_area[0] + coefs_area[1] * igroup_duration
        mcs_rrskew = coefs_skew[0] + coefs_skew[1] * igroup_duration
        mcs_rravg = coefs_rr[0] + coefs_rr[1] * igroup_duration
        mcs_heavyratio = coefs_heavy[0] + coefs_heavy[1] * igroup_duration
        # Number of hours when the PF exceeds the MCS criteria
        ct_pftimes = np.count_nonzero((pf_area[group] > mcs_pfarea) & (pf_rainrate[group] > mcs_rravg) & (pf_skewness[group] > mcs_rrskew))
        dur_pf = float(ct_pftimes) * time_res
        # Volumetric heavy rain ratio during this period (0 / 0 is NaN: the comparison is False, not an MCS)
        with np.errstate(divide="ignore", invalid="ignore"):
            heavyrain_ratio = 100 * np.nansum(volrain_heavy[group]) / np.nansum(volrain_all[group])
        # Duration of PF satisfying the criteria >= the duration threshold and the heavy rain ratio above the fitted value
        if (dur_pf >= params["mcs_pf_durationthresh"]) & (heavyrain_ratio > mcs_heavyratio):
            status[group] = True
    return status


def mcsmip_mcs_periods(pf_majoraxis, pf_maxrainrate, volrain_all, time_res, params, steps=None):
    """
    The robust MCS test of one track by the MCSMIP definition: at which times is it an MCS?

    The times with a PF major axis in [mcs_pf_majoraxis_thresh, max_pf_majoraxis_thresh] are split into periods where the next one is more than
    mcs_pf_gap time steps later (1: a period has no missing time); a period lasting at least mcs_pf_durationthresh hours is an MCS period if the maximum rain rate is above
    heavy_rainrate_thresh for at least mcs_pf_durationthresh hours and the rain volume is above mcs_min_rainvol_thresh for at least
    mcs_volrain_duration_thresh hours.

    Args:
        pf_majoraxis: float32 array [duration]
            Major axis of the largest PF at every time of the track.
        pf_maxrainrate: float32 array [duration]
            Maximum rain rate of the PF (pf_maxrainrate, largest over the PF).
        volrain_all: float32 array [duration]
            Total rain volume (total_volrain).
        time_res: float
            Hours per time step.
        params: dictionary
            mcs_pf_majoraxis_thresh, max_pf_majoraxis_thresh, mcs_pf_durationthresh, mcs_pf_gap, heavy_rainrate_thresh,
            mcs_min_rainvol_thresh, mcs_volrain_duration_thresh.
        steps: int array [duration] (default: None = 0, 1, 2, ...)
            Time step number of every time of the track (ft_utilities.time_steps): hours without data are gaps.

    Returns:
        status: bool array [duration]
            True at the times of the MCS periods.
    """
    status = np.zeros(len(pf_majoraxis), dtype=bool)
    steps = np.arange(len(pf_majoraxis)) if steps is None else steps
    # PF major axis length criteria
    ipfmcs = np.flatnonzero((pf_majoraxis >= params["mcs_pf_majoraxis_thresh"]) & (pf_majoraxis <= params["max_pf_majoraxis_thresh"]))
    nipfmcs = len(ipfmcs)
    # Duration threshold on the whole set of times (strictly longer)
    if nipfmcs == 0 or not nipfmcs * time_res > params["mcs_pf_durationthresh"]:
        return status
    # Periods of consecutive times
    groups = np.split(ipfmcs, np.where(np.diff(steps[ipfmcs]) > params["mcs_pf_gap"])[0] + 1)
    # Loop over the periods: the duration test and the rain rate and rain volume criteria
    for group in groups:
        igroup_duration = np.multiply(steps[group[-1]] - steps[group[0]] + 1, time_res)
        if not igroup_duration >= params["mcs_pf_durationthresh"]:
            continue
        # Hours with a heavy maximum rain rate and hours with a large rain volume
        ct_maxrrtimes = np.count_nonzero(pf_maxrainrate[group] > params["heavy_rainrate_thresh"])
        ct_volrain = np.count_nonzero(volrain_all[group] > params["mcs_min_rainvol_thresh"])
        dur_maxrr = float(ct_maxrrtimes) * time_res
        dur_volrain = float(ct_volrain) * time_res
        if (dur_maxrr >= params["mcs_pf_durationthresh"]) & (dur_volrain >= params["mcs_volrain_duration_thresh"]):
            status[group] = True
    return status


def radar_mcs_periods(pf_majoraxis, pf_cc45area, time_res, params, steps=None):
    """
    The robust MCS test of one track by the radar definition: at which times is it an MCS?

    The times when the largest PF has a major axis of at least mcs_pf_majoraxis_thresh and convective echo of at least 45 dBZ are split
    into periods where the next one is more than mcs_pf_gap time steps later (1: no missing time). A period of at least mcs_pf_durationthresh hours is an MCS period
    (robustmcs_radar.define_robust_mcs_radar). mcs_pf_durationthresh: 6 with hourly data is the "longer than 5 hours" of Feng et al. (2019).

    Args:
        pf_majoraxis, pf_cc45area: float32 arrays [duration]
            Major axis [km] and area of convective 45-dBZ echo [km^2] of the largest PF at every time of the track.
        time_res: float
            Hours per time step.
        params: dictionary
            mcs_pf_majoraxis_thresh, mcs_pf_durationthresh, mcs_pf_gap.
        steps: int array [duration] (default: None = 0, 1, 2, ...)
            Time step number of every time of the track (ft_utilities.time_steps): hours without data are gaps.

    Returns:
        status: bool array [duration]
            True at the times of the MCS periods.
    """
    status = np.zeros(len(pf_majoraxis), dtype=bool)
    steps = np.arange(len(pf_majoraxis)) if steps is None else steps
    ipfmcs = np.flatnonzero((pf_majoraxis >= params["mcs_pf_majoraxis_thresh"]) & (pf_cc45area > 0))
    # Duration threshold on the whole set of times (at least, as for every period below)
    if len(ipfmcs) == 0 or not len(ipfmcs) * time_res >= params["mcs_pf_durationthresh"]:
        return status
    # Loop over the periods of consecutive times: the duration test
    for group in np.split(ipfmcs, np.where(np.diff(steps[ipfmcs]) > params["mcs_pf_gap"])[0] + 1):
        if (steps[group[-1]] - steps[group[0]] + 1) * time_res >= params["mcs_pf_durationthresh"]:
            status[group] = True
    return status


def idc_periods(core_area, pf_area, offsets, time_res, params):
    """
    The radar test of isolated deep convection, for all the tracks: at which times is there a convective core and a PF?

    Args:
        core_area, pf_area: float arrays [nentries]
            Area [km^2] of the largest convective core and of the largest PF of every entry (flat, track after track; NaN for none).
        offsets: int array [ntracks + 1]
            Start of every track in the flat arrays plus the end of the last.
        time_res: float
            Hours per time step.
        params: dictionary
            idc_core_area_thresh, idc_pf_area_thresh: areas to exceed [km^2] (0: any core / PF, i.e., at least one pixel on any grid).
            idc_pf_durationthresh: minimum total time [hours].

    Returns:
        status: bool array [nentries]
            True at the times with a core and a PF, only for the tracks that pass the duration.
        is_idc: bool array [ntracks]
            The tracks that pass.
    """
    with np.errstate(invalid="ignore"):
        status = (core_area > params["idc_core_area_thresh"]) & (pf_area > params["idc_pf_area_thresh"])
    # Number of such times of every track (a cumulative sum, so that a track without entries gives 0)
    total = np.concatenate([[0], np.cumsum(status)])
    ntimes = total[offsets[1:]] - total[offsets[:-1]]
    is_idc = (ntimes > 0) & (ntimes * time_res >= params["idc_pf_durationthresh"])
    return status & np.repeat(is_idc, np.diff(offsets)), is_idc


def lifecycle_params(config):
    """
    The lifecycle settings of the radar definition: those of identifymcs_radar.mcs_params_from_config (keys mcs_lifecycle_*, defaults:
    method single, line threshold 100 km, gap 1 h, smoothing 0.5 h, stratiform floor median, every MCS staged), with the line series fixed to
    the major axis of the largest convective core (the Tb + radar statistics have no sum of cell diameters) and no track_class selection.

    Args:
        config: dictionary
            Config (the optional mcs_lifecycle_* and mcs_upscale_min_mature_hour keys).

    Returns:
        params: dictionary
            The parameters of mcs_lifecycle.classify_lifecycle.
    """
    params = mcs_params_from_config(config)
    params.update(mcs_lifecycle_line_method="conv_majoraxis", mcs_lifecycle_classes=None)
    return params


def radar_lifecycle(conv_area, line, strat_area, basetime, offsets, stage_track, time_res, params, fillval):
    """
    Lifecycle stages of the tracks (mcs_lifecycle.classify_lifecycle, one track at a time), for the radar definition.

    Args:
        conv_area, line, strat_area: float arrays [nentries]
            Convective area [km^2], line length [km] (major axis of the largest convective core) and stratiform area [km^2] of every
            entry (flat, track after track; NaN counts as 0).
        basetime: float array [nentries]
            Time of every entry [seconds since 1970-01-01].
        offsets: int array [ntracks + 1]
            Start of every track in the flat arrays plus the end of the last.
        stage_track: bool array [ntracks]
            The tracks that can be staged (the MCS); those shorter than mcs_lifecycle_thresh are not staged.
        time_res: float
            Hours per time step.
        params: dictionary
            From lifecycle_params.
        fillval: int
            Value of the tracks and entries that are not staged (the time variables get NaN).

    Returns:
        entry_vars: dictionary {name: array [nentries]}
            lifecycle_stage, lifecycle_cycle.
        track_vars: dictionary {name: array [ntracks] or [ntracks, nstages]}
            lifecycle_index, lifecycle_ncycles, lifecycle_complete_flag, lifecycle_evaluated and, for the single method,
            lifecycle_nmature, lifecycle_erratic_flag, lifecycle_upscale_flag, lifecycle_time_to_{genesis,mature,redeveloping}_hr.
    """
    ntracks, nentries = len(offsets) - 1, int(offsets[-1])
    single = lifecycle_method(params) == "single"
    entry_vars = {name: np.full(nentries, fillval, dtype=np.int16) for name in ("lifecycle_stage", "lifecycle_cycle")}
    track_vars = {"lifecycle_index": np.full((ntracks, n_lifecycle_stages(params)), fillval, dtype=np.int64),
                  "lifecycle_ncycles": np.full(ntracks, fillval, dtype=np.int32),
                  "lifecycle_complete_flag": np.full(ntracks, fillval, dtype=np.int16),
                  "lifecycle_evaluated": np.zeros(ntracks, dtype=np.int16)}
    if single:
        track_vars.update(lifecycle_nmature=np.full(ntracks, fillval, dtype=np.int32), lifecycle_erratic_flag=np.full(ntracks, fillval, dtype=np.int16),
                          lifecycle_upscale_flag=np.full(ntracks, fillval, dtype=np.int16))
        track_vars.update({f"lifecycle_time_to_{name}_hr": np.full(ntracks, np.nan, dtype=np.float32)
                           for name in ("genesis", "mature", "redeveloping")})
    # Loop over the tracks to stage (lifetime of at least mcs_lifecycle_thresh)
    for nt in lifecycle_tracks(np.diff(offsets) * time_res, None, params, np.asarray(stage_track, dtype=bool)):
        sl = slice(offsets[nt], offsets[nt + 1])
        if sl.stop <= sl.start:
            continue
        # The real times of the samples [hours from the first], so that a missing hour is a gap
        time_hours = _time_axis((basetime[sl] - basetime[sl.start]) / 3600.0, sl.stop - sl.start, time_res)
        stage, cycle, index, ncycles, complete = classify_lifecycle(conv_area[sl], line[sl], strat_area[sl], time_res, params,
                                                                    time_hours=time_hours)
        entry_vars["lifecycle_stage"][sl], entry_vars["lifecycle_cycle"][sl] = stage, cycle
        track_vars["lifecycle_index"][nt, :] = index
        track_vars["lifecycle_ncycles"][nt], track_vars["lifecycle_complete_flag"][nt] = ncycles, int(complete)
        track_vars["lifecycle_evaluated"][nt] = 1
        # The single method: mature segments and the natural upscale growth
        if single:
            track_vars["lifecycle_nmature"][nt] = mature_segments(stage, cycle)
            track_vars["lifecycle_erratic_flag"][nt] = int(track_vars["lifecycle_nmature"][nt] >= 2)
            upscale, *times = upscale_growth(stage, time_hours, params["mcs_upscale_min_mature_hour"])
            track_vars["lifecycle_upscale_flag"][nt] = upscale
            for name, value in zip(("genesis", "mature", "redeveloping"), times):
                track_vars[f"lifecycle_time_to_{name}_hr"][nt] = value
    return entry_vars, track_vars


def robustmcs_params(config):
    """
    The config values of the robust MCS definition that is chosen by robustmcs_definition.

    Args:
        config: dictionary
            Config (robustmcs_definition: 'feng21', 'mcsmip' or 'radar', and the keys of that definition). With track_idc: True
            also idc_core_area_thresh, idc_pf_area_thresh (defaults: 0 km^2), idc_pf_durationthresh (default: one time step) and
            idc_pf_majoraxis_for_lifetime (default: 0 km = a PF of any size counts for the pf_lifetime of an IDC).

    Returns:
        definition, params: string, dictionary
            The definition and its parameters.

    Raises:
        ValueError: robustmcs_definition is missing or not one of DEFINITIONS, or a key of the definition is missing.
    """
    definition = config.get("robustmcs_definition")
    if definition not in DEFINITIONS:
        raise ValueError(f"robustmcs_definition must be one of {DEFINITIONS}, not {definition!r}")
    if config.get("track_idc", False) and definition != "radar":
        raise ValueError(f"track_idc needs robustmcs_definition 'radar' (feature_type tb_pf_radar3d), not {definition!r}")
    keys = ["mcs_pf_majoraxis_thresh", "mcs_pf_durationthresh", "mcs_pf_majoraxis_for_lifetime", "mcs_pf_gap"]
    if definition == "feng21":
        keys += ["max_pf_majoraxis_thresh", "coefs_pf_area", "coefs_pf_rr", "coefs_pf_skew", "coefs_pf_heavyratio"]
    elif definition == "radar":
        if "radar3d" not in str(config.get("feature_type", "")):
            raise ValueError("robustmcs_definition 'radar' needs the radar PF statistics of feature_type tb_pf_radar3d")
    else:
        keys += ["max_pf_majoraxis_thresh"]
        keys += ["mcs_min_rainvol_thresh", "heavy_rainrate_thresh", "mcs_volrain_duration_thresh"]
    missing = [k for k in keys if k not in config]
    if missing:
        raise ValueError(f"robustmcs_definition {definition!r} needs the config keys {missing}")
    params = {k: config[k] for k in keys}
    if config.get("track_idc", False):
        params.update(idc_core_area_thresh=config.get("idc_core_area_thresh", 0), idc_pf_area_thresh=config.get("idc_pf_area_thresh", 0),
                      idc_pf_durationthresh=config.get("idc_pf_durationthresh", config.get("datatimeresolution", 0)),
                      idc_pf_majoraxis_for_lifetime=config.get("idc_pf_majoraxis_for_lifetime", 0))
    return definition, params


def define_robust_mcs_pf_rows(config):
    """
    Identify robust MCS based on PF statistics: robustmcspf.define_robust_mcs_pf (robustmcs_definition: feng21) or
    robustmcspf_saag.define_robust_mcs_pf (robustmcs_definition: mcsmip) with row tables as the input (the output of
    matchtbpf_rows) and as the output.

    Args:
        config: dictionary
            Config parameters (robustmcs_definition and the keys of the definition, see robustmcs_params).

    Returns:
        statistics_outfolder: string
            Folder of the row tables, f"{stats_path}{mcsrobust_filebase}{startdate}_{enddate}.rows": the PF tables of the robust MCS
            tracks (renumbered) and their pf_lifetime and pf_mcsstatus. With no robust MCS the tables are empty (a warning is logged)
            and the output check of the run script stops the run.
    """
    logger = logging.getLogger(__name__)
    definition, params = robustmcs_params(config)
    logger.info(f"Identifying robust MCS based on PF statistics (row tables, definition {definition})")

    #########################################################################
    # Read the PF statistics of the MCS
    #########################################################################
    stats_path = config["stats_outpath"]
    startdate, enddate = config["startdate"], config["enddate"]
    statistics_outfolder = f"{stats_path}{config['mcsrobust_filebase']}{startdate}_{enddate}.rows"
    tables = read_tables(f"{stats_path}{config['mcspfstats_filebase']}{startdate}_{enddate}.rows")
    meta, entries = tables.meta, tables.entries
    offsets, duration = tables.offsets, tables.duration
    ntracks, nentries = len(duration), int(offsets[-1])
    time_res = float(meta["global_attrs"]["time_resolution_hour"])
    fillval = meta["attrs"]["mcs_status"]["_FillValue"]
    # The statistics of the largest PF (the first of the nmaxpf), and the PF variables summed or maximized over the PF
    pf_columns = lambda name: np.stack([entries[f"{name}__{j}"] for j in range(meta["vars_entry3d"][name])], axis=1)
    pf_majoraxis = entries["pf_majoraxis__0"]
    if definition == "feng21":
        pf_area, pf_rainrate, pf_skewness = entries["pf_area__0"], entries["pf_rainrate__0"], entries["pf_skewness__0"]
        # Rain volume of all the PF and of their heavy rain: summed over the PF, NaN skipped
        volrain_all, volrain_heavy = np.nansum(pf_columns("pf_accumrain"), axis=1), np.nansum(pf_columns("pf_accumrainheavy"), axis=1)
    elif definition == "radar":
        pf_cc45area = entries["pf_cc45area__0"]
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            pf_maxrainrate = np.nanmax(pf_columns("pf_maxrainrate"), axis=1)
        volrain_all = entries["total_volrain"]

    #########################################################################
    # The robust MCS test, per track
    #########################################################################
    status_flat = np.zeros(nentries, dtype=bool)
    calendar = get_calendar(config)
    if definition == "radar":
        # The rule in use: a config from before December 2026 has 5 for "longer than 5 hours", which is 6 now
        logger.info(f"MCS: PF major axis >= {params['mcs_pf_majoraxis_thresh']} km with convective 45-dBZ echo for at least "
                    f"{params['mcs_pf_durationthresh']} h (mcs_pf_durationthresh)")
    # With track_idc the tables also hold IDC, which are not tested as MCS
    track_idc = config.get("track_idc", False)
    if track_idc and "track_type" not in tables.tracks:
        raise ValueError("track_idc: the PF statistics have no track_type, run identifymcs and matchpf with track_idc: True first")
    tb_type = np.asarray(tables.tracks["track_type"]) if track_idc else np.full(ntracks, TRACK_TYPE_MCS)
    # Loop over the MCS tracks: the times of its MCS periods
    for nt in np.flatnonzero(tb_type == TRACK_TYPE_MCS):
        sl = slice(offsets[nt], offsets[nt + 1])
        if duration[nt] <= 0:
            continue
        # Time step of every entry: hours without data are gaps
        steps = time_steps(entries["base_time"][sl], time_res, calendar)
        if definition == "feng21":
            status_flat[sl] = feng21_mcs_periods(pf_majoraxis[sl], pf_area[sl], pf_rainrate[sl], pf_skewness[sl], volrain_all[sl],
                                                 volrain_heavy[sl], time_res, params, steps)
        elif definition == "radar":
            status_flat[sl] = radar_mcs_periods(pf_majoraxis[sl], pf_cc45area[sl], time_res, params, steps)
        else:
            status_flat[sl] = mcsmip_mcs_periods(pf_majoraxis[sl], pf_maxrainrate[sl], volrain_all[sl], time_res, params, steps)
    # Robust MCS: the tracks with at least one MCS time
    has_status = np.zeros(ntracks, dtype=bool)
    nonempty = duration > 0
    if nonempty.any():
        has_status[nonempty] = np.add.reduceat(status_flat.astype(np.int64), offsets[:-1][nonempty]) > 0
    keep_track = has_status
    if track_idc:
        # IDC: the other tracks with a convective core and a PF; an MCS from Tb that failed the radar test is IDC with idc_source 2
        idc_status, has_core = idc_periods(entries["pf_corearea__0"], entries["pf_area__0"], offsets, time_res, params)
        is_idc = has_core & ~has_status
        track_type = np.where(has_status, TRACK_TYPE_MCS, np.where(is_idc, TRACK_TYPE_IDC, 0)).astype(np.int16)
        idc_source = np.where(is_idc, np.where(tb_type == TRACK_TYPE_MCS, 2, 1), 0).astype(np.int16)
        keep_track = track_type > 0
        logger.info(f"Number of IDC: {np.count_nonzero(is_idc)} ({np.count_nonzero(idc_source == 2)} of them are MCS from Tb that failed the "
                    f"radar MCS test); tracks without a convective core and PF (dropped): {np.count_nonzero(~keep_track)}")
    if not has_status.any():
        logger.warning("No robust MCS found." + ("" if keep_track.any() else " The tables are empty."))
    else:
        logger.info(f"Number of robust MCS: {np.count_nonzero(has_status)}")
    # The tracks that are kept (the robust MCS, with track_idc also the IDC)
    trackid_mcs = np.flatnonzero(keep_track)
    nmcs = len(trackid_mcs)

    #########################################################################
    # The robust tracks, their lifetime with a significant PF, and the PF status of every time
    #########################################################################
    sub = subset_tracks(tables, trackid_mcs)
    # Positions of the entries of the robust tracks in the flat columns, and where each robust track starts in them
    index, sub_offsets = gather_index(offsets, trackid_mcs)
    # Lifetime when a significant PF is present: the times when the largest PF major axis is at least mcs_pf_majoraxis_for_lifetime
    # (for IDC idc_pf_majoraxis_for_lifetime); NaN is a time without a PF
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pf_maxmajoraxis = np.nanmax(pf_columns("pf_majoraxis")[index], axis=1) if nmcs else np.zeros(0, dtype=np.float32)
    lifetime_thresh = np.full(nmcs, params["mcs_pf_majoraxis_for_lifetime"], dtype=float)
    if track_idc:
        lifetime_thresh[track_type[trackid_mcs] == TRACK_TYPE_IDC] = params["idc_pf_majoraxis_for_lifetime"]
    with np.errstate(invalid="ignore"):
        has_pf = np.isfinite(pf_maxmajoraxis) & (pf_maxmajoraxis >= np.repeat(lifetime_thresh, np.diff(sub_offsets)))
    pf_lifetime = np.zeros(0, dtype=np.float32)
    if nmcs:
        pf_lifetime = np.multiply(np.add.reduceat(has_pf.astype(np.int64), sub_offsets[:-1]), time_res).astype(np.float32)
    pf_mcsstatus = np.where(status_flat[index], 1, fillval).astype(np.int64)

    #########################################################################
    # Assemble the row tables
    #########################################################################
    builder = TableBuilder.from_tables(sub)
    # (the dense step gives pf_lifetime no _FillValue, and the netCDF writer adds NaN to a float variable that has none: the file has it)
    builder.add_track_var("pf_lifetime", pf_lifetime, {
        "long_name": "Lifetime when a significant PF is present" if track_idc else "MCS lifetime when a significant PF is present",
        "units": "hour", "_FillValue": np.nan})
    builder.add_entry_var("pf_mcsstatus", pf_mcsstatus, {
        "long_name": "Flag indicating the status of MCS based on PF. 1 = Yes, 0 = No", "units": "unitless", "_FillValue": fillval},
        fill=fillval)
    builder.global_attrs.update({
        "MCS_PF_majoraxis_thresh": params["mcs_pf_majoraxis_thresh"], "MCS_PF_duration_thresh": params["mcs_pf_durationthresh"],
        "PF_PF_min_majoraxis_thresh": params["mcs_pf_majoraxis_for_lifetime"]})
    if track_idc:
        builder.add_track_var("track_type", track_type[trackid_mcs], {
            "long_name": "Type of the track: 1 = MCS, 2 = isolated deep convection (IDC)", "units": "unitless"})
        builder.add_track_var("idc_source", idc_source[trackid_mcs], {
            "long_name": "Where the type comes from: 0 = MCS, 1 = IDC from Tb, 2 = IDC that is an MCS from Tb but failed the radar MCS test",
            "units": "unitless"})
        builder.add_track_var("mcs_number", number_mcs_tracks(track_type[trackid_mcs] == TRACK_TYPE_MCS), {
            "long_name": "Sequential number of the MCS tracks of this file (1, 2, 3, ... in the order of the tracks, tracks with track_type = 1); "
                         "0 = not an MCS", "units": "unitless", "_FillValue": 0})
        builder.add_entry_var("idc_status", np.where((idc_status & np.repeat(is_idc, duration))[index], 1, fillval).astype(np.int64), {
            "long_name": "Times with a convective core and a PF of an IDC track. 1 = Yes", "units": "unitless", "_FillValue": fillval},
            fill=fillval)
        builder.global_attrs.update({k: params[k] for k in ("idc_core_area_thresh", "idc_pf_area_thresh", "idc_pf_durationthresh",
                                                            "idc_pf_majoraxis_for_lifetime")})
    if definition == "radar":
        builder.global_attrs["robustmcs_definition"] = "radar: PF major axis and convective 45-dBZ echo"
        # Lifecycle stages of the MCS (with track_idc not of the IDC)
        lc_params = lifecycle_params(config)
        logger.info(effective_constants_text(lc_params, time_res) + f"; {LIFECYCLE_INPUTS}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            conv_area = np.nansum(pf_columns("pf_ccarea")[index], axis=1)
            strat_area = np.nansum(pf_columns("pf_sfarea")[index], axis=1)
        stage_track = (track_type[trackid_mcs] == TRACK_TYPE_MCS) if track_idc else np.ones(nmcs, dtype=bool)
        entry_vars, track_vars = radar_lifecycle(conv_area, np.asarray(entries["pf_coremajoraxis__0"])[index], strat_area,
                                                 np.asarray(entries["base_time"], dtype=np.float64)[index], sub_offsets, stage_track,
                                                 time_res, lc_params, fillval)
        logger.info(f"Lifecycle staged for {int(track_vars['lifecycle_evaluated'].sum())} MCS, complete (genesis, mature and decay): "
                    f"{int((track_vars['lifecycle_complete_flag'] == 1).sum())}")
        # The attributes of the radar_feature workflow, with the inputs of this one
        lc_attrs, _ = lifecycle_variable_attrs(lc_params, fillval)
        comment = f"Classified by mcs_lifecycle.classify_lifecycle from the PF statistics ({LIFECYCLE_INPUTS})"
        for name, values in entry_vars.items():
            builder.add_entry_var(name, values, dict(lc_attrs[name], comments=comment), fill=fillval)
        for name, values in track_vars.items():
            if name == "lifecycle_index":
                builder.add_track2d_var(name, values, "lifestages", dict(lc_attrs[name], comments=comment))
            else:
                builder.add_track_var(name, values, dict(lc_attrs[name], comments=comment))
        builder.global_attrs.update(lifecycle_global_attrs(lc_params, time_res))
        builder.global_attrs["mcs_lifecycle_inputs"] = LIFECYCLE_INPUTS
    elif definition == "feng21":
        builder.global_attrs.update({k: params[k] for k in ("coefs_pf_area", "coefs_pf_rr", "coefs_pf_skew", "coefs_pf_heavyratio")})
    else:
        builder.global_attrs.update({k: params[k] for k in ("heavy_rainrate_thresh", "mcs_min_rainvol_thresh",
                                                           "mcs_volrain_duration_thresh")})
    builder.global_attrs["Created_on"] = time.ctime(time.time())
    out_tables = builder.build()

    #########################################################################
    # Write output
    #########################################################################
    logger.info(f"Writing {statistics_outfolder}")
    if os.path.isdir(statistics_outfolder):
        shutil.rmtree(statistics_outfolder)
    write_rows(out_tables, statistics_outfolder)
    logger.info(f"{statistics_outfolder}")
    return statistics_outfolder
