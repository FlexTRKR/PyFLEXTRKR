"""
Utility functions: read the config file, set up logging, find input files by time, and handle calendars, pixel areas and subsets.
"""
import numpy as np
import os, fnmatch, sys, glob, socket, uuid, warnings
import datetime, calendar, time, cftime
from pytz import utc
import yaml
import xarray as xr
import pandas as pd
import logging
from scipy.sparse import csr_matrix


def utc_datetime(seconds):
    """
    The UTC datetime of Epoch seconds, also before 1970: datetime.fromtimestamp raises OSError for negative times on Windows (model runs
    with early years), so the time is added to the epoch instead.

    Args:
        seconds: float
            Epoch seconds (UTC), may be negative.

    Returns:
        time: datetime.datetime (timezone-aware, UTC)
    """
    return datetime.datetime(1970, 1, 1, tzinfo=utc) + datetime.timedelta(seconds=float(seconds))

def setup_logging():
    """
    Set the logging message level

    Args:
        None.

    Returns:
        None.
    """
    logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO)

def load_config(config_file, make_dirs=True):
    """
    Load configuration file, set paths and update the configuration dictionary.

    Args:
        config_file: string
            Path to a config file.
        make_dirs: bool
            Create the tracking, stats and pixel-level output directories under root_path (default True).
            False for reading a config only (e.g. the plotting scripts, which also work on tracking
            outputs that you cannot write to).

    Returns:
        config: dictionary
            Dictionary containing config parameters.
    """
    logger = logging.getLogger(__name__)
    # Read configuration from yaml file
    stream = open(config_file, "r")
    config = yaml.full_load(stream)

    # Get start/end dates
    startdate = config.get("startdate", None)
    enddate = config.get("enddate", None)
    # Get start/end date from input files if not specified
    if startdate is None or enddate is None:
        # The dates cannot be derived from the files of sub-folders (the search below reads one folder only)
        if config.get("clouddata_subdir_format", None) is not None:
            raise ValueError(
                "startdate and enddate must be set in the config when clouddata_subdir_format is set."
            )
        # Get start/end Epoch time from all input files
        start_basetime, end_basetime = get_start_end_basetime_from_filenames(
            config["clouddata_path"],
            config["databasename"],
            time_format=config["time_format"],
        )
        # Update start/end date
        if startdate is None:
            startdate = pd.to_datetime(start_basetime, unit='s').strftime("%Y%m%d.%H%M")
        if enddate is None:
            enddate = pd.to_datetime(end_basetime, unit='s').strftime("%Y%m%d.%H%M")
        # Update config
        config.update(
            {
                "startdate": startdate,
                "enddate": enddate,
            }
        )
        logger.info(f"startdate/enddate not specified in config.")
        logger.info(f"startdate/enddate calculated from all input files, startdate: {startdate}, enddate: {enddate}")

    # Set up tracking output file locations
    tracking_outpath = config["root_path"] + "/" + config["tracking_path_name"] + "/"
    stats_outpath = config["root_path"] + "/" + config["stats_path_name"] + "/"
    pixeltracking_outpath = config["root_path"] + "/" + config["pixel_path_name"] + "/" + \
                            config["startdate"] + "_" + config["enddate"] + "/"
    cloudid_filebase = "cloudid_"
    singletrack_filebase = "track_"
    tracknumbers_filebase = "tracknumbers_"
    trackstats_filebase = "trackstats_"
    trackstats_sparse_filebase = "trackstats_sparse_"

    # Optional parameters (default values if not in config file)
    trackstats_dense_netcdf = config.get("trackstats_dense_netcdf", 0)
    geolimits = config.get("geolimits", [-90., -360., 90., 360.])
    area_method = config.get("area_method", "fixed")

    # Create output directories
    if make_dirs:
        os.makedirs(tracking_outpath, exist_ok=True)
        os.makedirs(stats_outpath, exist_ok=True)
        os.makedirs(pixeltracking_outpath, exist_ok=True)

    # Set grid_area_file path if area_method is "latlon"
    if area_method == "latlon":
        grid_area_file = config.get(
            "grid_area_file",
            stats_outpath + "grid_area_from_latlon.nc",
        )
    else:
        grid_area_file = None

    # Calculate basetime for start and end date
    start_basetime = get_basetime_from_string(startdate)
    end_basetime = get_basetime_from_string(enddate)
    # Add newly defined variables to config
    config.update(
        {
            "tracking_outpath": tracking_outpath,
            "stats_outpath": stats_outpath,
            "pixeltracking_outpath": pixeltracking_outpath,
            "cloudid_filebase": cloudid_filebase,
            "singletrack_filebase": singletrack_filebase,
            "tracknumbers_filebase": tracknumbers_filebase,
            "trackstats_filebase": trackstats_filebase,
            "trackstats_sparse_filebase": trackstats_sparse_filebase,
            "trackstats_dense_netcdf": trackstats_dense_netcdf,
            "start_basetime": start_basetime,
            "end_basetime": end_basetime,
            "geolimits": geolimits,
            "area_method": area_method,
            "grid_area_file": grid_area_file,
        }
    )
    return config

def get_basetime_from_string(datestring):
    """
    Calculate base time (Epoch time) from a string.

    Args:
        datestring: string (yyyymodd.hhmm)
            String containing date & time.

    Returns:
        base_time: int
            Epoch time in seconds.
    """
    logger = logging.getLogger(__name__)
    TEMP_starttime = datetime.datetime(int(datestring[0:4]),
                                       int(datestring[4:6]),
                                       int(datestring[6:8]),
                                       int(datestring[9:11]),
                                       int(datestring[11:]),
                                       0, tzinfo=utc)
    base_time = calendar.timegm(TEMP_starttime.timetuple())
    return base_time

def get_basetime_from_filename(
    data_path,
    data_basename,
    time_format="yyyymodd_hhmmss",
):
    """
    Calculate base time (Epoch time) from filenames.

    Args:
        data_path: string
            Data directory name.
        data_basename: string
            Data base name.
        time_format: string (optional, default="yyyymodd_hhmmss")
            Specify file time format to extract date/time.
    Returns:
        data_filenames: list
            List of data filenames.
        files_basetime: numpy array
            Array of file base time.
        files_datestring: list
            List of file date string.
        files_timestring: list
            List of file time string.

    """
    logger = logging.getLogger(__name__)
    # Isolate all possible files
    filenames = sorted(fnmatch.filter(os.listdir(data_path), data_basename + '*'))

    # Loop through files, identifying files within the startdate - enddate interval
    nleadingchar = len(data_basename)

    data_filenames = [None]*len(filenames)
    files_timestring = [None]*len(filenames)
    files_datestring = [None]*len(filenames)
    files_basetime = np.full(len(filenames), -9999, dtype=int)

    yyyy_idx = time_format.find("yyyy")
    mo_idx = time_format.find("mo")
    dd_idx = time_format.find("dd")
    hh_idx = time_format.find("hh")
    mm_idx = time_format.find("mm")
    ss_idx = time_format.find("ss")

    # Add basetime character counts to get the actual date/time string positions
    yyyy_idx = nleadingchar + yyyy_idx
    mo_idx = nleadingchar + mo_idx if (mo_idx != -1) else None
    dd_idx = nleadingchar + dd_idx if (dd_idx != -1) else None
    hh_idx = nleadingchar + hh_idx if (hh_idx != -1) else None
    mm_idx = nleadingchar + mm_idx if (mm_idx != -1) else None
    ss_idx = nleadingchar + ss_idx if (ss_idx != -1) else None

    # Loop over each file
    for ii, ifile in enumerate(filenames):
        year = ifile[yyyy_idx:yyyy_idx+4]
        month = ifile[mo_idx:mo_idx+2] if (mo_idx is not None) else '01'
        day = ifile[dd_idx:dd_idx+2] if (dd_idx is not None) else '01'
        # If hour, minute, second is not in time_format, assume 0
        hour = ifile[hh_idx:hh_idx+2] if (hh_idx is not None) else '00'
        minute = ifile[mm_idx:mm_idx+2] if (mm_idx is not None) else '00'
        second = ifile[ss_idx:ss_idx+2] if (ss_idx is not None) else '00'

        # Check month, day, hour, minute, second valid values
        if (0 <= int(month) <= 12) & (0 <= int(day) <= 31) & \
           (0 <= int(hour) <= 23) & (0 <= int(minute) <= 59) & (0 <= int(second) <= 59):
            TEMP_filetime = datetime.datetime(int(year), int(month), int(day),
                                            int(hour), int(minute), int(second), tzinfo=utc)
            files_basetime[ii] = calendar.timegm(TEMP_filetime.timetuple())
        else:
            logger.warning(f'File has invalid date/time, will not be included in processing: {ifile}')
            pass
        files_datestring[ii] = year + month + day
        files_timestring[ii] = hour + minute + second
        data_filenames[ii] = data_path + ifile
    return (
        data_filenames,
        files_basetime,
        files_datestring,
        files_timestring,
    )

def list_input_subdirs(
    data_path,
    subdir_format,
    start_basetime,
    end_basetime,
    pad_days=1,
):
    """
    List the sub-folders of an input data directory that can hold files of a time range.

    Large data sets are often stored in one sub-folder per day (e.g., YYYYMMDD) to keep the number of
    files per folder small. Only the folders of the days within the time range are looked up, instead of
    listing every folder of the data set.

    Args:
        data_path: string
            Input data directory name.
        subdir_format: string
            strftime pattern of the sub-folder name relative to data_path, with a resolution of one day
            or coarser, e.g., "%Y%m%d" (one folder per day), "%Y/%m/%d" (nested year/month/day folders),
            "%Y%m" (one folder per month; a folder is listed once).
        start_basetime: int
            Start base time (Epoch time).
        end_basetime: int
            End base time (Epoch time).
        pad_days: int (optional, default=1)
            Number of days added before the start and after the end of the time range. The padding
            finds a file that is stored in the folder of a neighboring day, at the cost of two more
            folder reads.

    Returns:
        folders: list
            Existing sub-folders (full path with the trailing "/"), in time order, without duplicates.
            A folder that does not exist (e.g., a day without data) is skipped.
    """
    # First and last day (UTC) to look up
    one_day = datetime.timedelta(days=1)
    first_day = utc_datetime(start_basetime).date() - pad_days * one_day
    last_day = utc_datetime(end_basetime).date() + pad_days * one_day

    # Folder name of each day; a pattern coarser than a day gives the same folder for many days
    folders = []
    day = first_day
    while day <= last_day:
        folder = os.path.join(data_path, day.strftime(subdir_format)) + "/"
        if folder not in folders and os.path.isdir(folder):
            folders.append(folder)
        day += one_day
    return folders


def subset_files_timerange(
    data_path,
    data_basename,
    start_basetime,
    end_basetime,
    time_format="yyyymodd_hhmmss",
    subdir_format=None,
):
    """
    Subset files within given start and end time.

    Args:
        data_path: string
            Data directory name.
        data_basename: string
            Data base name.
        start_basetime: int
            Start base time (Epoch time).
        end_basetime: int
            End base time (Epoch time).
        time_format: string (optional, default="yyyymodd_hhmmss")
            Specify file time format to extract date/time.
        subdir_format: string (optional, default=None)
            strftime pattern of the sub-folders of data_path that hold the files, e.g., "%Y%m%d" for one
            folder per day (see list_input_subdirs). Only the folders of the days within the time range
            are read. None: the files are directly in data_path.

    Returns:
        data_filenames: list
            List of data file names with full path.
        files_basetime: numpy array
            Array of file base time.
        files_datestring: list
            List of file date string.
        files_timestring: list
            List of file time string.
    """
    logger = logging.getLogger(__name__)
    if subdir_format is None:
        # Get basetime for all files in data_path
        data_filenames, files_basetime, \
        files_datestring, files_timestring = get_basetime_from_filename(
            data_path, data_basename, time_format=time_format,
        )
    else:
        # Get basetime for the files in the sub-folders of the days within the time range
        data_filenames, files_datestring, files_timestring = [], [], []
        files_basetime = np.array([], dtype=int)
        for folder in list_input_subdirs(data_path, subdir_format, start_basetime, end_basetime):
            folder_info = get_basetime_from_filename(folder, data_basename, time_format=time_format)
            data_filenames += folder_info[0]
            files_basetime = np.concatenate((files_basetime, folder_info[1]))
            files_datestring += folder_info[2]
            files_timestring += folder_info[3]
        # Sort by time, so that the order does not depend on the order of the folders
        order = np.argsort(files_basetime, kind="stable")
        files_basetime = files_basetime[order]
        data_filenames = [data_filenames[i] for i in order]
        files_datestring = [files_datestring[i] for i in order]
        files_timestring = [files_timestring[i] for i in order]

    # Find basetime within the given range
    fidx = np.where((files_basetime >= start_basetime) & (files_basetime <= end_basetime))[0]
    # Subset filenames, dates, times
    data_filenames = np.array(data_filenames)[fidx].tolist()
    files_basetime = files_basetime[fidx]
    files_datestring = np.array(files_datestring)[fidx].tolist()
    files_timestring = np.array(files_timestring)[fidx].tolist()

    return (
        data_filenames,
        files_basetime,
        files_datestring,
        files_timestring,
    )

def match_pairs_to_files(basetime, file_basetimes, dt_thresh):
    """
    Assign the (track, time) entries of a track statistics array to the pixel/cloudid files they belong to.

    For every file this returns what the drivers used to get with
        np.where(np.abs(basetime - file_basetime) < dt_thresh)
    but in one pass over the valid entries instead of one pass over the whole dense [tracks, times] array
    per file (1.8 s per file for a month of 240,000 tracks x 550 times, 4 hours for 8,900 files).

    Args:
        basetime: np.array, shape [tracks, times]
            Base time of each track at each time [seconds], NaN where the track has no data.
        file_basetimes: array-like, shape [nfiles]
            Base time of each file [seconds].
        dt_thresh: float
            An entry belongs to a file if |basetime - file_basetime| < dt_thresh [seconds]
            (an entry can belong to several files if dt_thresh is larger than half the file spacing).

    Returns:
        pairs: list of nfiles tuples (itrack, itime)
            Index arrays (int64) of the entries of each file, in the order np.where gives:
            by track, then by time.
    """
    valid_track, valid_time = np.nonzero(np.isfinite(basetime))
    pair_basetime = basetime[valid_track, valid_time]
    order = np.argsort(pair_basetime, kind="stable")
    sorted_basetime = pair_basetime[order]
    file_basetimes = np.asarray(file_basetimes, dtype=float)
    # entries with  file_basetime - dt_thresh < basetime < file_basetime + dt_thresh
    first = np.searchsorted(sorted_basetime, file_basetimes - dt_thresh, side="right")
    last = np.searchsorted(sorted_basetime, file_basetimes + dt_thresh, side="left")
    pairs = []
    for ifile in range(len(file_basetimes)):
        # sorting the positions restores the (track, time) order of np.where
        idx = np.sort(order[first[ifile]:max(last[ifile], first[ifile])])
        pairs.append((valid_track[idx], valid_time[idx]))
    return pairs


def data_time_windows(data_basetimes, mode="prior", window_sec=3600.0, tolerance_sec=None):
    """
    Time interval of the track times that belong to each data record.

    A data record is valid at time T and represents a period of window_sec:
        prior   : the period before T, i.e. (T - window_sec, T]     (accumulation ending at T, e.g. MRMS QPE)
        after   : the period after T, i.e. [T, T + window_sec)       (accumulation starting at T)
        nearest : [T - tolerance_sec, T + tolerance_sec)             (instantaneous data matched to the nearest track
                  time; tolerance_sec defaults to window_sec / 2)

    Args:
        data_basetimes: array-like, shape [n]
            Valid time of each data record [Epoch seconds].
        mode: string
            "prior", "after" or "nearest".
        window_sec: float
            Period represented by one data record [seconds].
        tolerance_sec: float, optional
            Half width of the "nearest" window [seconds].

    Returns:
        start, end: np.array, shape [n]
            Interval bounds [Epoch seconds].
        closed: string
            "right" for (start, end], "left" for [start, end).
    """
    t = np.asarray(data_basetimes, dtype=float)
    if mode == "prior":
        return t - window_sec, t, "right"
    if mode == "after":
        return t, t + window_sec, "left"
    if mode == "nearest":
        tol = 0.5 * window_sec if tolerance_sec is None else float(tolerance_sec)
        return t - tol, t + tol, "left"
    raise ValueError(f"time_match must be 'prior', 'after' or 'nearest', not '{mode}'")


def match_pairs_to_windows(basetime, window_start, window_end, closed="right"):
    """
    Assign the (track, time) entries of a track statistics array to time windows, in one pass over the valid entries
    (the generalization of match_pairs_to_files to an interval per data record: e.g. all 5-minute track times of
    the hour that an hourly accumulation covers).

    Args:
        basetime: np.array, shape [tracks, times]
            Base time of each track at each time [seconds], NaN where the track has no data.
        window_start, window_end: array-like, shape [nwindows]
            Interval bounds [seconds].
        closed: string
            "right": window_start < basetime <= window_end; "left": window_start <= basetime < window_end.

    Returns:
        pairs: list of nwindows tuples (itrack, itime)
            Index arrays (int64) of the entries of each window, by track then by time. An entry belongs to
            more than one window only if the windows overlap.
    """
    valid_track, valid_time = np.nonzero(np.isfinite(basetime))
    pair_basetime = basetime[valid_track, valid_time]
    order = np.argsort(pair_basetime, kind="stable")
    sorted_basetime = pair_basetime[order]
    window_start = np.asarray(window_start, dtype=float)
    window_end = np.asarray(window_end, dtype=float)
    if closed not in ("right", "left"):
        raise ValueError(f"closed must be 'right' or 'left', not {closed!r}")
    side = "right" if closed == "right" else "left"
    first = np.searchsorted(sorted_basetime, window_start, side=side)
    last = np.searchsorted(sorted_basetime, window_end, side=side)
    pairs = []
    empty_idx = np.zeros(0, dtype=np.int64)
    for iwin in range(len(window_start)):
        if not (np.isfinite(window_start[iwin]) and np.isfinite(window_end[iwin])):
            pairs.append((empty_idx, empty_idx))
            continue
        idx = np.sort(order[first[iwin]:max(last[iwin], first[iwin])])
        pairs.append((valid_track[idx], valid_time[idx]))
    return pairs


def get_start_end_basetime_from_filenames(
    data_path,
    data_basename,
    time_format="yyyymodd_hhmmss",
):
    """
    Get start and end basetime from filenames.

    Args:
        data_path: string
            Data directory name.
        data_basename: string
            Data base name.
        time_format: string (optional, default="yyyymodd_hhmmss")
            Specify file time format to extract date/time.

    Returns:
        start_basetime: int
            Start base time (Epoch time).
        end_basetime: int
            End base time (Epoch time).
    """
    logger = logging.getLogger(__name__)
    # Get basetime for all files
    data_filenames, files_basetime, \
    files_datestring, files_timestring = get_basetime_from_filename(
        data_path, data_basename, time_format=time_format,
    )
    # Get min/max basetimes
    start_basetime = np.nanmin(files_basetime)
    end_basetime = np.nanmax(files_basetime)
    return (start_basetime, end_basetime)

def get_timestamp_from_filename_single(
    filename,
    data_basename,
    time_format="yyyymodd_hhmmss",
):
    """
    Calculate Timestamp from a filename.

    Args:
        filename: string
            File name.
        data_basename: string
            Data base name.
        time_format: string (optional, default="yyyymodd_hhmmss")
            Specify file time format to extract date/time.
    Returns:
        file_timestamp: Pandas Timestamp
            Timestamp of the file.
    """
    logger = logging.getLogger(__name__)
    nleadingchar = len(data_basename)

    yyyy_idx = time_format.find("yyyy")
    mo_idx = time_format.find("mo")
    dd_idx = time_format.find("dd")
    hh_idx = time_format.find("hh")
    mm_idx = time_format.find("mm")
    ss_idx = time_format.find("ss")

    # Add basetime character counts to get the actual date/time string positions
    yyyy_idx = nleadingchar + yyyy_idx
    mo_idx = nleadingchar + mo_idx
    dd_idx = nleadingchar + dd_idx
    hh_idx = nleadingchar + hh_idx if (hh_idx != -1) else None
    mm_idx = nleadingchar + mm_idx if (mm_idx != -1) else None
    ss_idx = nleadingchar + ss_idx if (ss_idx != -1) else None

    # Remove path from filename
    ifile = os.path.basename(filename)
    year = ifile[yyyy_idx:yyyy_idx + 4]
    month = ifile[mo_idx:mo_idx + 2]
    day = ifile[dd_idx:dd_idx + 2]
    # If hour, minute, second is not in time_format, assume 0
    hour = ifile[hh_idx:hh_idx + 2] if (hh_idx is not None) else '00'
    minute = ifile[mm_idx:mm_idx + 2] if (mm_idx is not None) else '00'
    second = ifile[ss_idx:ss_idx + 2] if (ss_idx is not None) else '00'

    # Check month, day, hour, minute, second valid values
    if (0 <= int(month) <= 12) & (0 <= int(day) <= 31) & \
            (0 <= int(hour) <= 23) & (0 <= int(minute) <= 59) & (0 <= int(second) <= 59):
        file_timestamp = pd.Timestamp(f"{year}-{month}-{day}T{hour}:{minute}:{second}")
    else:
        logger.warning(f'File has invalid date/time, will return timestampe as NaN: {filename}')
        file_timestamp = np.nan
    return file_timestamp

########################################################################################################################
# Calendar of the data: time differences between files
########################################################################################################################
# Values of the config key `calendar` and the calendar each one means
CALENDAR_NAMES = {
    "standard": "standard", "gregorian": "standard", "proleptic_gregorian": "standard",
    "noleap": "noleap", "no_leap": "noleap", "365_day": "noleap",
}


def get_calendar(config):
    """
    The calendar of the data, from the config key `calendar`.

    The file names and the times of the data are read as dates of the Gregorian calendar (seconds since 1970, `base_time`). A model with
    a noleap calendar (E3SM) has no 29 February, so in a leap year its files go from 28 February 23:00 to 1 March 00:00, which is 1 hour
    in the model and 25 hours in the Gregorian calendar. With `calendar: noleap` the tests that decide whether two files are consecutive
    (tracksingle, gettracks, the step checks, the stitching) use the time in the model calendar (elapsed_seconds). The stored times and file
    names do not change.

    Args:
        config: dictionary
            Loaded config; the key `calendar` is optional.

    Returns:
        calendar: string
            'standard' (the key is absent or null: the Gregorian calendar, the behavior before this key) or 'noleap'.

    Raises:
        ValueError: if the key has another value.
    """
    value = config.get("calendar")
    if value is None:
        return "standard"
    name = CALENDAR_NAMES.get(str(value).lower())
    if name is None:
        raise ValueError(f"calendar must be one of {sorted(CALENDAR_NAMES)} (or null = standard), not {value!r}")
    return name


def elapsed_seconds(t_new, t_ref, calendar="standard"):
    """
    Time between two instants [s] in the calendar of the data.

    Args:
        t_new, t_ref: float, int or array-like
            Epoch time [s] of the instants, the Gregorian calendar of the file names (numpy broadcasting applies).
        calendar: string (default: 'standard')
            'standard': the difference of the two times. 'noleap': the difference minus the 29 Februaries (86,400 s each)
            between the two times, so that 28 February 23:00 -> 1 March 00:00 of a leap year is 3,600 s. A value from get_calendar.

    Returns:
        seconds: float or numpy array of float
            t_new - t_ref in that calendar (negative if t_new is before t_ref).

    Raises:
        ValueError: if the calendar is not 'standard' or 'noleap'.
    """
    new = np.asarray(t_new, dtype=float)
    ref = np.asarray(t_ref, dtype=float)
    if calendar == "standard":
        return new - ref
    if calendar != "noleap":
        raise ValueError(f"calendar must be 'standard' or 'noleap', not {calendar!r}")
    seconds = new - ref
    finite = np.isfinite(seconds)
    if seconds.size == 0 or not np.any(finite):
        return seconds
    # The years the two times (finite entries only) fall in; datetime avoids pandas' 1678-2262 ns range limit
    new_b, ref_b = np.broadcast_arrays(new, ref)
    t_min = float(min(new_b[finite].min(), ref_b[finite].min()))
    t_max = float(max(new_b[finite].max(), ref_b[finite].max()))
    first_year = utc_datetime(t_min).year
    last_year = utc_datetime(t_max).year
    for year in range(first_year, last_year + 1):
        # A leap year: remove the part of its 29 February that lies between the two times
        if (year % 4 == 0 and year % 100 != 0) or year % 400 == 0:
            day_start = float(datetime.datetime(year, 2, 29, tzinfo=utc).timestamp())
            day_end = day_start + 86400.0
            seconds = seconds - (np.clip(new, day_start, day_end) - np.clip(ref, day_start, day_end))
    return seconds


def time_steps(basetime, time_resolution, calendar="standard"):
    """
    The time step number of every sample of a track, so that hours without data count as a gap.

    The index of a sample is not a time: a file that is missing leaves no sample, and the samples before and after it are neighbors in
    the index. Here every step is the time since the sample before it, rounded to whole time steps (at least 1, so that files a few
    minutes off the regular times are still consecutive).

    Args:
        basetime: array-like [nsamples]
            Epoch time [s] of the samples, ascending.
        time_resolution: float
            Hours per time step (datatimeresolution).
        calendar: string (default: 'standard')
            'standard' or 'noleap' (from get_calendar): with 'noleap' 28 February 23:00 -> 1 March 00:00 is one hourly step.

    Returns:
        steps: int array [nsamples]
            0 for the first sample. 0, 1, 2, ... if no data are missing, and also (with a warning) if a time is not known: not finite,
            a fill value (0 or -9999), or earlier than the one before it. Other negative times are valid: they are before 1970.
    """
    basetime = np.asarray(basetime, dtype=float)
    if len(basetime) < 2:
        return np.arange(len(basetime))
    # Without all the times the gaps are not known: the index is the step
    known = np.isfinite(basetime) & (basetime != 0) & (basetime != -9999)
    if not known.all() or np.any(np.diff(basetime) < 0):
        warnings.warn("time_steps: a track has a base time that is missing or out of order, its data gaps are not taken into account",
                      RuntimeWarning, stacklevel=2)
        return np.arange(len(basetime))
    step = np.rint(elapsed_seconds(basetime[1:], basetime[:-1], calendar) / 3600.0 / time_resolution).astype(np.int64)
    return np.concatenate([[0], np.cumsum(np.maximum(step, 1))])


def convert_to_cftime(datetime, calendar):
    """
    Convert a pandas.Timestamp object to a cftime object based on the calendar type.
    Return pandas.Timestamp for standard calendars that don't need conversion.

    Args:
        datetime: pandas.Timestamp
            Timestamp object to convert.
        calendar: str
            Calendar type.

    Returns:
        cftime object.
    """
    # Standard/Gregorian/Proleptic Gregorian calendars can often use pandas Timestamps directly
    if calendar in ['proleptic_gregorian', 'gregorian', 'standard']:
        return datetime
    if calendar == 'noleap':
        return cftime.DatetimeNoLeap(datetime.year, datetime.month, datetime.day, datetime.hour, datetime.minute)
    elif calendar == '360_day':
        return cftime.Datetime360Day(datetime.year, datetime.month, datetime.day, datetime.hour, datetime.minute)
    else:
        raise ValueError(f"Unsupported calendar type: {calendar}")
    
def convert_cftime_to_standard(cftime_times):
    """
    Convert cftime objects to pandas Timestamps (proleptic_gregorian calendar)
    
    Args:
        cftime_times: cftime object or array-like
            Single cftime datetime object or array of cftime datetime objects
    
    Returns:
        pandas.DatetimeIndex or pandas.Timestamp: 
            DatetimeIndex with proleptic_gregorian calendar if input is array-like,
            or a single Timestamp if input is a single cftime object
    """
    # Check if input is a single cftime object (has year attribute directly)
    is_single_object = hasattr(cftime_times, 'year')
    
    # If single object, convert it to a list with one element
    if is_single_object:
        cftime_list = [cftime_times]
    else:
        cftime_list = cftime_times
    
    # Extract date components from cftime objects
    timestamps = []
    for t in cftime_list:
        # Extract time components from the cftime object
        dt_components = {
            'year': t.year,
            'month': t.month,
            'day': t.day,
            'hour': t.hour if hasattr(t, 'hour') else 0,
            'minute': t.minute if hasattr(t, 'minute') else 0,
            'second': t.second if hasattr(t, 'second') else 0
        }
        # Create a pandas timestamp with the same components (proleptic_gregorian)
        timestamps.append(pd.Timestamp(**dt_components))
    
    # Return either a single Timestamp or a DatetimeIndex based on input type
    if is_single_object:
        return timestamps[0]
    else:
        return pd.DatetimeIndex(timestamps)
    
def subset_ds_geolimit(
        ds_in,
        config,
        x_coordname=None,
        y_coordname=None,
        x_dimname=None,
        y_dimname=None,
):
    """
    Subset Xarray DataSet by lat/lon boundary.

    Args:
        ds_in: Xarray DataSet
            Input Xarray DataSet.
        config: dictionary
            Dictionary containing config parameters.
        x_coordname: string
            Name of the x coordinate (default: None = from config).
        y_coordname: string
            Name of the y coordinate (default: None = from config).
        x_dimname: string
            Name of the x dimension (default: None = from config).
        y_dimname: string
            Name of the y dimension (default: None = from config).

    Returns:
        ds_out: Xarray DataSet
            Subsetted Xarray DataSset.
    """
    logger = logging.getLogger(__name__)
    # Get coordinate, dimension names from config if not supplied
    if x_coordname is None: x_coordname = config.get('x_coordname')
    if y_coordname is None: y_coordname = config.get('y_coordname')
    if x_dimname is None: x_dimname = config.get('x_dimname')
    if y_dimname is None: y_dimname = config.get('y_dimname')
    geolimits = config.get('geolimits')

    # Get coordinate variables
    lat = ds_in[y_coordname].data.squeeze()
    lon = ds_in[x_coordname].data.squeeze()
    # Check coordinate dimensions
    if (lat.ndim == 1) | (lon.ndim == 1):
        # Mesh 1D coordinate into 2D
        in_lon, in_lat = np.meshgrid(lon, lat)
    elif (lat.ndim == 2) | (lon.ndim == 2):
        in_lon = lon
        in_lat = lat
    else:
        logger.critical("ERROR in subset_ds_geolimit func: Unexpected input data x, y coordinate dimensions.")
        logger.critical(f"{x_coordname} dimension: {lon.ndim}")
        logger.critical(f"{y_coordname} dimension: {lat.ndim}")
        logger.critical("Tracking will now exit.")
        sys.exit()

    # Subset input dataset within geolimits
    # Find indices within lat/lon range set by geolimits
    indicesy, indicesx = np.array(
        np.where(
            (in_lat >= geolimits[0])
            & (in_lat <= geolimits[2])
            & (in_lon >= geolimits[1])
            & (in_lon <= geolimits[3])
        )
    )
    ymin, ymax = np.nanmin(indicesy), np.nanmax(indicesy) + 1
    xmin, xmax = np.nanmin(indicesx), np.nanmax(indicesx) + 1
    # Create a dictionary for dataset subset
    subset_dict = {
        y_dimname: slice(ymin, ymax),
        x_dimname: slice(xmin, xmax),
    }
    # Subset dataset
    ds_out = ds_in[subset_dict]
    # transpose coordinates to ensure LAT is always the 1st dimension
    # Use '...' to preserve any extra dimensions (e.g. nbnd)
    ds_out = ds_out.transpose(y_dimname, x_dimname, ...)
    return ds_out

def find_maxnclouds(config):
    """
    Find maximum number of clouds across track files.
    
    This function scans track_*.nc files and finds the maximum values of
    nclouds_ref and nclouds_new dimensions to determine the appropriate
    maxnclouds setting for tracking.
    
    Args:
        config: dictionary
            Dictionary containing config parameters.
    
    Returns:
        max_nclouds: int
            Maximum number of clouds found across all track files.
    """
    from netCDF4 import Dataset
    
    logger = logging.getLogger(__name__)
    
    # Get parameters from config
    tracking_outpath = config["tracking_outpath"]
    start_basetime = config["start_basetime"]
    end_basetime = config["end_basetime"]
    
    # Track file base name
    trackfile_filebase = "track_"
    
    logger.info("Scanning track files to find maximum number of clouds...")
    
    # Get list of track files within time range
    trackfiles, \
    trackfiles_basetime, \
    trackfiles_datestring, \
    trackfiles_timestring = subset_files_timerange(tracking_outpath,
                                                    trackfile_filebase,
                                                    start_basetime,
                                                    end_basetime)
    
    nfiles = len(trackfiles)
    logger.info(f"Scanning {nfiles} track files...")
    
    if nfiles == 0:
        logger.warning("No track files found")
        return 0
    
    # Initialize max values
    max_nclouds_ref = 0
    max_nclouds_new = 0
    
    # Loop through all files
    for i, filepath in enumerate(trackfiles):
        try:
            # Open the NetCDF file
            with Dataset(filepath, 'r') as ds:
                # Get dimension sizes
                nclouds_ref = len(ds.dimensions['nclouds_ref'])
                nclouds_new = len(ds.dimensions['nclouds_new'])
                
                # Update maximum values
                if nclouds_ref > max_nclouds_ref:
                    max_nclouds_ref = nclouds_ref
                
                if nclouds_new > max_nclouds_new:
                    max_nclouds_new = nclouds_new
            
            # Print progress every 500 files
            if (i + 1) % 500 == 0:
                logger.info(f"Processed {i + 1}/{nfiles} files...")
                
        except Exception as e:
            logger.warning(f"Error processing {filepath}: {e}")
            continue
    
    # Return the maximum of the two
    max_nclouds = max(max_nclouds_ref, max_nclouds_new)
    logger.info(f"Maximum nclouds_ref: {max_nclouds_ref}")
    logger.info(f"Maximum nclouds_new: {max_nclouds_new}")
    logger.info(f"Maximum nclouds across all files: {max_nclouds}")
    
    return max_nclouds


def match_drift_times(
    cloudidfiles_datestring,
    cloudidfiles_timestring,
    driftfile=None
):
    """
    Match drift file times with cloudid file times.

    Args:
        cloudidfiles_datestring: list
            List of cloudid files date string.
        cloudidfiles_timestring: list
            List of cloudid files time string.
        driftfile: string (optional)
            Drift (advection) file name.

    Returns:
        datetime_drift_match: numpy array
            Matched drift file date time strings.
        xdrifts_match: numpy array
            Matched drift distance in the x-direction.
        ydrifts_match: numpy array
            Matched drift distance in the y-direction.

    """
    logger = logging.getLogger(__name__)
    # Create drift variables that match number of reference cloudid files
    # Number of reference cloudid files (1 less than total cloudid files)
    ncloudidfiles = len(cloudidfiles_timestring) - 1
    datetime_drift_match = np.empty(ncloudidfiles, dtype='<U15')
    xdrifts_match = np.zeros(ncloudidfiles, dtype=int)
    ydrifts_match = np.zeros(ncloudidfiles, dtype=int)
    # Test if driftfile is defined
    try:
        driftfile
    except NameError:
        logger.info(f"Drift file is not defined. Regular tracksingle procedure is used.")
    else:
        logger.info(f"Drift file used: {driftfile}")

        # Read the drift file
        ds_drift = xr.open_dataset(driftfile)
        bt_drift = ds_drift['time']
        xdrifts = ds_drift['x'].values.squeeze()
        ydrifts = ds_drift['y'].values.squeeze()

        # Convert dateime64 objects to string array
        datetime_drift = bt_drift.dt.strftime("%Y%m%d_%H%M%S").values

        # Loop over each cloudid file time to find matching drfit data
        for itime in range(0, len(cloudidfiles_timestring) - 1):
            cloudid_datetime = cloudidfiles_datestring[itime] + '_' + cloudidfiles_timestring[itime]
            idx = np.where(datetime_drift == cloudid_datetime)[0]
            if (len(idx) == 1):
                datetime_drift_match[itime] = datetime_drift[idx[0]]
                xdrifts_match[itime] = xdrifts[idx[0]]
                ydrifts_match[itime] = ydrifts[idx[0]]
    return (
        datetime_drift_match,
        xdrifts_match,
        ydrifts_match,
    )


def resolve_sparse_max_trackduration(
        times_idx,
        max_trackduration,
        statistics_file,
        duration_range_auto_update=False,
        duration_range_round_base=10,
):
    """
    Check the longest track in a sparse trackstats file against max_trackduration.

    Callers normally read max_trackduration from 'duration_range' in the config. The
    file can hold longer tracks than that: trackstats_driver expands the max duration
    only in memory (duration_range_auto_update), so a step run on its own, without
    run_trackstats in the same run, sees the unexpanded config value. Building the
    sparse/dense arrays from that stale value fails (index exceeds matrix dimension).

    Args:
        times_idx: np.ndarray
            Time indices (columns) of the sparse entries in the file.
        max_trackduration: int
            Time dimension size requested by the caller (max of 'duration_range').
        statistics_file: string
            Sparse trackstats file name (for log messages).
        duration_range_auto_update: bool
            If True and the file holds tracks longer than max_trackduration, expand
            max_trackduration to fit (same rule as trackstats_driver). If False,
            log a critical message and exit.
        duration_range_round_base: int
            Expanded max_trackduration is rounded up to a multiple of this value,
            so the result matches the size trackstats_driver writes.

    Returns:
        max_trackduration: int
            Time dimension size to use; unchanged if the file fits in it.
    """
    logger = logging.getLogger(__name__)
    data_max_trackduration = int(np.max(times_idx)) + 1 if np.size(times_idx) > 0 else 0
    if data_max_trackduration <= max_trackduration:
        return max_trackduration

    if duration_range_auto_update:
        round_base = max(int(duration_range_round_base), 1)
        new_max = int(np.ceil(data_max_trackduration / round_base) * round_base)
        logger.warning(
            f"Max track duration in {statistics_file} ({data_max_trackduration}) exceeds "
            f"'duration_range' max ({max_trackduration}). Auto-updating max_trackduration: "
            f"{max_trackduration} -> {new_max} (rounded up to nearest {round_base})."
        )
        return new_max

    logger.critical(f"Max track duration in {statistics_file} ({data_max_trackduration}) "
                    f"exceeds 'duration_range' max ({max_trackduration}) in the config file!")
    logger.critical(f"This would cause missing statistics in long-lived tracks!")
    logger.critical(f"Increase 'duration_range' in the config file, or set "
                    f"'duration_range_auto_update: True' to allow automatic expansion.")
    logger.critical(f"Tracking will now exit.")
    sys.exit(1)


def load_sparse_trackstats(
        max_trackduration,
        statistics_file,
        times_idx_varname,
        tracks_dimname,
        tracks_idx_varname,
        duration_range_auto_update=False,
        duration_range_round_base=10,
):
    """
    Load sparse trackstats file and convert to sparse arrays.

    The time dimension of the sparse arrays is sized from max_trackduration, which is
    checked against the longest track in the file (see resolve_sparse_max_trackduration).

    Args:
        max_trackduration: int
            Time dimension size from the config (max of 'duration_range').
        statistics_file: string
            Sparse trackstats file name.
        times_idx_varname: string
            Name of the time index variable in the file.
        tracks_dimname: string
            Name of the tracks dimension.
        tracks_idx_varname: string
            Name of the track index variable in the file.
        duration_range_auto_update: bool
            If True and the file holds tracks longer than max_trackduration, expand
            max_trackduration to fit (same rule as trackstats_driver). If False,
            log a critical message and exit.
        duration_range_round_base: int
            Expanded max_trackduration is rounded up to a multiple of this value,
            so the result matches the size trackstats_driver writes.

    Returns:
        ds_1d: Xarray Dataset
            Dataset containing 1D track stats variables.
        sparse_attrs_dict: dictionary
            Dictionary containing sparse array attributes.
        sparse_dict: dictionary
            Dictionary containing sparse array variables.
        max_trackduration: int
            Time dimension size of the sparse arrays; callers must use this value
            (not the one they passed in) for any arrays built from these.
    """
    # xr.set_options(keep_attrs=True)
    ds_all = xr.open_dataset(statistics_file,
                             mask_and_scale=False,
                             decode_times=False)
    # Get sparse array info
    sparse_dimname = 'sparse_index'
    nsparse_data = ds_all.sizes[sparse_dimname]
    ntracks = ds_all.sizes[tracks_dimname]
    # Sparse array indices
    tracks_idx = ds_all[tracks_idx_varname].values
    times_idx = ds_all[times_idx_varname].values
    # Guardrail: longest track in the file vs the size requested by the caller
    max_trackduration = resolve_sparse_max_trackduration(
        times_idx, max_trackduration, statistics_file,
        duration_range_auto_update, duration_range_round_base,
    )
    row_col_ind = (tracks_idx, times_idx)
    # Sparse array shapes
    shape_2d = (ntracks, max_trackduration)
    # Convert sparse arrays and put in a dictionary
    sparse_dict = {}
    sparse_attrs_dict = {}
    for ivar in ds_all.data_vars.keys():
        # Check dimension name for sparse arrays
        if ds_all[ivar].dims[0] == sparse_dimname:
            # Convert to sparse array
            sparse_dict[ivar] = csr_matrix(
                (ds_all[ivar].values, row_col_ind), shape=shape_2d, dtype=ds_all[ivar].dtype,
            )
            # Collect variable attributes
            sparse_attrs_dict[ivar] = ds_all[ivar].attrs
    # Drop all sparse variables and dimension
    ds_1d = ds_all.drop_dims(sparse_dimname)
    ds_all.close()
    # Return max_trackduration as 4th value so callers always use the correct
    # size even when the config's duration_range was not updated by trackstats_driver.
    return ds_1d, sparse_attrs_dict, sparse_dict, max_trackduration


def convert_trackstats_sparse2dense(
        filename_sparse,
        filename_dense,
        max_trackduration,
        tracks_idx_varname,
        times_idx_varname,
        tracks_dimname,
        times_dimname,
        fillval,
        fillval_f,
        duration_range_auto_update=False,
        duration_range_round_base=10,
):
    """
    Convert sparse trackstats netCDF file to dense trackstats netCDF file.

    Args:
        filename_sparse: string
            Filename for sparse trackstats netCDF file.
        filename_dense: string
            Filename for dense trackstats netCDF file.
        max_trackduration: int
            Maximum track duration (max of 'duration_range'). Checked against the longest
            track in the sparse file, see resolve_sparse_max_trackduration.
        tracks_idx_varname: string
            Tracks indices variable name.
        times_idx_varname: string
            Times indices variable name.
        tracks_dimname: string
            Tracks dimension name.
        times_dimname: string
            Times dimension name.
        fillval: int
            Missing value for int type variables.
        fillval_f: float
            Missing value for float type variables.
        duration_range_auto_update: bool
            Expand max_trackduration if the sparse file holds longer tracks (False: exit).
        duration_range_round_base: int
            Expanded max_trackduration is rounded up to a multiple of this value.

    Returns:
        True.
    """
    # Read sparse netCDF file
    ds_all = xr.open_dataset(
        filename_sparse,
        mask_and_scale=False,
        decode_times=False
    )
    # Get sparse array info
    sparse_dimname = 'sparse_index'
    nsparse_data = ds_all.sizes[sparse_dimname]
    ntracks = ds_all.sizes[tracks_dimname]
    # Sparse array indices
    tracks_idx = ds_all[tracks_idx_varname].values
    times_idx = ds_all[times_idx_varname].values
    # Guardrail: longest track in the file vs the size requested by the caller
    max_trackduration = resolve_sparse_max_trackduration(
        times_idx, max_trackduration, filename_sparse,
        duration_range_auto_update, duration_range_round_base,
    )
    row_col_ind = (tracks_idx, times_idx)
    # Sparse array shapes
    shape_2d = (ntracks, max_trackduration)

    # Create a dense mask for no feature
    mask = csr_matrix(
        (ds_all['base_time'].data, row_col_ind),
        shape=shape_2d,
        dtype=ds_all['base_time'].dtype,
    ).toarray() == 0

    # Create variable dictionary
    var_dict = {}
    for key, value in ds_all.data_vars.items():
        # Check dimension name for sparse arrays
        if ds_all[key].dims[0] == sparse_dimname:
            # Convert to sparse array, then to dense array
            var_dense = csr_matrix(
                (ds_all[key].data, row_col_ind), shape=shape_2d, dtype=ds_all[key].dtype,
            ).toarray()
            # Replace missing values based on variable type
            if isinstance(var_dense[0, 0], np.floating):
                var_dense[mask] = fillval_f
            else:
                var_dense[mask] = fillval
            var_dict[key] = ([tracks_dimname, times_dimname], var_dense, ds_all[key].attrs)
        else:
            var_dict[key] = ([tracks_dimname], value.data, ds_all[key].attrs)
    # Remove the tracks/times indices variables
    var_dict.pop(tracks_idx_varname, None)
    var_dict.pop(times_idx_varname, None)

    # Define coordinate dictionary
    coord_dict = {
        tracks_dimname: ([tracks_dimname], np.arange(0, ntracks)),
        times_dimname: ([times_dimname], np.arange(0, max_trackduration)),
    }

    # Update file creation time in global attribute
    gattr_dict = ds_all.attrs
    gattr_dict["Created_on"] = time.ctime(time.time())

    # Define output Xarray dataset
    dsout = xr.Dataset(var_dict, coords=coord_dict, attrs=gattr_dict)
    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in dsout.data_vars}
    # Write to netcdf file
    dsout.to_netcdf(
        path=filename_dense,
        mode='w',
        format='NETCDF4',
        unlimited_dims=tracks_dimname,
        encoding=encoding
    )
    return True


def compute_grid_area(lat, lon):
    """
    Compute the area of each grid cell (in km^2) for a 2D lat/lon grid.

    The cell is the parallelogram spanned by one grid step in x and one grid step in y (see compute_grid_step_vectors), so its area is
    the cross product of the two step vectors: |x_east * y_north - x_north * y_east|. This holds for any grid with latitude and longitude
    at each pixel:
        - regular lat/lon grids: the exact cell area R^2 dlon (sin(lat_north) - sin(lat_south)) to a relative 9e-5 (spacing / 1 degree)^2
          (2.2e-4 (spacing / 1 degree)^2 at the domain edges), i.e. 9e-7 at 0.1 degree,
        - curvilinear / projected grids (e.g., Lambert conformal HRRR, WRF), whose x direction is rotated from east,
        - longitudes that jump at the date line (-180/180) or at 0/360, and latitudes from north to south.
    Steps come from centered differences of the 3D position on the sphere (one-sided ones at the domain edges), so the area of a pixel
    is that of the cell between the midpoints to its neighbours.
    Input 1D lat/lon arrays are meshed to 2D internally.

    Args:
        lat: np.ndarray
            Latitude array, either 1D (ny,) or 2D (ny, nx), in degrees. Missing values (NaN) give a NaN area at that pixel and at its
            neighbours (up to two pixels away at the domain edges).
        lon: np.ndarray
            Longitude array, either 1D (nx,) or 2D (ny, nx), in degrees, any convention (-180 to 180 or 0 to 360).

    Returns:
        grid_area: np.ndarray
            2D array (ny, nx) of grid cell areas in km^2 (float64). A grid with a single row (column) has no grid step in y (x): it is
            given a cell height of 1 degree of latitude (width of 1 degree of longitude), as before.
    """
    R_earth = 6371.0  # Earth radius in km (the one of compute_grid_step_vectors)

    # Ensure 2D float64 arrays (float32 coordinates would lose precision in the small differences of positions)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat.ndim == 1 and lon.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
    elif lat.ndim == 2 and lon.ndim == 2:
        if lat.shape != lon.shape:
            raise ValueError(f"2D lat and lon must have the same shape. Got lat {lat.shape}, lon {lon.shape}")
        lat2d = lat
        lon2d = lon
    else:
        raise ValueError(
            f"lat and lon must both be 1D or both be 2D. "
            f"Got lat.ndim={lat.ndim}, lon.ndim={lon.ndim}"
        )
    ny, nx = lat2d.shape

    # Distance (km) east and north of one grid step in x and in y at every pixel: (4, ny, nx) = x_east, x_north, y_east, y_north
    x_east, x_north, y_east, y_north = compute_grid_step_vectors(lat2d, lon2d)

    # Fallback for a single row or column (no grid step there): a cell of 1 degree along that direction, as the previous method did
    if ny < 2:
        # Due north step of 1 degree of latitude
        y_east = np.zeros_like(lat2d)
        y_north = np.full_like(lat2d, R_earth * np.deg2rad(1.0))
    if nx < 2:
        # Due east step of 1 degree of longitude: great-circle distance between the two edges at the pixel latitude
        half_chord = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(0.5))
        x_east = R_earth * 2.0 * np.arcsin(np.minimum(half_chord, 1.0))
        x_north = np.zeros_like(lat2d)

    # Area of the parallelogram spanned by the two step vectors (absolute value: grids may run north to south or east to west)
    grid_area = np.abs(x_east * y_north - x_north * y_east)
    return grid_area


def save_grid_area(grid_area, lat2d, lon2d, filepath):
    """
    Save grid_area and 2D lat/lon arrays to a netCDF file.

    Args:
        grid_area: np.ndarray
            2D array (ny, nx) of grid cell areas in km^2.
        lat2d: np.ndarray
            2D latitude array (ny, nx) in degrees.
        lon2d: np.ndarray
            2D longitude array (ny, nx) in degrees.
        filepath: str
            Output netCDF file path.

    Returns:
        filepath: str
            Path to the saved file.
    """
    logger = logging.getLogger(__name__)
    ny, nx = grid_area.shape
    ds = xr.Dataset(
        {
            "grid_area": (
                ["lat", "lon"],
                grid_area.astype(np.float32),
                {
                    "long_name": "Grid cell area",
                    "units": "km^2",
                },
            ),
            "latitude": (
                ["lat", "lon"],
                np.asarray(lat2d, dtype=np.float64),
                {
                    "long_name": "Latitude",
                    "units": "degrees_north",
                },
            ),
            "longitude": (
                ["lat", "lon"],
                np.asarray(lon2d, dtype=np.float64),
                {
                    "long_name": "Longitude",
                    "units": "degrees_east",
                },
            ),
        },
        coords={
            "lat": (["lat"], np.arange(ny)),
            "lon": (["lon"], np.arange(nx)),
        },
        attrs={
            "Title": "Grid cell area computed from latitude-dependent spacing",
            "Created_on": time.ctime(time.time()),
        },
    )
    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in ds.data_vars}
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Write a unique temp file for this process/node and move it into place atomically (os.replace)
    tmp_path = f"{filepath}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        ds.to_netcdf(path=tmp_path, mode="w", format="NETCDF4", encoding=encoding)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    logger.info(f"Grid area file saved: {filepath}")
    return filepath


def load_grid_area(filepath):
    """
    Load grid_area from a netCDF file.

    Args:
        filepath: str
            Path to the grid area netCDF file.

    Returns:
        grid_area: np.ndarray
            2D array (ny, nx) of grid cell areas in km^2.
    """
    ds = xr.open_dataset(filepath)
    grid_area = ds["grid_area"].values
    ds.close()
    return grid_area


def load_grid_latlon(filepath):
    """
    Load the 2D latitude and longitude of the tracking domain from the grid area file (see save_grid_area).

    Args:
        filepath: str
            Path to the grid area netCDF file.

    Returns:
        lat2d: np.ndarray
            2D latitude array (ny, nx) in degrees.
        lon2d: np.ndarray
            2D longitude array (ny, nx) in degrees.
    """
    with xr.open_dataset(filepath) as ds:
        lat2d = ds["latitude"].values.astype(np.float64)
        lon2d = ds["longitude"].values.astype(np.float64)
    return lat2d, lon2d


def compute_grid_step_vectors(lat2d, lon2d):
    """
    Distance towards the east and north (in km) that corresponds to one grid step in x and one grid step in y, at every pixel.

    Works for any grid with latitude and longitude at each pixel: regular lat/lon, curvilinear / projected (the x direction is not due
    east there), latitudes from north to south, and longitudes that jump at the date line or at 0/360. The derivatives of the 3D
    position on the sphere are used, not the derivatives of latitude and longitude, so a longitude jump has no effect.

    On a regular lat/lon grid the result is x_east = R cos(lat) dlon, y_north = R dlat, x_north = y_east = 0.
    The displacement of (x, y) grid steps is east = x * x_east + y * y_east, north = x * x_north + y * y_north.

    Args:
        lat2d: np.ndarray
            2D latitude array (ny, nx) in degrees. Missing values (NaN) give NaN at that pixel and its neighbours.
        lon2d: np.ndarray
            2D longitude array (ny, nx) in degrees, any convention (-180 to 180 or 0 to 360).

    Returns:
        vectors: np.ndarray
            Array (4, ny, nx) in km per grid step: x_east, x_north, y_east, y_north. A direction with a single row or column
            has no grid step, its two components are NaN.
    """
    R_earth = 6371.0  # Earth radius in km (the one of compute_grid_area)
    lat = np.deg2rad(np.asarray(lat2d, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon2d, dtype=np.float64))
    sin_lat, cos_lat, sin_lon, cos_lon = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)

    # Position of every pixel as a unit vector from the center of the Earth
    position = np.stack([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])

    vectors = np.full((4,) + lat.shape, np.nan)
    # Loop over the two grid directions: x (last axis) and y (first axis of the grid)
    for first, axis in ((0, 2), (2, 1)):
        npoints = position.shape[axis]
        if npoints < 2:
            continue
        # Change of the position per grid step: centered differences, one-sided ones at the domain edges (second order if possible)
        step = R_earth * np.gradient(position, axis=axis, edge_order=2 if npoints > 2 else 1)
        # Project it on the local east and north directions of the pixel
        vectors[first] = -sin_lon * step[0] + cos_lon * step[1]
        vectors[first + 1] = -sin_lat * cos_lon * step[0] - sin_lat * sin_lon * step[1] + cos_lat * step[2]
    return vectors


def get_pixel_area(config, latitude=None, longitude=None):
    """
    Get pixel area based on config settings.

    When area_method is "latlon", computes or loads latitude-dependent
    2D grid cell areas. Otherwise returns a scalar pixel_radius^2.

    Args:
        config: dict
            Configuration dictionary. Must contain 'pixel_radius'.
            Optionally contains 'area_method' and 'grid_area_file'.
        latitude: np.ndarray, optional
            Latitude array (1D or 2D). Required if area_method is "latlon"
            and grid_area file does not exist yet.
        longitude: np.ndarray, optional
            Longitude array (1D or 2D). Required if area_method is "latlon"
            and grid_area file does not exist yet.

    Returns:
        pixel_area: float or np.ndarray
            Scalar pixel_radius^2 (km^2) if area_method is "fixed",
            or 2D array (ny, nx) of grid cell areas (km^2) if "latlon".
    """
    logger = logging.getLogger(__name__)
    area_method = config.get("area_method", "fixed")
    pixel_radius = config["pixel_radius"]

    if area_method == "latlon":
        grid_area_file = config.get("grid_area_file", None)
        # If the file already exists, load it
        if grid_area_file is not None and os.path.isfile(grid_area_file):
            pixel_area = load_grid_area(grid_area_file)
            logger.debug(f"Loaded grid area from: {grid_area_file}")
        else:
            # Compute from lat/lon
            if latitude is None or longitude is None:
                raise ValueError(
                    "area_method is 'latlon' but no grid_area_file found and "
                    "latitude/longitude arrays were not provided."
                )
            pixel_area = compute_grid_area(latitude, longitude)
            # Save to file if grid_area_file path is defined
            if grid_area_file is not None:
                # Ensure 2D lat/lon for saving
                if latitude.ndim == 1 and longitude.ndim == 1:
                    lon2d, lat2d = np.meshgrid(longitude, latitude)
                else:
                    lat2d, lon2d = latitude, longitude
                save_grid_area(pixel_area, lat2d, lon2d, grid_area_file)
            logger.info(f"Computed grid area from lat/lon arrays.")
        return pixel_area
    else:
        # Fixed pixel area (backward compatible)
        return pixel_radius ** 2


def get_feature_area(pixel_area, feature_mask_indices):
    """
    Compute the total area of a feature from its pixel indices.

    Works with both scalar pixel_area (fixed) and 2D pixel_area (latlon).

    Args:
        pixel_area: float or np.ndarray
            Scalar pixel_radius^2 or 2D grid_area array (ny, nx) in km^2.
        feature_mask_indices: tuple of np.ndarray
            Tuple of (y_indices, x_indices) for the feature pixels.

    Returns:
        area: float
            Total area of the feature in km^2.
    """
    npix = len(feature_mask_indices[0])
    if np.ndim(pixel_area) == 0 or (isinstance(pixel_area, np.ndarray) and pixel_area.ndim == 0):
        # Scalar pixel area
        return npix * float(pixel_area)
    else:
        # 2D pixel area
        return np.sum(pixel_area[feature_mask_indices[0], feature_mask_indices[1]])


def get_mean_pixel_length(pixel_area, feature_mask_indices=None):
    """
    Get the representative pixel length scale (km) for a feature,
    used to convert regionprops pixel-unit lengths to physical units.

    For scalar pixel_area, returns sqrt(pixel_area).
    For 2D pixel_area, returns sqrt(mean(pixel_area over feature pixels)).
    If feature_mask_indices is None and pixel_area is 2D, returns
    the domain-wide mean pixel length.

    Args:
        pixel_area: float or np.ndarray
            Scalar pixel_radius^2 or 2D grid_area array (ny, nx) in km^2.
        feature_mask_indices: tuple of np.ndarray, optional
            Tuple of (y_indices, x_indices) for the feature pixels.
            If None and pixel_area is 2D, uses domain-wide mean.

    Returns:
        pixel_length: float
            Representative pixel length scale in km.
    """
    if np.ndim(pixel_area) == 0 or (isinstance(pixel_area, np.ndarray) and pixel_area.ndim == 0):
        return np.sqrt(float(pixel_area))
    else:
        if feature_mask_indices is not None:
            mean_area = np.mean(pixel_area[feature_mask_indices[0], feature_mask_indices[1]])
        else:
            mean_area = np.nanmean(pixel_area)
        return np.sqrt(mean_area)


def local_min_npix(label_map, pixel_area, min_area, rounding="ceil"):
    """
    Minimum number of pixels of each labeled feature for a minimum area [km^2], from the mean pixel area of that feature.

    On a grid with one pixel area A, the identification steps convert a minimum area to a minimum number of pixels once,
    e.g. ceil(min_area / A) (PFs of matchtbpf/matchtbradar) or int(min_area / A) (Steiner cores and cells), and compare
    the pixel count of each feature with it. With a 2D pixel area (area_method 'latlon') this function does the same
    conversion per feature with the mean pixel area of the feature's own pixels instead of one area for the domain or
    the box, so the threshold follows the latitude of the feature. With a uniform pixel area it gives the one-area value.

    Args:
        label_map: np.ndarray (2D int)
            Labeled features, 0 = background. Labels need not be contiguous; NaN or negative values count as background.
        pixel_area: np.ndarray (2D float)
            Pixel area [km^2], same shape as label_map. NaN pixels are left out of the mean of a feature.
        min_area: float
            Minimum area of a feature [km^2].
        rounding: str, default="ceil"
            Conversion of min_area / mean pixel area to pixels: "ceil" (np.ceil) or "floor" (int truncation, as int()).

    Returns:
        min_npix: np.ndarray (1D int, length label_map.max() + 1)
            Minimum number of pixels of each label (index = label; index 0, the background, is 0).
        npix: np.ndarray (1D int, length label_map.max() + 1)
            Number of pixels of each label (index = label).
    """
    # Integer labels with NaN/negative values as background (0), for bincount
    lab = np.nan_to_num(np.asarray(label_map, dtype=float), nan=0.0)
    lab = np.where(lab > 0, lab, 0).astype(np.int64).ravel()
    nlab = int(lab.max()) if lab.size else 0

    # Pixel count and finite-area sum of each label in one pass each
    area = np.asarray(pixel_area, dtype=np.float64).ravel()
    finite = np.isfinite(area)
    npix = np.bincount(lab, minlength=nlab + 1)
    nfin = np.bincount(lab, weights=finite.astype(np.float64), minlength=nlab + 1)
    area_sum = np.bincount(lab, weights=np.where(finite, area, 0.0), minlength=nlab + 1)

    # Mean pixel area of each label; a label with no finite area falls back to the mean area of the whole map
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_area = area_sum / nfin
    mean_area[nfin == 0] = np.nanmean(area) if finite.any() else np.nan

    # Convert the minimum area to pixels with the label's own mean pixel area
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = min_area / mean_area
    if rounding == "ceil":
        min_npix = np.ceil(ratio)
    elif rounding == "floor":
        min_npix = np.trunc(ratio)
    else:
        raise ValueError(f"rounding must be 'ceil' or 'floor', got {rounding!r}")
    # 2^62 is exact in float64 (unlike INT64_MAX = 2^63 - 1 which rounds up to 2^63 and overflows int64 on x86_64)
    max_safe_int = 1 << 62
    min_npix = np.nan_to_num(min_npix, nan=0.0, posinf=float(max_safe_int), neginf=0.0)
    min_npix = np.clip(min_npix, 0.0, float(max_safe_int)).astype(np.int64)
    min_npix[0] = 0
    return min_npix, npix


def remove_features_below_local_min(label_map, pixel_area, min_area, rounding="ceil", strict=True):
    """
    Set to 0 the labeled features that are smaller than a minimum area converted to pixels per feature (local_min_npix).

    Reproduces the pixel-count tests of the identification steps with the mean pixel area of each feature: with
    strict=True a feature is kept when npix > min_npix (the test of ftfunctions.sort_renumber), with strict=False when
    npix >= min_npix (the test of steiner_func.remove_small_regions).

    Args:
        label_map: np.ndarray (2D int)
            Labeled features, 0 = background. Not changed.
        pixel_area: np.ndarray (2D float)
            Pixel area [km^2], same shape as label_map.
        min_area: float
            Minimum area of a feature [km^2].
        rounding: str, default="ceil"
            "ceil" or "floor", see local_min_npix.
        strict: bool, default=True
            True: keep npix > min_npix. False: keep npix >= min_npix.

    Returns:
        out: np.ndarray
            Copy of label_map with the small features set to 0 (same dtype).
    """
    # Minimum pixel count and pixel count of every label
    min_npix, npix = local_min_npix(label_map, pixel_area, min_area, rounding=rounding)

    # Labels that fail the test (the background, label 0, is never removed)
    small = (npix <= min_npix) if strict else (npix < min_npix)
    small[0] = False

    # Zero the pixels of the small labels (lookup table indexed by the label value)
    out = np.array(label_map, copy=True)
    lab = np.nan_to_num(np.asarray(label_map, dtype=float), nan=0.0)
    lab = np.where(lab > 0, lab, 0).astype(np.int64)
    out[small[lab]] = 0
    return out


def precompute_grid_area(config, first_file=None):
    """
    Pre-compute and save the grid area file for area_method='latlon'.

    Should be called once before parallel processing to avoid race conditions.
    Does nothing if area_method is not 'latlon' or if the grid area file
    already exists.

    Args:
        config: dict
            Configuration dictionary.
        first_file: str, optional
            Path to the first input data file (for NetCDF format).
            Not needed for Zarr format when landmask_filename is in config.
    """
    area_method = config.get("area_method", "fixed")
    if area_method != "latlon":
        return

    grid_area_file = config.get("grid_area_file", None)
    if grid_area_file is not None and os.path.isfile(grid_area_file):
        return

    logger = logging.getLogger(__name__)
    input_format = config.get("input_format", "netcdf")
    x_coordname = config.get("x_coordname", "lon")
    y_coordname = config.get("y_coordname", "lat")
    # For radar data, lat/lon may be in separate variables (e.g., point_latitude)
    # If lat_coordname/lon_coordname are defined, use those instead
    lat_coordname = config.get("lat_coordname", None)
    lon_coordname = config.get("lon_coordname", None)
    geolimits = config.get("geolimits", None)

    # Read lat/lon coordinates
    if input_format.lower() == "zarr":
        # For HEALPix/Zarr, coordinates come from the landmask file
        landmask_filename = config.get("landmask_filename", None)
        landmask_x_coordname = config.get("landmask_x_coordname", x_coordname)
        landmask_y_coordname = config.get("landmask_y_coordname", y_coordname)
        if landmask_filename is not None:
            ds = xr.open_dataset(landmask_filename)
            lat = ds[landmask_y_coordname].values
            lon = ds[landmask_x_coordname].values
            ds.close()
        else:
            raise ValueError(
                "area_method='latlon' with Zarr format requires "
                "'landmask_filename' in config to read lat/lon."
            )
    else:
        # NetCDF: open the first data file
        if first_file is None:
            raise ValueError(
                "first_file must be provided for NetCDF format "
                "to read lat/lon for grid area computation."
            )
        ds = xr.open_dataset(first_file, decode_timedelta=False)
        # Use lat_coordname/lon_coordname if available (e.g., radar data
        # where x_coordname/y_coordname are Cartesian meters)
        _lat_name = lat_coordname if lat_coordname else y_coordname
        _lon_name = lon_coordname if lon_coordname else x_coordname
        da_lat = ds[_lat_name]
        da_lon = ds[_lon_name]

        # If lat/lon are 3D (e.g., radar point_latitude(z, y, x)),
        # select the first level using dimension name from config
        z_dimname = config.get("z_dimname", None)
        y_dimname = config.get("y_dimname", "lat")
        x_dimname = config.get("x_dimname", "lon")
        if da_lat.ndim == 3 and z_dimname and z_dimname in da_lat.dims:
            da_lat = da_lat.isel({z_dimname: 0})
            da_lon = da_lon.isel({z_dimname: 0})
        # Ensure (y, x) dimension order and convert to numpy
        if da_lat.ndim == 2:
            da_lat = da_lat.transpose(y_dimname, x_dimname)
            da_lon = da_lon.transpose(y_dimname, x_dimname)
        lat = da_lat.values
        lon = da_lon.values
        ds.close()

    # Mesh 1D to 2D if needed
    if lat.ndim == 1 or lon.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
    else:
        lat2d, lon2d = lat, lon

    # Apply geolimit subsetting if defined
    if geolimits is not None:
        indicesy, indicesx = np.array(np.where(
            (lat2d >= geolimits[0]) & (lat2d <= geolimits[2]) &
            (lon2d >= geolimits[1]) & (lon2d <= geolimits[3])
        ))
        if len(indicesy) > 0 and len(indicesx) > 0:
            ymin = np.nanmin(indicesy)
            ymax = np.nanmax(indicesy) + 1
            xmin = np.nanmin(indicesx)
            xmax = np.nanmax(indicesx) + 1
            lat2d = lat2d[ymin:ymax, xmin:xmax]
            lon2d = lon2d[ymin:ymax, xmin:xmax]

    # Compute and save grid area
    get_pixel_area(config, latitude=lat2d, longitude=lon2d)
    logger.info(f"Pre-computed grid area file: {grid_area_file}")
