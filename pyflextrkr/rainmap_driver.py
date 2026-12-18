"""
Monthly maps of the precipitation of Tb+PF MCS tracking (the optional pipeline step rainmap, run_rainmap: True).

For every calendar month of the tracking period, from the pixel-level files of the MCS (mcstrack_<yyyymodd>_<hhmmss>.nc): the total
precipitation, the precipitation inside the cold cloud shield of the MCS, and how many hours the MCS cloud shield and the MCS precipitation
feature (PF) are present at every pixel. It is the calculation of Analysis/calc_tbpf_mcs_monthly_rainmap.py (the same expressions, variables and
file names, so the scripts that read those files keep working), as a step of the run: the stitched stats job of a campaign runs it after speed,
and with a Dask client the computation of a month is done by the workers.

The files are read INSIDE the Dask tasks (one task per file opens the file, reads what the maps need and closes it), and the maps are written
by the main process from the computed arrays. The script of Analysis/ opens the files lazily in the main process (xr.open_mfdataset) and lets the
workers write the result (to_netcdf of Dask arrays): there the workers get the lazily opened datasets, with the netCDF locks of the main process.
xarray's CachingFileManager.__del__ takes that lock with acquire(blocking=False), and CombinedLock.acquire(blocking=False) is not
all-or-nothing: when the event loop of a worker runs __del__ while a write is between its two releases, it keeps one of the two locks for ever, and the
next read of that worker waits for it for ever (seen on 2019 IMERG: about every second month of the step hung, measured 2026-11-14). Nothing of
xarray's file handling crosses to a worker here, and the files are read by all the workers (the lazily opened datasets kept the reading on a few).

    <stats_outpath>monthly/mcs_rainmap_<YYYYMM>.nc      precipitation, mcs_precipitation [mm], mcs_precipitation_count,
                                                        mcs_cloud_count [hours], ntimes, latitude, longitude

The precipitation of the pixel-level files is a rate [mm/h]. Each file stands for one time step of datatimeresolution hours (the config), so the
sums over the files are multiplied by datatimeresolution: the totals are in mm and the counts in hours for any time step (30-min IMERG, 3-hourly
model output, ...); for hourly data the factor is 1 and the files are those of Analysis/calc_tbpf_mcs_monthly_rainmap.py. The time step of the
files of a month (from the times in their names) must match datatimeresolution, and a precipitation that is not a rate per hour is refused, so
that a wrong time step cannot silently scale the maps. Every file has the attributes time_resolution_hour and time_coverage (the fraction of the
time steps of the calendar month that have a pixel-level file).

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import calendar
import datetime
import glob
import logging
import os
import re
import threading
import time

import dask
import dask.array as da
import numpy as np
import xarray as xr

from pyflextrkr.trackpcp_driver import months_of_period

PCP_VARNAME = "precipitation"

# One pixel file at a time per process: the netCDF-C and HDF5 libraries of the netCDF4 wheels are not thread-safe, and the threaded scheduler
# crashed (segmentation fault, or "NetCDF: HDF error") when the opening, reading and closing of several files by xarray interleaved in threads
# (Python 3.11, xarray 2026.9, netCDF4 1.7.5). xarray serializes each HDF5 call anyway, so this costs no speed; Dask workers in other
# processes have locks of their own.
_PIXEL_FILE_LOCK = threading.Lock()
# Units of the precipitation rate per hour that the pixel-level files may have (PyFLEXTRKR writes "mm/h")
RATE_PER_HOUR_UNITS = {"mm/h", "mm/hr", "mm/hour", "mm h-1", "mm hr-1", "mm h^-1", "mm h**-1", "mm hour-1", "mm/h-1"}
# Relative tolerance between datatimeresolution and the time step of the pixel-level files of a month
TIME_STEP_TOLERANCE = 0.01


def time_resolution_hours(config):
    """
    The time step of the data [hours]: datatimeresolution of the config, which is required (no default is assumed).

    Args:
        config: dictionary
            Loaded config (datatimeresolution [hours]).

    Returns:
        dt: float
            Time step [hours], positive.

    Raises:
        ValueError: datatimeresolution is missing, not a number or not positive.
    """
    value = config.get("datatimeresolution")
    try:
        dt = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"rainmap needs datatimeresolution (the time step of the data in hours) in the config, not {value!r}")
    if not dt > 0:
        raise ValueError(f"datatimeresolution must be positive, not {dt}")
    return dt


def file_times(files):
    """
    The times of the pixel-level files from their names (<base><yyyymmdd>_<hhmmss>.nc), as Epoch seconds.

    Args:
        files: list of strings
            Pixel-level file names.

    Returns:
        times: numpy array of float
            Epoch seconds (UTC); NaN for a name without a date.
    """
    times = []
    # Loop over the files: the last <yyyymmdd>_<hhmmss> of the name
    for path in files:
        match = re.search(r"(\d{8})_(\d{6})\.nc$", os.path.basename(path))
        if match is None:
            times.append(np.nan)
            continue
        stamp = datetime.datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
        times.append(float(calendar.timegm(stamp.timetuple())))
    return np.array(times, dtype=float)


def check_time_step(files, dt_hours):
    """
    Check that the pixel-level files of a month are dt_hours apart (the median spacing of their times, so that a few missing files do not matter).

    Args:
        files: list of strings
            Pixel-level files of the month, in time order.
        dt_hours: float
            datatimeresolution [hours].

    Raises:
        ValueError: the median spacing of the files differs from dt_hours by more than TIME_STEP_TOLERANCE (relative).
    """
    times = file_times(files)
    times = times[np.isfinite(times)]
    # One file (or none with a date in its name) has no spacing to check
    if times.size < 2:
        return
    step_hours = float(np.median(np.diff(np.sort(times)))) / 3600.0
    if abs(step_hours - dt_hours) > TIME_STEP_TOLERANCE * dt_hours:
        raise ValueError(f"The pixel-level files are {step_hours:g} h apart (median) but datatimeresolution is {dt_hours:g} h: the monthly sums "
                         f"would be scaled wrongly. Set datatimeresolution to the time step of the data.")


def check_rate_units(units):
    """
    Check that the precipitation of the pixel-level files is a rate per hour (the maps multiply it by the time step in hours).

    Args:
        units: string or None
            The units attribute of the precipitation variable; None (no attribute) is taken as mm/h, the units PyFLEXTRKR writes.

    Raises:
        ValueError: the units are not those of a rate in mm per hour.
    """
    if units is None:
        logging.getLogger(__name__).warning("The precipitation of the pixel-level files has no units attribute: taken as mm/h")
        return
    if " ".join(str(units).lower().split()) not in RATE_PER_HOUR_UNITS:
        raise ValueError(f"The precipitation of the pixel-level files is in {units!r}: the rain maps need a rate in mm/h")


def rainmap_dir(config):
    """
    Folder of the monthly files: <stats_outpath>monthly/ (rainmap_outdir of the config replaces it).

    Args:
        config: dictionary
            Loaded config (stats_outpath, optional rainmap_outdir).

    Returns:
        folder: string
            With the trailing slash.
    """
    folder = config.get("rainmap_outdir") or f"{config['stats_outpath']}monthly/"
    return folder if folder.endswith("/") else folder + "/"


def rainmap_file(config, year, month):
    """
    The file of one month: <rainmap_dir>mcs_rainmap_<YYYYMM>.nc.

    Args:
        config: dictionary
            Loaded config.
        year, month: int
            Calendar month.

    Returns:
        path: string
    """
    return f"{rainmap_dir(config)}mcs_rainmap_{int(year)}{int(month):02d}.nc"


def pixel_files_of_month(config, year, month):
    """
    The pixel-level files of one calendar month (the month of their names), in time order.

    Args:
        config: dictionary
            Loaded config (pixeltracking_outpath, pixeltracking_filebase).
        year, month: int
            Calendar month.

    Returns:
        files: list of strings
    """
    folder = config["pixeltracking_outpath"]
    base = config.get("pixeltracking_filebase", "mcstrack_")
    return sorted(glob.glob(f"{folder}/{base}{int(year)}{int(month):02d}*_*.nc"))


def expected_outputs(config):
    """
    The files that the step makes: one for every calendar month of the period that has pixel-level files (what the output check asks for).

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings
            In time order; empty if the period has no pixel-level file.
    """
    return [rainmap_file(config, y, m) for y, m in months_of_period(config) if pixel_files_of_month(config, y, m)]


def read_pixel_file(path, pcp_varname=PCP_VARNAME, lat=None, lon=None):
    """
    The fields of one pixel-level file that the maps need, read and decoded where the function runs (a Dask task): the file is opened and
    closed here, so no xarray file handle or lock is shared with another process.

    Args:
        path: string
            Pixel-level file (one time step). It is read under _PIXEL_FILE_LOCK (one file at a time in this process).
        pcp_varname: string (default: PCP_VARNAME)
            Name of the precipitation variable.
        lat, lon: 1D arrays or None (default: None)
            The grid of the first file of the month; if given, this file must have the same grid.

    Returns:
        cloud: bool array [1, lat, lon]
            Pixels inside a tracked cold cloud shield (cloudtracknumber > 0).
        pcp: bool array [1, lat, lon]
            Pixels inside a tracked precipitation feature (pcptracknumber > 0).
        precip: array [1, lat, lon]
            Precipitation as decoded by xarray (NaN where there is no data).
    """
    # The whole open-read-close of the file holds the lock of the process (see _PIXEL_FILE_LOCK)
    with _PIXEL_FILE_LOCK, xr.open_dataset(path) as ds:
        # The maps are sums over files: every file must hold one time and the grid of the others
        if ds.sizes["time"] != 1:
            raise ValueError(f"{path} holds {ds.sizes['time']} times, the rain maps need pixel-level files of one time step")
        if lat is not None and (not np.array_equal(ds["lat"].values, lat) or not np.array_equal(ds["lon"].values, lon)):
            raise ValueError(f"{path} has another grid than the first file of the month")
        # The decoded fields (track numbers are masked where 0: NaN > 0 is False)
        cloud = ds["cloudtracknumber"].values > 0
        pcp = ds["pcptracknumber"].values > 0
        precip = ds[pcp_varname].values
    return cloud, pcp, precip


def lazy_fields_of_month(mcsfiles, pcp_varname=PCP_VARNAME):
    """
    The fields of the files of a month as Dask arrays [time, lat, lon] with one chunk per file; every chunk is read by its own task
    (read_pixel_file), nothing is opened here except the first file for the grid.

    Args:
        mcsfiles: list of strings
            The pixel-level files in time order (at least one).
        pcp_varname: string (default: PCP_VARNAME)
            Name of the precipitation variable.

    Returns:
        fields: dictionary
            cloud, pcp, precip: DataArrays [time, lat, lon] (lazy); lat, lon: 1D arrays; longitude, latitude: DataArrays [lat, lon] of
            the first file (with their attributes); pcp_units: the units attribute of the precipitation (None if it has none).
    """
    # The grid, the 2D coordinates and the dtype of the precipitation from the first file
    with xr.open_dataset(mcsfiles[0]) as d0:
        lat, lon = d0["lat"].values, d0["lon"].values
        ny, nx = lat.size, lon.size
        pcp_dtype = d0[pcp_varname].dtype
        pcp_units = d0[pcp_varname].attrs.get("units")
        longitude, latitude = (d0[name].isel(time=0) if "time" in d0[name].dims else d0[name] for name in ("longitude", "latitude"))
        longitude, latitude = longitude.load(), latitude.load()
    # One task per file (three fields each), one chunk per file and field
    read = dask.delayed(read_pixel_file, nout=3, pure=False)
    parts = [read(f, pcp_varname, lat, lon) for f in mcsfiles]
    dims = ("time", "lat", "lon")
    fields = {}
    for i, (name, dtype) in enumerate((("cloud", bool), ("pcp", bool), ("precip", pcp_dtype))):
        chunks = [da.from_delayed(p[i], shape=(1, ny, nx), dtype=dtype) for p in parts]
        fields[name] = xr.DataArray(da.concatenate(chunks, axis=0), dims=dims)
    fields.update(lat=lat, lon=lon, longitude=longitude, latitude=latitude, pcp_units=pcp_units)
    return fields


def compute_monthly_rainmap(config, year, month):
    """
    The maps of one month, written to rainmap_file(config, year, month).

    The maps are a lazy computation (xarray and dask) over the files of the month, run by the Dask client of the run if there is one, otherwise
    by the threaded scheduler; every file is read by a task of its own (read_pixel_file). The computed maps are written by this process.

    Args:
        config: dictionary
            Loaded config.
        year, month: int
            Calendar month.

    Returns:
        outfile: string or None
            The file that was written; None (with a warning) if the month has no pixel-level file.
    """
    logger = logging.getLogger(__name__)
    outfile = rainmap_file(config, year, month)
    mcsfiles = pixel_files_of_month(config, year, month)
    if len(mcsfiles) == 0:
        logger.warning(f"No pixel-level files of {year}-{int(month):02d} in {config['pixeltracking_outpath']}: no rain map")
        return None
    os.makedirs(rainmap_dir(config), exist_ok=True)
    t0 = time.time()
    # The time step of the data [hours], checked against the spacing of the files (no time step is assumed)
    dt_hours = time_resolution_hours(config)
    check_time_step(mcsfiles, dt_hours)

    #########################################################################
    # The files of the month, one chunk per file (read by the tasks)
    #########################################################################
    fields = lazy_fields_of_month(mcsfiles, PCP_VARNAME)
    cloud, pcp, precip = fields["cloud"], fields["pcp"], fields["precip"]
    check_rate_units(fields["pcp_units"])
    ntimes = cloud.sizes["time"]
    # The fraction of the time steps of the calendar month that have a file
    month_hours = calendar.monthrange(int(year), int(month))[1] * 24.0
    time_coverage = min(1.0, ntimes * dt_hours / month_hours)
    longitude, latitude = fields["longitude"], fields["latitude"]

    #########################################################################
    # The maps (the graph; nothing is calculated before the file is written): sums over the files times the time step, so that the
    # rates [mm/h] become depths [mm] and the numbers of files become hours
    #########################################################################
    mcscloudct = cloud.sum(dim="time") * dt_hours
    mcsprecip = precip.where(cloud).sum(dim="time") * dt_hours
    totprecip = precip.sum(dim="time") * dt_hours
    mcspcpct = pcp.sum(dim="time") * dt_hours
    # The time of the month: the first second of it, in Epoch time
    months = np.zeros(1, dtype=int)
    months[0] = calendar.timegm(datetime.datetime(int(year), int(month), 1, 0, 0, 0).timetuple())

    #########################################################################
    # The output dataset
    #########################################################################
    var_dict = {
        "longitude": (["lat", "lon"], longitude.data, longitude.attrs),
        "latitude": (["lat", "lon"], latitude.data, latitude.attrs),
        "precipitation": (["time", "lat", "lon"], totprecip.expand_dims("time", axis=0).data),
        "mcs_precipitation": (["time", "lat", "lon"], mcsprecip.expand_dims("time", axis=0).data),
        "mcs_precipitation_count": (["time", "lat", "lon"], mcspcpct.expand_dims("time", axis=0).data),
        "mcs_cloud_count": (["time", "lat", "lon"], mcscloudct.expand_dims("time", axis=0).data),
        "ntimes": (["time"], xr.DataArray(ntimes).expand_dims("time", axis=0).data),
    }
    coord_dict = {"time": (["time"], months), "lat": (["lat"], fields["lat"]), "lon": (["lon"], fields["lon"])}
    gattr_dict = {"title": "MCS precipitation accumulation", "contact": "Zhe Feng, zhe.feng@pnnl.gov", "created_on": time.ctime(time.time()),
                  "time_resolution_hour": dt_hours, "time_coverage": time_coverage}
    dsout = xr.Dataset(var_dict, coords=coord_dict, attrs=gattr_dict)
    attrs = {
        "time": {"long_name": "Epoch Time (since 1970-01-01T00:00:00)", "units": "Seconds since 1970-1-1 0:00:00 0:00"},
        "lon": {"long_name": "Longitude", "units": "degree"},
        "lat": {"long_name": "Latitude", "units": "degree"},
        "ntimes": {"long_name": "Number of times in the month", "units": "count"},
        "precipitation": {"long_name": "Total precipitation", "units": "mm"},
        "mcs_precipitation": {"long_name": "MCS precipitation", "units": "mm"},
        "mcs_precipitation_count": {"long_name": "Number of hours MCS precipitation is recorded", "units": "hour"},
        "mcs_cloud_count": {"long_name": "Number of hours MCS cloud is recorded", "units": "hour"},
    }
    for name, values in attrs.items():
        dsout[name].attrs.update(values)

    #########################################################################
    # Calculate (the files are read here, by the tasks), then write from this process
    #########################################################################
    dsout = dsout.compute()
    comp = dict(zlib=True, _FillValue=np.nan, dtype="float32")
    encoding = {var: comp for var in dsout.data_vars}
    if os.path.isfile(outfile):
        os.remove(outfile)
    dsout.to_netcdf(path=outfile, mode="w", format="NETCDF4", unlimited_dims="time", encoding=encoding)
    logger.info(f"{outfile}: {ntimes} files of {dt_hours:g} h ({time_coverage:.0%} of the month), {time.time() - t0:.0f} s")
    return outfile


def rainmap_driver(config):
    """
    The pipeline step rainmap (run_rainmap: True): the maps of every calendar month of the period that has pixel-level files.

    Args:
        config: dictionary
            Loaded config.

    Returns:
        files: list of strings
            The files that were written (expected_outputs).
    """
    logger = logging.getLogger(__name__)
    months = months_of_period(config)
    logger.info(f"Monthly maps of the MCS precipitation for {len(months)} month(s)")
    # Loop over the months of the period: one file each, calculated one after the other (the workers of the run share the work of a month)
    for year, month in months:
        compute_monthly_rainmap(config, year, month)
    return expected_outputs(config)
