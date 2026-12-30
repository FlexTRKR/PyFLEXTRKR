"""
Read the input variables of one time from one combined file or from several files (config input_sources).

The main file (clouddata_path, databasename) defines the times of the tracking and the grid. It can contain all the variables (a combined
file), or only some of them (e.g., Tb), with the others in separate files on the same grid, one entry of input_sources for each set:

    input_sources:
      stageiv:
        path: '/path/StageIV/'              # folder of the files
        filename_format: 'ST4.%Y%m%d%H_4km.nc'   # strftime pattern of the file name at the time of the main file
        subdir_format: '%Y'                 # strftime pattern of the sub-folder (optional)
        variables: ['PCP_acc1h']            # variables to read
        rename: {PCP_acc1h: precip}         # new names (optional)

A file that does not exist gives missing data (NaN) for its variables, and the name of the source in the attribute missing_sources of
the Dataset, so that a gap of one source neither stops the tracking nor passes unnoticed.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import glob
import logging
import os

import numpy as np
import pandas as pd
import xarray as xr


def minutes_apart(minute, other):
    """
    Distance of two minutes of the hour on the clock: minute 59 is 1 minute from minute 0.

    Args:
        minute, other: int or int array
            Minutes of the hour (0-59).

    Returns:
        distance: int or int array
            0 to 30 minutes.
    """
    return np.abs((minute - other + 30) % 60 - 30)


def source_filename(source, timestamp):
    """
    Name of the file of a source at a time.

    Args:
        source: dictionary
            One entry of input_sources (path, filename_format, optional subdir_format).
        timestamp: pandas.Timestamp
            Time of the main file.

    Returns:
        filename: string
            Full path of the file (it may not exist).
    """
    subdir = timestamp.strftime(source["subdir_format"]) if source.get("subdir_format") else ""
    return os.path.join(source["path"], subdir, timestamp.strftime(source["filename_format"]))


def template_file(source, timestamp):
    """
    Any file of a source in the folder of a time (the constant start of the file name is the same).

    Args:
        source: dictionary
            One entry of input_sources.
        timestamp: pandas.Timestamp
            Time of the main file.

    Returns:
        filename: string or None
            None if the folder has no file of the source.
    """
    prefix = source["filename_format"].split("%")[0]
    return next(glob.iglob(os.path.join(os.path.dirname(source_filename(source, timestamp)), f"{prefix}*")), None)


def missing_source_dataset(source, timestamp):
    """
    Dataset of missing data for a source without a file at this time: the variables of another file of the source, all NaN.

    Args:
        source: dictionary
            One entry of input_sources.
        timestamp: pandas.Timestamp
            Time of the main file (the template is searched in the sub-folder of this time first).

    Returns:
        ds: Xarray Dataset
            The variables of the source with NaN.

    Raises:
        FileNotFoundError: the source has no file at all in the folder of this time (a wrong path, not a gap).
    """
    # Any file of the source is a template for the dimensions
    template = template_file(source, timestamp)
    if template is None:
        prefix, folder = source["filename_format"].split("%")[0], os.path.dirname(source_filename(source, timestamp))
        raise FileNotFoundError(f"No files {prefix}* in {folder} (check path, subdir_format and filename_format of input_sources)")
    with xr.open_dataset(template, decode_timedelta=False) as ds:
        ds = ds[list(source["variables"])].load()
    return xr.full_like(ds.astype(np.float32), np.nan)


def single_time(ds, timestamp, time_dimname, tolerance_min):
    """
    Select the time of a Dataset closest to a timestamp and drop the time dimension.

    Args:
        ds: Xarray Dataset
            Dataset with or without a time dimension (and with or without a time coordinate).
        timestamp: pandas.Timestamp
            Time to select.
        time_dimname: string
            Name of the time dimension.
        tolerance_min: float
            Largest time difference allowed [minutes]. Without a time coordinate the file name is trusted.

    Returns:
        ds: Xarray Dataset
            Dataset without the time dimension.

    Raises:
        ValueError: no time within the tolerance, or several times without a time coordinate.
    """
    if time_dimname not in ds.dims:
        return ds
    if time_dimname not in ds.coords:
        if ds.sizes[time_dimname] != 1:
            raise ValueError(f"The file has {ds.sizes[time_dimname]} times and no coordinate {time_dimname}: cannot select {timestamp}")
        return ds.isel({time_dimname: 0})
    # Time difference of every time of the file
    diff_min = np.abs((pd.DatetimeIndex(ds[time_dimname].values) - timestamp).total_seconds().values) / 60.0
    itime = int(np.argmin(diff_min))
    if diff_min[itime] > tolerance_min:
        raise ValueError(f"No time within {tolerance_min} min of {timestamp} (closest: {diff_min[itime]:.1f} min)")
    return ds.isel({time_dimname: itime}, drop=True)


def source_coordinates(ds, config):
    """
    The latitude, longitude and time variables of a file, by the names of the config and the common ones.

    Args:
        ds: Xarray Dataset
            Opened file.
        config: dictionary
            Config (y_coordname, x_coordname, y_dimname, x_dimname, time_dimname).

    Returns:
        names: dictionary
            {'latitude', 'longitude', 'time': name of the variable, or None if the file has none}.
    """
    candidates = {"latitude": (config.get("y_coordname"), config.get("y_dimname", "lat"), "latitude", "lat"),
                  "longitude": (config.get("x_coordname"), config.get("x_dimname", "lon"), "longitude", "lon"),
                  "time": (config.get("time_dimname", "time"), "base_time")}
    return {what: next((n for n in names if n is not None and n in ds.variables), None) for what, names in candidates.items()}


def check_source_coordinates(name, ds_source, ds, timestamp, config):
    """
    Stop if the latitude, the longitude (1D or 2D) or the time in the file of a source is not that of the main file. A coordinate that
    the file does not have cannot be checked (warn_unchecked_sources says so once).

    Args:
        name: string
            Name of the source, for the message.
        ds_source: Xarray Dataset
            Opened file of the source, with all its variables.
        ds: Xarray Dataset
            Main Dataset.
        timestamp: pandas.Timestamp
            Time of the main file.
        config: dictionary
            Config (names, see source_coordinates; input_time_tolerance, default 5 minutes).

    Raises:
        ValueError: another grid or another time.
    """
    y_dimname, x_dimname = config.get("y_dimname", "lat"), config.get("x_dimname", "lon")
    names, main = source_coordinates(ds_source, config), source_coordinates(ds, config)

    def grid(dataset, var, dim):
        """
        The coordinate on the 2D grid [y, x], from a 1D or 2D variable with or without a time dimension.

        Args:
            dataset: xarray Dataset
                Dataset with the coordinate.
            var: string
                Name of the coordinate variable.
            dim: string
                Dimension of the coordinate if it is 1D.

        Returns:
            values: np.ndarray
                Coordinate [y, x].
        """
        values = dataset[var]
        values = values.isel({d: 0 for d in values.dims if d not in (y_dimname, x_dimname)}).values.astype(float)
        if values.ndim == 1:
            values = values[:, None] if dim == y_dimname else values[None, :]
        return np.broadcast_to(values, (dataset.sizes[y_dimname], dataset.sizes[x_dimname]))

    # Loop over the two coordinates of the grid (sizes that differ are an error of the caller)
    same_size = all(ds_source.sizes.get(d) == ds.sizes[d] for d in (y_dimname, x_dimname))
    for what, dim in (("latitude", y_dimname), ("longitude", x_dimname)):
        if same_size and names[what] is not None and main[what] is not None:
            difference = np.abs(grid(ds_source, names[what], dim) - grid(ds, main[what], dim))
            if not np.nanmax(difference) <= 1e-3:
                raise ValueError(f"{name}: the {what} ({names[what]}) is not that of the main file")
    # The time in the epoch variable base_time (single_time checks a time coordinate): seconds since 1970, or decoded by its units
    if names["time"] == "base_time" and ds_source["base_time"].size == 1:
        value = ds_source["base_time"].values.ravel()[0]
        time = pd.Timestamp(value) if np.issubdtype(np.asarray(value).dtype, np.datetime64) else pd.Timestamp(float(value), unit="s")
        if abs((time - timestamp).total_seconds()) > 60 * config.get("input_time_tolerance", 5):
            raise ValueError(f"{name}: base_time is {time}, the time of the main file is {timestamp}")


def warn_unchecked_sources(config, timestamp):
    """
    One warning at the start of the run for every source whose files have no latitude, longitude or time: only their size and the name
    of the file say that they are on the grid and at the time of the main file.

    Args:
        config: dictionary
            Config (input_sources).
        timestamp: pandas.Timestamp
            Time whose folder is searched for a file of the source.

    Returns:
        unchecked: dictionary
            {name of the source: list of the coordinates that its files do not have}.
    """
    unchecked = {}
    # Loop over the sources: the coordinates of one file (a source without any file there is reported when its files are read)
    for name, source in (config.get("input_sources", None) or {}).items():
        template = template_file(source, timestamp)
        if template is None:
            continue
        with xr.open_dataset(template, decode_timedelta=False) as ds:
            absent = [what for what, var in source_coordinates(ds, config).items() if var is None]
        if absent:
            unchecked[name] = absent
            logging.getLogger(__name__).warning(
                f"input_sources {name}: the files have no {', '.join(absent)}, so only the size of the grid and the file name are checked")
    return unchecked


def add_input_sources(ds, config):
    """
    Add the variables of the separate files (config input_sources) to the Dataset of the main file, and convert units.

    Args:
        ds: Xarray Dataset
            Dataset of the main file, with the dimensions [time, (z), y, x] and a time coordinate. With input_sources it must
            have, or is reduced to (idclouds_hourly), a single time.
        config: dictionary
            input_sources: dictionary (default: None), the separate files, see the top of this module.
            input_time_tolerance: float (default: 5), largest time difference [minutes] between a source and the main file.
            idclouds_hourly, idclouds_minute: int (defaults: 0, 0), with idclouds_hourly: 1 only the time of the main file closest to
                this minute of the hour is used (e.g., 0 for half-hourly Tb files used as hourly data).
            input_convert: dictionary (default: None), {variable or coordinate name: factor}, e.g., {heightAboveSea: 0.001}.
            time_dimname, y_dimname, x_dimname: dimension names.

    Returns:
        ds: Xarray Dataset
            Dataset with all the variables; the attribute missing_sources lists the sources without a file ('' for none).
    """
    logger = logging.getLogger(__name__)
    time_dimname = config.get("time_dimname", "time")
    y_dimname, x_dimname = config.get("y_dimname", "lat"), config.get("x_dimname", "lon")
    tolerance = config.get("input_time_tolerance", 5)
    sources = config.get("input_sources", None) or {}
    minute = config.get("idclouds_minute", 0) if config.get("idclouds_hourly", 0) == 1 else None
    convert = config.get("input_convert", None) or {}

    # One time per file: the one closest to the minute of the hour
    if minute is not None and ds.sizes[time_dimname] > 1:
        minutes = ds[time_dimname].dt.minute.values
        ds = ds.isel({time_dimname: [int(np.argmin(minutes_apart(minutes, minute)))]})

    missing = []
    if len(sources) > 0:
        if ds.sizes[time_dimname] != 1:
            raise ValueError("input_sources needs one time in the main file: set idclouds_hourly: 1 and idclouds_minute")
        timestamp = pd.Timestamp(ds[time_dimname].values[0])
        # The time of the file names is rounded to the minute (e.g., 00:30:00.013 in MergedIR)
        timestamp_name = timestamp.round("min")
        # Loop over the sources: read the variables at the time of the main file and add them to its Dataset
        for name, source in sources.items():
            filename = source_filename(source, timestamp_name)
            if os.path.isfile(filename):
                with xr.open_dataset(filename, decode_timedelta=False) as ds_source:
                    check_source_coordinates(name, ds_source, ds, timestamp, config)
                    ds_source = single_time(ds_source[list(source["variables"])], timestamp, time_dimname, tolerance).load()
            else:
                logger.warning(f"{name}: no file {filename}, its variables are missing at this time")
                missing.append(name)
                ds_source = missing_source_dataset(source, timestamp_name)
                ds_source = ds_source.isel({time_dimname: 0}, drop=True) if time_dimname in ds_source.dims else ds_source
            ds_source = ds_source.rename(source.get("rename", None) or {})
            # The grids must be the same: check the size, and the coordinates where the source has them
            for dim in (y_dimname, x_dimname):
                if ds_source.sizes[dim] != ds.sizes[dim]:
                    raise ValueError(f"{name}: {dim} has {ds_source.sizes[dim]} points, the main file has {ds.sizes[dim]}")
                if dim in ds_source.coords and dim in ds.coords:
                    if np.max(np.abs(ds_source[dim].values - ds[dim].values)) > 1e-3:
                        raise ValueError(f"{name}: the coordinate {dim} is not that of the main file")
                ds_source = ds_source.drop_vars(dim, errors="ignore")
            # Add every variable with the time dimension of the main file
            for var in ds_source.data_vars:
                if var in ds:
                    raise ValueError(f"{name}: the variable {var} is already in the main file (use rename)")
                ds[var] = ds_source[var].expand_dims({time_dimname: ds[time_dimname].values})

    # Unit conversion, e.g., heights from m to km
    for name, factor in convert.items():
        if name not in ds.variables:
            # (a variable that is filled with missing data later needs no conversion)
            if config.get("input_fill_missing", False) and name in fillable_variables(config):
                continue
            raise ValueError(f"input_convert: {name} is not in the input")
        attrs = dict(ds[name].attrs, converted_by_factor=factor)
        if name in ds.coords:
            ds = ds.assign_coords({name: (ds[name].dims, ds[name].values * factor, attrs)})
        else:
            ds[name] = (ds[name].dims, ds[name].values * np.float32(factor), attrs)
    ds.attrs["missing_sources"] = ",".join(missing)
    return ds


def fillable_variables(config):
    """
    The input variables that may be absent from some files with input_fill_missing: True: the precipitation, the melting level and the
    additional variables of pass_varname. The Tb and the 3D reflectivity are always needed.

    Args:
        config: dictionary
            Config (pcp_varname, meltlevel_varname for feature_type tb_pf_radar3d, pass_varname).

    Returns:
        names: list of strings
    """
    names = [config.get("pcp_varname")]
    if "radar3d" in config.get("feature_type", ""):
        names.append(config.get("meltlevel_varname"))
    names += list(config.get("pass_varname", None) or [])
    return [name for name in dict.fromkeys(names) if name is not None]


def fill_missing_variables(ds, config, filename=""):
    """
    Add the variables that are absent from a file as fields of missing data (config input_fill_missing: True).

    Args:
        ds: Xarray Dataset
            Input Dataset with the Tb (config tb_varname), which gives the dimensions.
        config: dictionary
            Config, see fillable_variables.
        filename: string (default: '')
            Input file, for the log.

    Returns:
        ds: Xarray Dataset
            With all the variables; the names of the added ones are appended to the attribute missing_sources.
    """
    missing = [name for name in fillable_variables(config) if name not in ds.variables]
    # Loop over the absent variables: a field of NaN with the dimensions of the Tb
    for name in missing:
        ds[name] = xr.full_like(ds[config["tb_varname"]].astype(np.float32), np.nan).assign_attrs(long_name=f"{name} (missing in the input)")
    if missing:
        logging.getLogger(__name__).warning(f"{filename}: {missing} missing in the input, filled with missing data")
    ds.attrs["missing_sources"] = ",".join([s for s in (ds.attrs.get("missing_sources", ""), *missing) if s])
    return ds


def check_input_variables(files, config, nsample=10):
    """
    Stop if a variable that may be filled is in none of some sampled files: that is a wrong name in the config, not a gap.

    Args:
        files: list of strings
            Input files of the run (the main files).
        config: dictionary
            Config, see fillable_variables; the variables of input_sources count as present.
        nsample: int (default: 10)
            Number of files to open, evenly over the period.

    Raises:
        ValueError: a variable is in none of the files.
    """
    names = set(fillable_variables(config))
    # Variables that the separate files give (their names after the renaming); their own files are checked when they are read
    for source in (config.get("input_sources", None) or {}).values():
        rename = source.get("rename", None) or {}
        names -= {rename.get(v, v) for v in source["variables"]}
    # Loop over the sampled files until every variable was found
    for i in np.unique(np.linspace(0, len(files) - 1, nsample).astype(int)):
        if not names:
            return
        with xr.open_dataset(files[i], decode_timedelta=False) as ds:
            names -= set(ds.variables)
    if names:
        raise ValueError(f"The input variables {sorted(names)} of the config are in none of {min(nsample, len(files))} sampled input files")


def select_pass_variables(ds, config, itime=0):
    """
    The additional input variables that are copied to the pixel-level output (config pass_varname).

    Args:
        ds: Xarray Dataset
            Input Dataset (after geolimits).
        config: dictionary
            pass_varname: list of input variable names, or dictionary {input name: output name} (default: None, no variables).
            time_dimname, y_dimname, x_dimname: dimension names.
        itime: int (default: 0)
            Time index.

    Returns:
        ds_pass: Xarray Dataset or None
            The variables [y, x] with their output names and attributes.

    Raises:
        ValueError: a variable is not in the input or is not a 2D field.
    """
    names = config.get("pass_varname", None)
    if not names:
        return None
    names = dict(names) if isinstance(names, dict) else {name: name for name in names}
    missing = [name for name in names if name not in ds.data_vars]
    if missing:
        raise ValueError(f"pass_varname: {missing} are not variables of the input {list(ds.data_vars)}")
    time_dimname = config.get("time_dimname", "time")
    dims = {config.get("y_dimname", "lat"), config.get("x_dimname", "lon")}
    ds_pass = ds[list(names)]
    ds_pass = ds_pass.isel({time_dimname: itime}) if time_dimname in ds_pass.dims else ds_pass
    # Loop over the variables: only 2D fields fit the pixel-level output
    for name, var in ds_pass.data_vars.items():
        if set(var.dims) != dims:
            raise ValueError(f"pass_varname: {name} has the dimensions {var.dims}, a 2D field {sorted(dims)} is needed")
    return ds_pass.rename(names).reset_coords(drop=True).load()
