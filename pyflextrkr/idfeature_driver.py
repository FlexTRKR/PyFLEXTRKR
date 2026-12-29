"""
Step 1: find the input data and run the feature identification of the feature type of the config, in parallel.
"""
import os
import sys
import glob
import logging
import xarray as xr
import pandas as pd
import dask
from pyflextrkr.ft_utilities import subset_files_timerange, convert_to_cftime, precompute_grid_area

def idfeature_driver(config):
    """
    Driver for feature identification.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        Feature identification are written to netCDF files.
    """

    logger = logging.getLogger(__name__)
    logger.info('Identifying features from raw data')

    clouddata_path = config["clouddata_path"]
    databasename = config.get("databasename", "")
    start_basetime = config.get("start_basetime", None)
    end_basetime = config.get("end_basetime", None)
    run_parallel = config["run_parallel"]
    feature_type = config["feature_type"]
    input_format = config.get("input_format", "netcdf")

    # Load function depending on feature_type
    if feature_type == "generic":
        from pyflextrkr.idfeature_generic import idfeature_generic as id_feature
    elif feature_type == "radar_cells":
        from pyflextrkr.idcells_reflectivity import idcells_reflectivity as id_feature
    elif feature_type == "radar_feature":
        from pyflextrkr.idfeature_radar3d import idfeature_radar3d as id_feature
    elif "tb_pf" in feature_type:
        from pyflextrkr.idclouds_tbpf import idclouds_tbpf as id_feature
    elif "coldpool" in feature_type:
        from pyflextrkr.idcoldpool import idcoldpool as id_feature
    else:
        logger.critical(f"ERROR: Unknown feature_type: {feature_type}")
        logger.critical("Tracking will now exit.")
        sys.exit()

    # Optional capability: combine multiple netcdf/zarr input files into one
    # lazily-read Dataset spanning the full time range, and dispatch dask
    # tasks per TIME FRAME (not per file) in batches, rather than building one
    # task per input file. This is additive: existing feature types keep
    # using the per-file/per-time dispatch below unchanged unless this flag
    # is explicitly set.
    if config.get("combine_files", False):
        _run_idfeature_combined(id_feature, config)
        logger.info('Done with features from raw data.')
        return

    if input_format.lower() == "zarr":

        # One store with all times (from a catalog, or a local store): the frames of the period, with the variables of this feature type
        ds = open_zarr_input(config)

        # Get the number of time steps
        nfiles = ds.sizes['time']
        if nfiles == 0:
            logger.critical("ERROR: No time steps found in the zarr input within the specified time range.")
            logger.critical("Tracking will now exit.")
            sys.exit(1)
        logger.info(f"Total number of time steps to process: {nfiles}")

        # Pre-compute grid area file if area_method is 'latlon'
        precompute_grid_area(config)

        # Serial
        if run_parallel == 0:
            final_result = []
            for ifile in range(0, nfiles):
                # Subset one time from the DataSets and combine them
                final_result.append(id_feature(ds.isel(time=ifile), config))
        # Parallel
        elif run_parallel >= 1:
            results = []
            for ifile in range(0, nfiles):
                # Subset one time from the DataSets and combine them
                result = dask.delayed(id_feature)(ds.isel(time=ifile), config)
                results.append(result)
            final_result = dask.compute(*results)
            from dask.distributed import wait       # only the parallel mode needs the `distributed` package (the CI environment has none)
            wait(final_result)
        else:
            sys.exit('Valid parallelization flag not provided')

    elif input_format.lower() == "netcdf":

        time_format = config["time_format"]
        # Optional sub-folders of clouddata_path: strftime pattern of the folder name, e.g. '%Y%m%d' for one
        # folder per day (None: the files are directly in clouddata_path)
        subdir_format = config.get("clouddata_subdir_format", None)

        # Identify files to process
        infiles_info = subset_files_timerange(
            clouddata_path,
            databasename,
            start_basetime=start_basetime,
            end_basetime=end_basetime,
            time_format=time_format,
            subdir_format=subdir_format,
        )
        # Get file list
        rawdatafiles = infiles_info[0]
        nfiles = len(rawdatafiles)
        if nfiles == 0:
            logger.critical("ERROR: No files found in clouddata_path within the specified time range.")
            logger.critical("Tracking will now exit.")
            sys.exit(1)
        logger.info(f"Total number of files to process: {nfiles}")

        # With input_fill_missing a variable that is in no file would be filled everywhere: stop on a wrong name
        if config.get("input_fill_missing", False):
            from pyflextrkr.input_sources import check_input_variables
            check_input_variables(rawdatafiles, config)

        # Separate input files: say once which of them have no coordinates to compare with the main file
        if config.get("input_sources", None):
            from pyflextrkr.input_sources import warn_unchecked_sources
            warn_unchecked_sources(config, pd.Timestamp(config["start_basetime"], unit="s"))

        # Pre-compute grid area file if area_method is 'latlon'
        precompute_grid_area(config, first_file=rawdatafiles[0])

        # Serial
        if run_parallel == 0:
            final_result = []
            for ifile in range(0, nfiles):
                final_result.append(id_feature(rawdatafiles[ifile], config))
        # Parallel
        elif run_parallel >= 1:
            results = []
            for ifile in range(0, nfiles):
                result = dask.delayed(id_feature)(rawdatafiles[ifile], config)
                results.append(result)
            final_result = dask.compute(*results)
            from dask.distributed import wait       # only the parallel mode needs the `distributed` package (the CI environment has none)
            wait(final_result)
        else:
            sys.exit('Valid parallelization flag not provided')

    # radar_feature and tb_pf: record the frames that were skipped (miss_thresh), for the output check of the run script
    if feature_type == "radar_feature" or "tb_pf" in feature_type:
        from pyflextrkr.step_outputs import write_idfeature_manifest
        write_idfeature_manifest(config, nfiles, list(final_result))

    logger.info('Done with features from raw data.')
    return


def find_zarr_store(config):
    """
    Path of the local Zarr store of the input (a HEALPix store that is not in a catalog).

    The store is <healpix_path>/<healpix_basename>.zarr. healpix_basename may also be only the beginning of the name, if exactly one store
    starts with it.

    Args:
        config: dictionary
            healpix_path: string, folder of the store.
            healpix_basename: string, name of the store, with or without '.zarr'.

    Returns:
        store: string
            Path of the store.

    Raises:
        FileNotFoundError: no store has this name.
        ValueError: the name fits more than one store.
    """
    pattern = os.path.join(config["healpix_path"], config["healpix_basename"])
    # The exact name first: 'data.z1' must not be read as 'data.z10'
    exact = pattern if pattern.endswith(".zarr") else f"{pattern}.zarr"
    if os.path.isdir(exact):
        return exact
    stores = sorted(glob.glob(f"{pattern}*.zarr"))
    if not stores:
        raise FileNotFoundError(f"No zarr store found: {exact} (healpix_path and healpix_basename of the config)")
    if len(stores) > 1:
        names = ", ".join(os.path.basename(store) for store in stores)
        raise ValueError(f"healpix_basename fits {len(stores)} zarr stores ({names}): give the full name of one")
    return stores[0]


def open_zarr_input(config):
    """
    Open the Zarr input of idfeature: one store with all times, from an intake catalog (catalog_file) or a local store (healpix_path).

    Args:
        config: dictionary
            startdate, enddate: string, the period (both ends included), yyyymodd.hhmm.
            feature_type: string, decides which variables are kept.
            catalog_file, catalog_source: string, catalog input; with the optional catalog_location (default None) and catalog_params
                (default {}).
            healpix_path, healpix_basename: string, local store (without catalog_file); with the optional zarr_consolidated (default None:
                found automatically).
            olr_varname (or tb_varname, if olr2tb is False, the default), pcp_varname: string, the variables of tb_pf.
            reflectivity_varname: string, the variable of radar_cells.
            pass_varname: string or list of strings (default None), variables to keep in addition.

    Returns:
        ds: xr.Dataset
            The frames of the period (lazy), with the variables that the feature identification reads.

    Raises:
        KeyError: a variable of the config is not in the store.
    """
    logger = logging.getLogger(__name__)
    feature_type = config["feature_type"]

    if "catalog_file" in config:
        import intake     # For catalogs

        # Get catalog info from config
        catalog_file = config["catalog_file"]
        catalog_location = config.get("catalog_location", None)
        logger.info(f"Loading HEALPix catalog: {catalog_file}")
        in_catalog = intake.open_catalog(catalog_file)
        if catalog_location is not None:
            in_catalog = in_catalog[catalog_location]
        # Get the DataSet from the catalog
        ds = in_catalog[config["catalog_source"]](**config.get("catalog_params", {})).to_dask()
    else:
        # Read the local store directly
        in_file = find_zarr_store(config)
        logger.info(f"Opening HEALPix zarr store: {in_file}")
        # consolidated=None: auto-detect v2 (.zmetadata) or v3 (zarr.json) consolidated metadata
        ds = xr.open_zarr(in_file, consolidated=config.get("zarr_consolidated", None))

    # Make a list of required variables based on feature_type
    pass_varname = config.get("pass_varname", None) or []
    pass_varname = [pass_varname] if isinstance(pass_varname, str) else list(pass_varname)
    if "tb_pf" in feature_type:
        # Tb comes from the OLR (olr2tb) or is in the store
        ir_varname = config["olr_varname"] if config.get("olr2tb", False) else config.get("tb_varname", "tb")
        keep_vars = [ir_varname, config["pcp_varname"]] + pass_varname
    elif "radar_cells" in feature_type:
        keep_vars = [config["reflectivity_varname"]] + pass_varname
    else:
        # Keep all variables for other feature types
        keep_vars = list(ds.data_vars)
    missing = [var for var in keep_vars if var not in ds.variables]
    if missing:
        raise KeyError(f"Variable(s) {', '.join(missing)} not found in the zarr input, which has: {', '.join(ds.data_vars)}")
    # Subset to keep only the required variables (crs has the HEALPix resolution; it is a coordinate in some stores, a variable in others)
    ds = ds.drop_vars([var for var in ds.data_vars if var not in keep_vars + ["crs"]])
    if "tb_pf" in feature_type:
        # The index of the pixels is not used (the pixels are found from crs), but it is in memory (25 MB at zoom 9) and would go to the workers
        ds = ds.drop_vars([name for name in ds.coords if name not in ("time", "crs")])

    # Subset the period, with times in the calendar of the store
    calendar = ds['time'].dt.calendar
    start = convert_to_cftime(pd.to_datetime(config["startdate"], format='%Y%m%d.%H%M'), calendar)
    end = convert_to_cftime(pd.to_datetime(config["enddate"], format='%Y%m%d.%H%M'), calendar)
    return ds.sel(time=slice(start, end))


def count_input_frames(config):
    """
    Number of inputs that idfeature_driver processes for the period: files (netcdf) or time steps (zarr, and combine_files).

    Args:
        config: dictionary
            Loaded config (input_format, default "netcdf"; combine_files, default False; and the keys of the input).

    Returns:
        n_inputs: int
    """
    if config.get("input_format", "netcdf").lower() == "zarr":
        # Time steps of the store; only its metadata and time coordinate are read
        if config.get("combine_files", False):
            ds, _ = _open_combined_dataset(config)
            return int(ds.sizes[config.get("time_dimname", "time")])
        return int(open_zarr_input(config).sizes["time"])
    return len(subset_files_timerange(
        config["clouddata_path"], config.get("databasename", ""), config["start_basetime"], config["end_basetime"],
        time_format=config.get("time_format", "yyyymodd_hhmmss"), subdir_format=config.get("clouddata_subdir_format"))[0])


def _open_combined_dataset(config):
    """
    Lazily combine all input files within the configured time range into a
    single Xarray Dataset with the full time dimension, using Xarray's
    native multi-file lazy reading (xr.open_mfdataset for netcdf, xr.open_zarr
    for a single Cartesian zarr store).

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        ds: xr.Dataset
            Lazily-combined Dataset with a full time dimension.
        files: list of str
            The list of input files combined (netcdf only; empty list for zarr).
    """
    logger = logging.getLogger(__name__)
    input_format = config.get("input_format", "netcdf")
    time_dimname = config.get("time_dimname", "time")

    if input_format.lower() == "netcdf":
        clouddata_path = config["clouddata_path"]
        databasename = config.get("databasename", "")
        start_basetime = config.get("start_basetime", None)
        end_basetime = config.get("end_basetime", None)
        time_format = config["time_format"]

        infiles_info = subset_files_timerange(
            clouddata_path,
            databasename,
            start_basetime=start_basetime,
            end_basetime=end_basetime,
            time_format=time_format,
            subdir_format=config.get("clouddata_subdir_format", None),
        )
        files = infiles_info[0]
        nfiles = len(files)
        if nfiles == 0:
            logger.critical("ERROR: No files found in clouddata_path within the specified time range.")
            logger.critical("Tracking will now exit.")
            sys.exit(1)
        logger.info(f"Combining {nfiles} files lazily for batched time-frame processing.")

        ds = xr.open_mfdataset(
            files,
            combine="nested",
            concat_dim=time_dimname,
            chunks={time_dimname: 1},
            data_vars="minimal",
            coords="minimal",
            compat="override",
            decode_timedelta=False,
        )
        return ds, files
    elif input_format.lower() == "zarr":
        clouddata_path = config["clouddata_path"]
        databasename = config.get("databasename", "")
        in_files = sorted(glob.glob(f"{clouddata_path}{databasename}*.zarr"))
        if len(in_files) == 0:
            logger.critical(f"ERROR: No zarr store found matching {clouddata_path}{databasename}*.zarr")
            logger.critical("Tracking will now exit.")
            sys.exit(1)
        ds = xr.open_zarr(in_files[0], consolidated=config.get("zarr_consolidated", None))
        # Subset to configured [startdate, enddate] time range (matching the non-combined zarr branch)
        if config.get("startdate") is not None and config.get("enddate") is not None and time_dimname in ds.coords:
            cal = ds[time_dimname].dt.calendar
            start_dt = convert_to_cftime(pd.to_datetime(config["startdate"], format="%Y%m%d.%H%M"), cal)
            end_dt = convert_to_cftime(pd.to_datetime(config["enddate"], format="%Y%m%d.%H%M"), cal)
            ds = ds.sel({time_dimname: slice(start_dt, end_dt)})
        return ds, []
    else:
        logger.critical(f"ERROR: Unsupported input_format for combine_files: {input_format}")
        logger.critical("Tracking will now exit.")
        sys.exit(1)


def _get_dask_batch_size(config):
    """
    Determine the number of time frames to dispatch to Dask workers per batch.

    Either an explicit 'dask_batch_size', or
    (total worker threads) * 'dask_batch_multiplier' (default 64).

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        batch_size: int
    """
    dask_batch_size = config.get("dask_batch_size", None)
    if dask_batch_size is not None:
        return max(1, int(dask_batch_size))

    dask_batch_multiplier = config.get("dask_batch_multiplier", 64)
    run_parallel = config["run_parallel"]
    total_threads = config.get("nprocesses", 1)
    if run_parallel == 2:
        try:
            from dask.distributed import get_client
            client = get_client()
            # sum(client.nthreads().values()) gives the true total worker
            # thread count; avoid Client.scheduler_info(n_workers=...), which
            # can silently cap the worker count it reports.
            total_threads = sum(client.nthreads().values()) or total_threads
        except (ValueError, ImportError):
            pass
    return max(1, int(total_threads) * int(dask_batch_multiplier))


def _run_idfeature_combined(id_feature, config):
    """
    Driver branch for combine_files=True: combine all input files lazily into
    one Dataset spanning the full time range, then dispatch one task per time
    frame, in batches, waiting for each batch to finish before submitting the
    next one.

    Args:
        id_feature: function
            Feature identification function (accepts a Dataset time slice
            and config).
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        None. Feature identification results are written to netCDF files.
    """
    logger = logging.getLogger(__name__)
    run_parallel = config["run_parallel"]
    time_dimname = config.get("time_dimname", "time")

    ds, files = _open_combined_dataset(config)
    try:
        ntimes = ds.sizes[time_dimname]
        logger.info(f"Total number of time steps to process: {ntimes}")

        # Pre-compute grid area file if area_method is 'latlon'
        first_file = files[0] if len(files) > 0 else None
        precompute_grid_area(config, first_file=first_file)

        all_results = []
        if run_parallel == 0:
            for itime in range(ntimes):
                # Compute slice eagerly in serial mode so id_feature gets numpy-backed arrays (same as Dask workers)
                all_results.append(id_feature(ds.isel({time_dimname: [itime]}).compute(), config))
        elif run_parallel >= 1:
            batch_size = _get_dask_batch_size(config)
            nbatches = (ntimes + batch_size - 1) // batch_size
            logger.info(f"Dask batch size: {batch_size} ({nbatches} batch(es) total).")
            for ibatch in range(nbatches):
                istart = ibatch * batch_size
                iend = min(istart + batch_size, ntimes)
                results = []
                for itime in range(istart, iend):
                    result = dask.delayed(id_feature)(ds.isel({time_dimname: [itime]}), config)
                    results.append(result)
                final_result = dask.compute(*results)
                from dask.distributed import wait       # only the parallel mode needs the `distributed` package (the CI environment has none)
                wait(final_result)
                all_results.extend(final_result)
                logger.info(f"Batch {ibatch + 1}/{nbatches} done (time steps {istart}-{iend - 1}).")
        else:
            sys.exit('Valid parallelization flag not provided')

        feature_type = config.get("feature_type", "")
        if feature_type == "radar_feature" or "tb_pf" in feature_type:
            from pyflextrkr.step_outputs import write_idfeature_manifest
            write_idfeature_manifest(config, ntimes, all_results)
    finally:
        ds.close()
    return

