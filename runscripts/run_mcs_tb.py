import os
import sys
import logging
import dask
from dask.distributed import Client, LocalCluster
from pyflextrkr.ft_utilities import load_config, setup_logging
from pyflextrkr.idfeature_driver import idfeature_driver
from pyflextrkr.tracksingle_driver import tracksingle_driver
from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.trackstats_driver import trackstats_driver
from pyflextrkr.identifymcs import identifymcs_tb
from pyflextrkr.mapfeature_driver import mapfeature_driver
from pyflextrkr.movement_speed import movement_speed

if __name__ == '__main__':

    # Set the logging message level
    setup_logging()
    logger = logging.getLogger(__name__)

    # Load configuration file
    config_file = sys.argv[1]
    config = load_config(config_file)

    stats_format = config.get("stats_format", "dense")
    if stats_format not in ("dense", "rows"):
        sys.exit(f"stats_format must be 'dense' or 'rows', not '{stats_format}'")

    # Specify track statistics file basename and pixel-level output directory
    # for mapping track numbers to pixel files
    trackstats_filebase = config['trackstats_filebase']  # All Tb tracks
    mcstbstats_filebase = config['mcstbstats_filebase']  # MCS tracks defined by Tb-only
    mcstbmap_outpath = 'mcstracking_tb'     # Output directory for Tb-only MCS
    alltrackmap_outpath = 'ccstracking'     # Output directory for all Tb tracks

    ################################################################################################
    # Parallel processing options
    if config['run_parallel'] == 1:
        # Set Dask temporary directory for workers
        dask_tmp_dir = config.get("dask_tmp_dir", "./")
        dask.config.set({'temporary-directory': dask_tmp_dir})
        # Local cluster
        cluster = LocalCluster(n_workers=config['nprocesses'], threads_per_worker=1)
        client = Client(cluster)
        client.run(setup_logging)
    elif config['run_parallel'] == 2:
        # Dask scheduler
        # Get the scheduler filename from input argument
        scheduler_file = sys.argv[2]
        timeout = config.get("timeout", 120)
        client = Client(scheduler_file=scheduler_file)
        # client.wait_for_workers(n_workers=n_workers, timeout=timeout)
        client.run(setup_logging)
    else:
        logger.info(f"Running in serial.")

    # Step 1 - Identify features
    if config['run_idfeature']:
        idfeature_driver(config)

    # Step 2 - Link features in time adjacent files
    if config['run_tracksingle']:
        tracksingle_driver(config)

    # Step 3 - Track features through the entire dataset
    if config['run_gettracks']:
        tracknumbers_filename = gettracknumbers(config)

    # Step 4 - Calculate track statistics
    if config['run_trackstats']:
        trackstats_filename = trackstats_driver(config)

    # Step 5 - Identify MCS using Tb
    if config['run_identifymcs']:
        if stats_format == "rows":
            from pyflextrkr.identifymcs_tb_rows import identifymcs_tb_rows
            mcsstats_filename = identifymcs_tb_rows(config)
        else:
            mcsstats_filename = identifymcs_tb(config)

    # Step 6 - Map tracking to pixel files
    if config['run_mapfeature']:
        # Map Tb-only MCS track numbers to pixel files (provide outpath_basename keyword)
        if stats_format == "rows":
            from pyflextrkr.mapfeature_rows import mapfeature_driver_rows
            mapfeature_driver_rows(config, trackstats_filebase=mcstbstats_filebase, outpath_basename=mcstbmap_outpath)
        else:
            mapfeature_driver(config, trackstats_filebase=mcstbstats_filebase, outpath_basename=mcstbmap_outpath)
        # Map all Tb track numbers to pixel level files (provide outpath_basename keyword)
        # mapfeature_driver(config, trackstats_filebase=trackstats_filebase, outpath_basename=alltrackmap_outpath)

    # Step 7 - Movement speed calculation
    if config['run_speed']:
        # For Tb-only MCS tracking, provide trackstats_filebase and pixelpath_basename keywords
        if stats_format == "rows":
            from pyflextrkr.movement_speed_rows import movement_speed_rows
            movement_speed_rows(config, trackstats_filebase=mcstbstats_filebase, pixelpath_basename=mcstbmap_outpath)
        else:
            movement_speed(config, trackstats_filebase=mcstbstats_filebase, pixelpath_basename=mcstbmap_outpath)

    # Step 8 - Optional: write dense netCDF from row tables (stats_format: rows, run_dense_netcdf: True)
    if stats_format == "rows" and config.get("run_dense_netcdf", False):
        from pyflextrkr.rowstats import write_dense_netcdf_of_run
        # The statistics of the last step that ran: speed (final), else identifymcs (MCS tracks), else trackstats
        preferred = [config['mcsfinal_filebase']] if config['run_speed'] else []
        write_dense_netcdf_of_run(config, preferred + [mcstbstats_filebase, trackstats_filebase])