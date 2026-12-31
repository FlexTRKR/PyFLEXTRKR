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
from pyflextrkr.link_mergesplit_tracks import link_mergesplit_tracks
from pyflextrkr.mapfeature_driver import mapfeature_driver

# Purpose: Main script for tracking generic features
# Author: Zhe Feng (zhe.feng@pnnl.gov)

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
    finalstats_filebase = config['finalstats_filebase']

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

    # Step 5 - Link merge/split tracks to main tracks
    if config['run_mergesplit']:
        if stats_format == "rows":
            from pyflextrkr.link_mergesplit_tracks_rows import link_mergesplit_tracks_rows
            finaltrackstats_filename = link_mergesplit_tracks_rows(config)
        else:
            finaltrackstats_filename = link_mergesplit_tracks(config)

    # Step 6 - Map tracking to pixel files
    if config['run_mapfeature']:
        if stats_format == "rows":
            from pyflextrkr.mapfeature_rows import mapfeature_driver_rows
            mapfeature_driver_rows(config, trackstats_filebase=finalstats_filebase)
        else:
            mapfeature_driver(config, trackstats_filebase=finalstats_filebase)

    # Step 7 - Optional: movement speed (run_speed) and smooth trajectories (run_trajectory), added to the statistics of the pixel files
    if config.get('run_speed', False) or config.get('run_trajectory', False):
        from pyflextrkr.motion_steps import motion_steps
        motion_steps(config, client if config['run_parallel'] else None, statistics=finalstats_filebase)

    # Step 8 - Optional: write dense netCDF from row tables (stats_format: rows, run_dense_netcdf: True)
    if stats_format == "rows" and config.get("run_dense_netcdf", False):
        from pyflextrkr.rowstats import write_dense_netcdf_of_run
        # The linked statistics when the merge/split step is on, else (or if they are missing) the track statistics
        preferred = [finalstats_filebase] if config['run_mergesplit'] else []
        write_dense_netcdf_of_run(config, preferred + [config['trackstats_filebase']])

    # If Step 5 (link merge/split tracks) is not desired, it can be skipped (comment it out)
    # In that case, use the following for Step 6 (no need to provide trackstats_filebase argument)
    # # Step 6 - Map tracking to pixel files
    # if config['run_mapfeature']:
    #     mapfeature_driver(config)