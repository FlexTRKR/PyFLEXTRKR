import os
import sys
import logging
import dask
from dask.distributed import Client, LocalCluster
from pyflextrkr.ft_utilities import load_config, setup_logging
# from pyflextrkr.regrid_lasso_reflectivity import regrid_lasso_reflectivity
from pyflextrkr.idfeature_driver import idfeature_driver
from pyflextrkr.advection_tiles import calc_mean_advection
from pyflextrkr.tracksingle_driver import tracksingle_driver
from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.trackstats_driver import trackstats_driver
from pyflextrkr.mapfeature_driver import mapfeature_driver
from pyflextrkr.regrid_celltracking_mask import regrid_celltracking_mask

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

    ################################################################################################
    # Parallel processing options
    run_parallel = config.get('run_parallel', 0)
    if run_parallel == 1:
        # Set Dask temporary directory for workers
        dask_tmp_dir = config.get("dask_tmp_dir", "./")
        dask.config.set({'temporary-directory': dask_tmp_dir})
        # Configure retry behavior for transient errors
        dask.config.set({'distributed.scheduler.allowed-failures': 3})
        # Local cluster
        cluster = LocalCluster(n_workers=config['nprocesses'], threads_per_worker=1)
        client = Client(cluster)
        client.run(setup_logging)
    elif run_parallel == 2:
        # Dask scheduler
        # Get the scheduler filename from input argument
        scheduler_file = sys.argv[2]
        timeout = config.get("timeout", 120)
        # Configure retry behavior for transient errors
        dask.config.set({'distributed.scheduler.allowed-failures': 3})
        client = Client(scheduler_file=scheduler_file)
        client.run(setup_logging)
    else:
        logger.info(f"Running in serial.")

    # Step 0 - Regrid reflectivity
    if config.get('run_regridreflectivity', False):
        # Load function depending on feature_type
        if config['input_source'] == 'wrf_regrid':
            from pyflextrkr.regrid_lasso_reflectivity import regrid_lasso_reflectivity as regrid_func
        elif config['input_source'] == 'csapr_cacti':
            from pyflextrkr.regrid_csapr_reflectivity import regrid_csapr_reflectivity as regrid_func
        elif config['input_source'] == 'radar':
            from pyflextrkr.regrid_radar_reflectivity import regrid_radar_reflectivity as regrid_func
        regrid_func(config)

    # Step 1 - Identify features
    if config.get('run_idfeature', False):
        idfeature_driver(config)

    # Step 2 - Run advection calculation
    if config.get('run_advection', False):
        logger.info('Calculating domain mean advection.')
        driftfile = calc_mean_advection(config)
    else:
        driftfile = None
    config.update({"driftfile": driftfile})

    # Step 3 - Link features in time adjacent files
    if config.get('run_tracksingle', False):
        tracksingle_driver(config)

    # Step 4 - Track features through the entire dataset
    if config.get('run_gettracks', False):
        tracknumbers_filename = gettracknumbers(config)

    # Step 5 - Calculate track statistics
    if config.get('run_trackstats', False):
        trackstats_filename = trackstats_driver(config)

    # Step 6 - Map tracking to pixel files
    if config.get('run_mapfeature', False):
        if stats_format == "rows":
            from pyflextrkr.mapfeature_rows import mapfeature_driver_rows
            mapfeature_driver_rows(config)
        else:
            mapfeature_driver(config)

    # Step 7 - Regrid pixel masks to original grid
    if config.get('run_regridmask', False):
        regrid_celltracking_mask(config)

    # Step 8 - Optional: write dense netCDF from row tables (stats_format: rows, run_dense_netcdf: True)
    if stats_format == "rows" and config.get("run_dense_netcdf", False):
        from pyflextrkr.rowstats import write_dense_netcdf_of_run
        write_dense_netcdf_of_run(config, [config['trackstats_filebase']])