"""
Add smooth trajectories that stay close to the feature masks to the statistics of a finished tracking run (docs/trajectory.md). It works for all
feature types and needs the pixel files and the statistics. If the statistics have no movement yet (convective cells, generic features), or no
movement of the cloud shield although the config has speed_ccs: True, that movement is calculated first.

Only the new variables are added; the statistics file is replaced when its changed copy is complete.

Usage:
    python run_trajectory.py config.yml                  # the format of the run (stats_format); Dask LocalCluster with nprocesses workers
    python run_trajectory.py config.yml --output both    # the .rows folder and the dense netCDF file; also: rows, dense
Files with other names than those of the config:
    --statistics NAME        base name of the statistics, e.g. mcs_tracks_final_ (followed by <startdate>_<enddate>)
    --stats_path FOLDER      folder of the statistics
    --pixel_path FOLDER      folder with the pixel files, e.g. .../mcstracking_tb/20211024.0000_20211025.0000/

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import glob
import logging
import os
import sys

import numpy as np
from netCDF4 import Dataset

from pyflextrkr.ft_utilities import get_pixel_area, load_config, setup_logging
from pyflextrkr.motion_steps import add_speed_components, copy_variables, motion_config, motion_steps, statistics_variables
from pyflextrkr.movement_speed import movement_attrs, movement_component_attrs, movement_sets
from pyflextrkr.trajectory import output_names, statistics_filebase, trajectory_masks


def choose_files(config, output):
    """
    The file that the steps change and the one that gets a copy of the new variables.

    Args:
        config: dictionary
            Config of motion_config.
        output: string or None
            rows, dense or both; None: the format of the run (stats_format).

    Returns:
        source, copy: string, string or None
            source: .rows folder or dense file that exists; copy: the other format, None if it is not wanted.
    """
    stem = f"{config['stats_outpath']}{statistics_filebase(config)}{config['startdate']}_{config['enddate']}"
    files = {"rows": stem + ".rows", "dense": stem + ".nc"}
    output = output or config.get("stats_format", "dense")
    if output != "both":
        if not os.path.exists(files[output]):
            sys.exit(f"{files[output]} does not exist")
        return files[output], None
    if not os.path.exists(files["rows"]):
        sys.exit(f"--output both needs the row tables, {files['rows']} does not exist")
    return files["rows"], files["dense"]


def make_grid_area_file(config):
    """
    Make the file with the grid cell areas of area_method: latlon if it does not exist (archived runs often lack it). It is made once, from the
    first pixel file, before the workers of the steps read it.

    Args:
        config: dictionary
            Config parameters (area_method, grid_area_file, pixeltracking_outpath, pixeltracking_filebase).
    """
    if config.get("area_method", "fixed") != "latlon" or os.path.isfile(config["grid_area_file"]):
        return
    files = sorted(glob.glob(f"{config['pixeltracking_outpath']}{config['pixeltracking_filebase']}*.nc"))
    if not files:
        sys.exit(f"No pixel files in {config['pixeltracking_outpath']}")
    with Dataset(files[0]) as ds:
        get_pixel_area(config, np.asarray(ds["latitude"][:]).squeeze(), np.asarray(ds["longitude"][:]).squeeze())


def main(argv=None):
    """
    Run the steps of the command line.

    Args:
        argv: list of strings, default=None
            Arguments; None: those of the command line.
    """
    parser = argparse.ArgumentParser(description="Smooth trajectories of a finished tracking run")
    parser.add_argument("config", help="config file of the run")
    parser.add_argument("--output", choices=["rows", "dense", "both"], default=None, help="statistics that get the variables (default: stats_format)")
    parser.add_argument("--statistics", default=None, help="base name of the statistics (default: the final statistics of the config)")
    parser.add_argument("--stats_path", default=None, help="folder of the statistics (default: that of the config)")
    parser.add_argument("--pixel_path", default=None, help="folder of the pixel files (default: that of the config)")
    args = parser.parse_args(argv)
    setup_logging()
    logger = logging.getLogger(__name__)
    # No folder is made: the run is finished
    config = load_config(args.config, make_dirs=False)
    if args.stats_path:
        config["stats_outpath"] = args.stats_path.rstrip("/") + "/"
        config["grid_area_file"] = config["stats_outpath"] + "grid_area_from_latlon.nc"
    pixel_path = args.pixel_path.rstrip("/") + "/" if args.pixel_path else None
    config = motion_config(config, args.statistics, pixel_path)
    source, copy = choose_files(config, args.output)

    make_grid_area_file(config)

    # The movements that the file does not have yet are calculated first
    have = statistics_variables(source)
    missing = [prefix for prefix, _ in movement_sets(config) if f"{prefix}movement_distance_x" not in have]
    use_movement = config.get("trajectory_use_movement", True)
    config.update(stats_format="rows" if source.endswith(".rows") else "dense", run_speed=bool(missing) and use_movement, run_trajectory=True,
                  skip_completed_steps=False)
    logger.info(f"{source}: movement to calculate: {missing if config['run_speed'] else 'none'}")

    client = cluster = None
    if config.get("run_parallel", 0) > 0:
        from dask.distributed import Client, LocalCluster
        cluster = LocalCluster(n_workers=config["nprocesses"], threads_per_worker=1)
        client = Client(cluster)
        client.run(setup_logging)
        config["run_parallel"] = 1
    # Statistics of an older version have the speed and the direction, but not the components
    components = add_speed_components(source, config)
    config = motion_steps(config, client, statistics=statistics_filebase(config), sets=missing)
    if client is not None:
        # The statistics are complete: workers that are slow to stop (many on a busy node) must not end the script before the copy below
        try:
            client.close()
            cluster.close()
        except TimeoutError:
            logger.warning("The Dask workers did not stop in time; the statistics are complete")

    # The same variables in the dense file; a dense file that does not exist is made from the row tables
    if copy is not None:
        if os.path.exists(copy):
            names = [v for name in trajectory_masks(config) for v in output_names(name)] + components
            if config["run_speed"]:
                names += [prefix + v for prefix in missing for v in {**movement_attrs(1), **movement_component_attrs()}]
            copy_variables(source, copy, names, config.get("tracks_dimname", "tracks"), config.get("times_dimname", "times"))
        else:
            from pyflextrkr.rowstats import write_dense_netcdf
            write_dense_netcdf(source, copy, block_tracks=4000)
        logger.info(copy)
    logger.info("Done")


if __name__ == "__main__":
    main()
