"""
Add smooth trajectories that stay close to the feature masks to the final statistics of a finished tracking run (docs/trajectory.md).

The statistics file (or .rows folder) of the config file is replaced by one with the new variables. The dense netCDF file next to a .rows
folder is made again with --dense.

Usage:
    python run_trajectory.py config.yml            # Dask LocalCluster with nprocesses workers (serial with run_parallel: 0)
    python run_trajectory.py config.yml --dense

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import logging

from pyflextrkr.ft_utilities import load_config, setup_logging
from pyflextrkr.step_outputs import run_step, rows_mode
from pyflextrkr.trajectory import trajectory_driver


def main():
    """
    Run the trajectory step (and with --dense the dense_netcdf step) of the config file on the command line.
    """
    parser = argparse.ArgumentParser(description="Smooth trajectories of a finished tracking run")
    parser.add_argument("config", help="config file of the run")
    parser.add_argument("--dense", action="store_true", help="also write the dense netCDF file (stats_format: rows)")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    # A finished run: only these steps, always run
    config.update(run_trajectory=True, run_dense_netcdf=args.dense and rows_mode(config), skip_completed_steps=False)
    client = None
    if config["run_parallel"] > 0:
        from dask.distributed import Client, LocalCluster
        client = Client(LocalCluster(n_workers=config["nprocesses"], threads_per_worker=1))
        client.run(setup_logging)
    state = {"stale": True, "empty": False}
    run_step("trajectory", config, state, trajectory_driver, client)
    if config["run_dense_netcdf"]:
        from pyflextrkr.dense_netcdf_driver import dense_netcdf_driver
        run_step("dense_netcdf", config, state, dense_netcdf_driver, client)
    if client is not None:
        client.close()
    logging.getLogger(__name__).info("Done")


if __name__ == "__main__":
    main()
