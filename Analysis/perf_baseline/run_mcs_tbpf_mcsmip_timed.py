"""
Timed copy of ``runscripts/run_mcs_tbpf_mcsmip.py`` of the public PyFLEXTRKR ``main``
(commit 6e51ed6), the run script of the previous (dense statistics) Tb+PF MCS workflow.

The steps, their order, their arguments and the Dask setup are those of the public run
script; the only addition is a wall-clock timer around every step. The times are written
to a ledger (one JSON line per step) so that the baseline of the performance comparison
in ``docs/performance_tbpf.md`` has per-step times like the new workflow's step ledger.
The pyflextrkr code itself is not changed: the job puts the pinned worktree of the
public ``main`` first in PYTHONPATH, and this script records where every pyflextrkr
module was imported from (main process and Dask workers) so that the run can be shown
to have used only that code.

Usage:
    python run_mcs_tbpf_mcsmip_timed.py CONFIG LEDGER [SCHEDULER_FILE]

Args:
    CONFIG: str
        Tracking config (YAML) of the public run script.
    LEDGER: str
        Output JSONL file; one line per step, then one provenance line.
    SCHEDULER_FILE: str, optional
        Dask scheduler file; required when the config has run_parallel: 2.

Output (ledger lines):
    {"kind": "step", "step": name, "start": iso time, "end": iso time, "wall_s": seconds,
     "maxrss_main_gb": peak RSS of this process so far, "job_id", "nnodes", "n_workers"}
    {"kind": "provenance", "pyflextrkr_file", "worktree", "outside_modules_main",
     "outside_modules_workers", ...}
"""
import os
import sys
import json
import time
import socket
import logging
import resource
import datetime
import dask
from dask.distributed import Client, LocalCluster
from pyflextrkr.ft_utilities import load_config, setup_logging
from pyflextrkr.idfeature_driver import idfeature_driver
from pyflextrkr.tracksingle_driver import tracksingle_driver
from pyflextrkr.gettracks import gettracknumbers
from pyflextrkr.trackstats_driver import trackstats_driver
from pyflextrkr.identifymcs import identifymcs_tb
from pyflextrkr.matchtbpf_driver import match_tbpf_tracks
from pyflextrkr.robustmcspf_saag import define_robust_mcs_pf
from pyflextrkr.mapfeature_driver import mapfeature_driver
from pyflextrkr.movement_speed import movement_speed


def write_ledger(ledger, record):
    """
    Append one record to the ledger as a JSON line.

    Args:
        ledger: str
            Path of the JSONL ledger file (created if missing).
        record: dict
            The record; must be JSON serializable.

    Returns:
        None.
    """
    # Append and flush at once, so a job that is killed later keeps its finished steps
    with open(ledger, "a") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def count_workers(client):
    """
    Number of Dask workers connected to the client.

    Args:
        client: dask.distributed.Client or None
            The client of the run; None for a serial run.

    Returns:
        n_workers: int
            Connected workers (0 for a serial run).
    """
    if client is None:
        return 0
    return len(client.scheduler_info().get("workers", {}))


def timed(step, func, ledger, client, *args, **kwargs):
    """
    Run one step and write its wall time to the ledger.

    Args:
        step: str
            Step name of the ledger (idfeature, tracksingle, ...).
        func: callable
            The step function of the public run script.
        ledger: str
            Path of the JSONL ledger.
        client: dask.distributed.Client or None
            Client of the run (only to count the workers).
        *args, **kwargs:
            Passed to func unchanged.

    Returns:
        result: the return value of func.
    """
    # Times on the wall clock (for the timeline) and on a monotonic clock (for the duration)
    start = datetime.datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    wall_s = time.perf_counter() - t0
    end = datetime.datetime.now().isoformat(timespec="seconds")

    # Peak memory of this (main) process so far: ru_maxrss is in kB on Linux
    maxrss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    # One ledger line per step, with the job context
    write_ledger(ledger, {
        "kind": "step", "step": step, "start": start, "end": end, "wall_s": round(wall_s, 2),
        "maxrss_main_gb": round(maxrss_gb, 2),
        "job_id": os.environ.get("SLURM_JOB_ID"), "nnodes": os.environ.get("SLURM_NNODES"),
        "n_workers": count_workers(client), "host": socket.gethostname(),
    })
    logging.getLogger(__name__).info(f"[timed] {step}: {wall_s / 60:.2f} min")
    return result


def outside_modules(worktree):
    """
    pyflextrkr modules of this process that were not imported from the given worktree.

    The conda environment has an editable install of the development repository; a module
    that the pinned worktree lacks would silently come from there. An empty list shows that
    only the pinned code ran.

    Args:
        worktree: str
            Root folder of the pinned checkout (the folder holding ``pyflextrkr/``).

    Returns:
        outside: list of str
            "module_name: file" for every pyflextrkr module whose file is outside worktree.
    """
    # Loop over the loaded modules and keep the pyflextrkr ones with a file elsewhere
    outside = []
    for name, mod in list(sys.modules.items()):
        if not (name == "pyflextrkr" or name.startswith("pyflextrkr.")):
            continue
        path = getattr(mod, "__file__", None) or ""
        # A module file outside the pinned tree came from another checkout
        if not os.path.realpath(path).startswith(os.path.realpath(worktree) + os.sep):
            outside.append(f"{name}: {path}")
    return outside


if __name__ == '__main__':
    # ------------------------------------------------------------------------------------------
    # Arguments, logging and config (as in the public run script; the ledger path is added)
    # ------------------------------------------------------------------------------------------
    setup_logging()
    logger = logging.getLogger(__name__)
    config_file = sys.argv[1]
    ledger = sys.argv[2]
    config = load_config(config_file)
    import pyflextrkr
    worktree = os.path.dirname(os.path.dirname(os.path.abspath(pyflextrkr.__file__)))
    logger.info(f"pyflextrkr imported from {pyflextrkr.__file__}")

    # Basenames of the statistics files (public run script)
    trackstats_filebase = config['trackstats_filebase']
    mcstbstats_filebase = config['mcstbstats_filebase']
    mcsrobust_filebase = config['mcsrobust_filebase']

    # ------------------------------------------------------------------------------------------
    # Dask setup (unchanged from the public run script)
    # ------------------------------------------------------------------------------------------
    client = None
    run_parallel = config.get('run_parallel', 0)
    t_setup = time.perf_counter()
    if run_parallel == 1:
        # Local cluster on this node
        dask_tmp_dir = config.get("dask_tmp_dir", "./")
        dask.config.set({'temporary-directory': dask_tmp_dir})
        cluster = LocalCluster(n_workers=config['nprocesses'], threads_per_worker=1)
        client = Client(cluster)
        client.run(setup_logging)
        client.wait_for_workers(config["nprocesses"], timeout=60)
    elif run_parallel == 2:
        # Scheduler and workers started by the Slurm script
        scheduler_file = sys.argv[3]
        timeout = config.get("timeout", 600)
        try:
            client = Client(scheduler_file=scheduler_file, timeout=timeout)
            client.run(setup_logging)
        except Exception as e:
            logger.error(f"Failed to connect to Dask scheduler: {e}")
            sys.exit(1)
    logger.info(f"Workers connected: {count_workers(client)}")
    write_ledger(ledger, {
        "kind": "setup", "wall_s": round(time.perf_counter() - t_setup, 2),
        "start": datetime.datetime.now().isoformat(timespec="seconds"),
        "job_id": os.environ.get("SLURM_JOB_ID"), "nnodes": os.environ.get("SLURM_NNODES"),
        "n_workers": count_workers(client), "run_parallel": run_parallel, "config": config_file,
    })

    # ------------------------------------------------------------------------------------------
    # The steps of the public run script, each with its timer
    # ------------------------------------------------------------------------------------------
    # Step 1: identify features
    if config.get('run_idfeature', False):
        timed("idfeature", idfeature_driver, ledger, client, config)
    # Step 2: link features in time-adjacent files
    if config.get('run_tracksingle', False):
        timed("tracksingle", tracksingle_driver, ledger, client, config)
    # Step 3: track numbers through the whole period
    if config.get('run_gettracks', False):
        timed("gettracks", gettracknumbers, ledger, client, config)
    # Step 4: track statistics
    if config.get('run_trackstats', False):
        timed("trackstats", trackstats_driver, ledger, client, config)
    # Step 5: MCS from the Tb criteria
    if config.get('run_identifymcs', False):
        timed("identifymcs", identifymcs_tb, ledger, client, config)
    # Step 6: PF statistics of the MCS
    if config.get('run_matchpf', False):
        timed("matchpf", match_tbpf_tracks, ledger, client, config)
    # Step 7: robust MCS
    if config.get('run_robustmcs', False):
        timed("robustmcs", define_robust_mcs_pf, ledger, client, config)
    # Step 8: map the robust MCS track numbers to the pixel files (the public default)
    if config.get('run_mapfeature', False):
        timed("mapfeature", mapfeature_driver, ledger, client, config,
              trackstats_filebase=mcsrobust_filebase)
    # Step 9: movement speed
    if config.get('run_speed', False):
        timed("speed", movement_speed, ledger, client, config)

    # ------------------------------------------------------------------------------------------
    # Provenance: where every pyflextrkr module came from, on this process and on the workers
    # ------------------------------------------------------------------------------------------
    outside_workers = {}
    if client is not None:
        # One list per worker; keep only the workers that have modules from elsewhere
        per_worker = client.run(outside_modules, worktree)
        outside_workers = {w: mods for w, mods in per_worker.items() if mods}
    write_ledger(ledger, {
        "kind": "provenance", "pyflextrkr_file": pyflextrkr.__file__, "worktree": worktree,
        "outside_modules_main": outside_modules(worktree),
        "outside_modules_workers": outside_workers,
        "end": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    # ------------------------------------------------------------------------------------------
    # Shut down (as in the public run script)
    # ------------------------------------------------------------------------------------------
    if run_parallel >= 1:
        logger.info("Shutting down Dask client...")
        client.close()
        logger.info("Dask client shutdown complete.")
