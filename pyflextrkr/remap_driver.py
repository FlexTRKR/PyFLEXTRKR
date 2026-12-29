"""
Remap model output to the regular lat-lon grid that is tracked (step `remap` of run_mcs_tbpf_unified.py, flag run_remap).

Cubed-sphere output of E3SM / SCREAM (one `ncol` dimension) and output on any other grid that has a SCRIP file is remapped with ncremap (NCO, with
ESMF weights), one conservative map by default because OLR and precipitation are fluxes, and written as the input files of the tracking:

  1. find_times       every input file is opened, the time coordinate (not the name of the file) says which hours it has; every hour of the
                      period must be there once and no file may be truncated, otherwise the step stops with the list before any work is done
  2. ensure_maps      the weights <map_dir>/map_<source>_to_<destination>_<method>.nc are used if they exist, made if not
  3. process_task     one task per input file (one process): [ncks: the hours and variables that are needed] [ncap2: sums such as PRECC+PRECL]
                      ncremap per method, then the fields are packed and written as hourly files (or output_hours per file)
  4. remap_report.json in the tracking folder: the files, the time of every sub-step, the sizes and the ranges of the values

An output file appears under its name only when it is complete, and an output file that exists is not made again, so a job that ran out of time
is continued by submitting it again. The names of the output files are made of the keys that idfeature reads (clouddata_path,
clouddata_subdir_format, databasename, time_format).

The `remap` block of the config (docs/tbpf_mcs_workflow.md):

  input_path       folder of the model output
  input_pattern    file name pattern: shell wildcards, and strftime fields (%Y %m %d) that limit the files that are opened to those near the period
  src_grid_file    SCRIP file of the source grid; null: NCO infers the grid from the first input file (lat-lon grids; needs src_name)
  dst_grid_file    the grid to make: a netCDF file with 1-D lat and lon (a SCRIP file is made from it in map_dir), or a regular SCRIP file
  map_dir          folder of the weights
  src_name, dst_name   names of the grids in the name of the map (default: the names of the grid files)
  default_method   conserve (default), bilinear, neareststod, nco_con, ... : an algorithm of ncremap -a
  variables        list of {out, expr, scale_factor, add_offset, method, units, long_name, mask_all_zero}; expr: a variable or a sum A+B
  output_hours     hours per output file (default 1; a divisor of 24)
  pack             int32 (default), int16 or float32
  deflate          compression level, 0 to 9 (default 1)
  workers          processes; auto (default): from the cores and the memory of the node
  threads          threads of one ncremap (default 1)
  tmp_dir          folder of the temporary files; null (default): _tmp_remap in clouddata_path
  time_name        time variable of the input (default time)
  weight_options   options of ESMF_RegridWeightGen (default DEFAULT_WEIGHT_OPTIONS; add --src_regional for a source that is not global)
  weight_command_prefix   e.g. 'srun --overlap -N1 -n 64 -c 2 --cpu-bind=cores': ESMF in parallel (default none). Needed for very large grids: the serial
                   ESMF_RegridWeightGen ends with a segmentation fault for ne1024pg2 (25 million cells)
  weight_env_script       shell script that is sourced before the weights are made, e.g. the load script of E3SM-unified: its ncremap and ESMF are then used (the
                   ones in nco_bin have no MPI). A non-zero exit status of the script stops the step (RuntimeError with the end of its output), so
                   that the weights are not made with other programs than intended; a script whose last command may fail harmlessly (e.g. a
                   `module load` that warns) should end with `true` or `return 0`
  nco_bin          folder of ncremap, ncks, ncap2 and ESMF_RegridWeightGen (default: the environment variable PYFLEXTRKR_NCO_BIN if set,
                   then PATH)

Only the weights (a job of its own in a campaign, so that the jobs of the months do not all make them):

    python -m pyflextrkr.remap_driver make-weights config.yml

Only the check of the input files of the period of a config (every time once, no file truncated or with holes; check_input, which the campaign
generator runs for every job that remaps before it submits):

    python -m pyflextrkr.remap_driver check-input config.yml

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import calendar as pycalendar
import concurrent.futures as cf
import datetime as dt
import glob
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cftime
import numpy as np
from netCDF4 import Dataset

# Folder of the NCO and ESMF programs when the remap block has no nco_bin: the environment variable PYFLEXTRKR_NCO_BIN, or None (PATH is used).
# A site sets it in the config (nco_bin) or in the environment, e.g. the E3SM-unified folder on NERSC Perlmutter.
NCO_BIN_ENV = "PYFLEXTRKR_NCO_BIN"
DEFAULT_NCO_BIN = os.environ.get(NCO_BIN_ENV) or None
# Options of ESMF_RegridWeightGen: they replace the defaults of ncremap (--no_log --ignore_unmapped); the tracking grid is not the whole sphere
DEFAULT_WEIGHT_OPTIONS = "--no_log --ignore_unmapped --dst_regional --netcdf4"
# Types of the stored fields and their fill values; the integers use the symmetric range
PACK_TYPES = {"int32": np.int32, "int16": np.int16, "float32": np.float32}
FILL_VALUES = {"int32": np.int32(-2147483648), "int16": np.int16(-32768), "float32": np.float32(1.0e20)}
# A remapped value above this is missing, whatever the fill value of the source is
MISSING_LIMIT = 1.0e19
# Hours that one ncremap call takes at most (it holds all the hours of a variable in memory)
MAX_TASK_TIMES = 24
# One thread per process in the native libraries, no HDF5 file locks
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HDF5_USE_FILE_LOCKING": "FALSE"}
# Calendars whose dates are dates of the Gregorian calendar (the times of the pipeline are)
NOLEAP_CALENDARS = ("noleap", "365_day")
GREGORIAN_CALENDARS = ("standard", "gregorian", "proleptic_gregorian")
BLOCK_KEYS = ("input_path", "input_pattern", "src_grid_file", "dst_grid_file", "map_dir", "src_name", "dst_name", "default_method", "variables",
              "output_hours", "pack", "deflate", "workers", "threads", "tmp_dir", "time_name", "weight_options", "weight_command_prefix",
              "weight_env_script", "nco_bin")
VARIABLE_KEYS = ("out", "expr", "scale_factor", "add_offset", "method", "units", "long_name", "mask_all_zero")


########################################################################################################################
# Settings
########################################################################################################################
def grid_name(path):
    """
    Name of a grid in the name of a map: the name of its file without the extension and without 'scrip'.

    Args:
        path: string
            Grid file.

    Returns:
        name: string
            e.g. 'ne1024pg2_20221011' for ne1024pg2_scrip_20221011.nc.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_?scrip_?", "_", stem, flags=re.IGNORECASE).strip("_")


def remap_settings(config):
    """
    Check the `remap` block of a config and fill in its defaults. Nothing on disk is read.

    Args:
        config: dictionary
            Config with the key remap (the raw YAML mapping is enough).

    Returns:
        settings: dictionary
            The keys of the block (module docstring) with the defaults; variables is a list of dictionaries with all VARIABLE_KEYS and
            `sources` (the source variables of expr).

    Raises:
        ValueError: a key is missing, unknown or has a value that cannot be used.
    """
    block = config.get("remap")
    if not isinstance(block, dict):
        raise ValueError("run_remap needs the config block `remap` (see pyflextrkr/remap_driver.py)")
    unknown = sorted(set(block) - set(BLOCK_KEYS))
    if unknown:
        raise ValueError(f"remap: unknown key(s) {', '.join(unknown)}; the keys are {', '.join(BLOCK_KEYS)}")
    missing = [k for k in ("input_path", "input_pattern", "dst_grid_file", "map_dir", "variables") if not block.get(k)]
    if missing:
        raise ValueError(f"remap: missing key(s) {', '.join(missing)}")
    s = {"src_grid_file": None, "default_method": "conserve", "output_hours": 1, "pack": "int32", "deflate": 1, "workers": "auto", "threads": 1,
         "tmp_dir": None, "time_name": "time", "weight_options": DEFAULT_WEIGHT_OPTIONS, "weight_command_prefix": "",
         "weight_env_script": None, "nco_bin": os.environ.get(NCO_BIN_ENV) or None}
    s.update({k: v for k, v in block.items() if v is not None})
    if s["pack"] not in PACK_TYPES:
        raise ValueError(f"remap: pack must be one of {', '.join(PACK_TYPES)}, not {s['pack']!r}")
    if isinstance(s["output_hours"], bool) or s["output_hours"] not in (1, 2, 3, 4, 6, 8, 12, 24):
        raise ValueError(f"remap: output_hours must be a divisor of 24, not {s['output_hours']!r}")
    if s["workers"] != "auto" and (isinstance(s["workers"], bool) or not isinstance(s["workers"], int) or s["workers"] < 1):
        raise ValueError(f"remap: workers must be 'auto' or a number of processes, not {s['workers']!r}")
    # The names of the grids: they identify the map, so a source without a grid file needs one
    if not s["src_grid_file"] and not s.get("src_name"):
        raise ValueError("remap: without src_grid_file the key src_name is needed (it is part of the name of the weights file)")
    s["src_name"] = s.get("src_name") or grid_name(s["src_grid_file"])
    s["dst_name"] = s.get("dst_name") or grid_name(s["dst_grid_file"])
    # The variables
    variables, names = [], set()
    for v in s["variables"]:
        extra = sorted(set(v) - set(VARIABLE_KEYS))
        if extra or not v.get("out"):
            raise ValueError(f"remap: variable {v}: " + (f"unknown key(s) {', '.join(extra)}" if extra else "the key out is missing"))
        expr = str(v.get("expr") or v["out"]).replace(" ", "")
        if not re.fullmatch(r"[A-Za-z_]\w*(\+[A-Za-z_]\w*)*", expr):
            raise ValueError(f"remap: expr {expr!r} of {v['out']} must be a variable or a sum of variables (A+B)")
        if v["out"] in names:
            raise ValueError(f"remap: the output variable {v['out']} is defined twice")
        names.add(v["out"])
        scale = v.get("scale_factor")
        if s["pack"] != "float32" and not (scale is not None and float(scale) > 0):
            raise ValueError(f"remap: {v['out']} needs a positive scale_factor for pack: {s['pack']}")
        variables.append({"out": v["out"], "expr": expr, "sources": expr.split("+"), "scale_factor": float(scale) if scale else None,
                          "add_offset": float(v.get("add_offset") or 0.0), "method": v.get("method") or s["default_method"],
                          "units": v.get("units"), "long_name": v.get("long_name"), "mask_all_zero": bool(v.get("mask_all_zero", False))})
    s["variables"] = variables
    return s


def map_path(settings, method):
    """
    Path of the weights file of a method: <map_dir>/map_<source>_to_<destination>_<method>.nc

    Args:
        settings: dictionary
            Settings of the remap block (remap_settings).
        method: string
            Regridding method (e.g. "conserve", "bilinear").

    Returns:
        path: string
    """
    return os.path.join(settings["map_dir"], f"map_{settings['src_name']}_to_{settings['dst_name']}_{method}.nc")


def map_paths(settings):
    """
    The weights files that the variables need.

    Args:
        settings: dictionary
            Settings of the remap step.

    Returns:
        maps: dictionary
            {method: path}, in the order of the variables.
    """
    return {v["method"]: map_path(settings, v["method"]) for v in settings["variables"]}


def settings_signature(settings):
    """
    The settings that decide the values of the output files, as a string. It is an attribute of every output file, so that files of
    other settings are not taken for outputs of this run.

    Returns:
        signature: string
            JSON text.
    """
    keys = ("out", "expr", "scale_factor", "add_offset", "method", "units", "long_name", "mask_all_zero")
    return json.dumps({"variables": [{k: v[k] for k in keys} for v in settings["variables"]], "pack": settings["pack"],
                       "output_hours": settings["output_hours"],
                       "maps": sorted(os.path.basename(p) for p in map_paths(settings).values())}, sort_keys=True)


########################################################################################################################
# Programs and node
########################################################################################################################
def run_tool(settings, name, args, env=None, cwd=None, prefix=()):
    """
    Run a program of NCO.

    stdin is closed (ncremap waits for the end of a piped stdin) and the folder of the program is the first of PATH (ncremap is a
    script that calls the other programs by name).

    Args:
        settings: dictionary
            Output of remap_settings (nco_bin).
        name: string
            Program name.
        args: list of strings
            Arguments.
        env: dictionary (default: None)
            More environment variables.
        cwd: string (default: None)
            Working directory.
        prefix: sequence of strings (default: ())
            Words in front of the command.

    Returns:
        output: string
            Standard output.

    Raises:
        FileNotFoundError: the program is not there.
        RuntimeError: the program failed (with the end of its messages).
    """
    # The program in nco_bin if that folder is set and has it, otherwise the one on PATH
    nco_bin = settings.get("nco_bin")
    program = os.path.join(nco_bin, name) if nco_bin else None
    if program is None or not os.path.exists(program):
        program = shutil.which(name)
    if not program:
        where = f"in {nco_bin} or " if nco_bin else ""
        raise FileNotFoundError(f"{name} is not {where}on PATH: set nco_bin in the remap block, or the environment variable {NCO_BIN_ENV}")
    full_env = {**os.environ, **THREAD_ENV, **(env or {})}
    full_env["PATH"] = os.path.dirname(program) + os.pathsep + full_env.get("PATH", "")
    proc = subprocess.run([*prefix, program, *map(str, args)], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=full_env, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {proc.returncode}: {(proc.stderr + proc.stdout).strip()[-1500:]}")
    return proc.stdout


def node_resources():
    """
    Physical cores and memory that this process can use.

    Returns:
        cores, memory_gb: int, float
    """
    logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    # Threads per core: the number of siblings of CPU 0 ('0,128', '0-1'; one of them: no hyperthreads)
    siblings = 1
    try:
        with open("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list") as f:
            siblings = sum(int(p.split("-")[-1]) - int(p.split("-")[0]) + 1 for p in f.read().strip().split(","))
    except (OSError, ValueError):
        pass
    memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return max(logical // siblings, 1), memory_gb


def memory_per_task_gb(settings, n_source, n_times):
    """
    Estimated peak memory of a task [GB].

    ncremap holds the weights (24 bytes each) and all the hours of one variable in double precision (measured for ne1024pg2 to 0.1 degree, 24 hours: 6.2 GB,
    this formula: 6.0 GB); the process that packs and writes the fields holds all the variables and a working copy (16 bytes per cell and hour).

    Args:
        settings: dictionary
            Output of remap_settings.
        n_source: int
            Cells of the source grid.
        n_times: int
            Hours of the task.

    Returns:
        gb: float
            At least 1.
    """
    n_weights, n_out = 0, 0
    # Loop over the maps: the largest one
    for path in map_paths(settings).values():
        with Dataset(path) as ds:
            n_weights, n_out = max(n_weights, len(ds.dimensions["n_s"])), max(n_out, len(ds.dimensions["n_b"]))
    return max(1.0, (24.0 * n_weights + 8.0 * n_source * n_times + 16.0 * n_out * n_times * len(settings["variables"])) / 1e9)


def pick_workers(settings, n_tasks, gb_per_task):
    """
    Number of processes: the key workers, or (auto) as many as the cores and 80 % of the memory allow, never more than the tasks.

    Args:
        settings: dictionary
            Settings of the remap block (remap_settings).
        n_tasks: int
            Number of tasks.
        gb_per_task: float
            Memory of one task [GB].

    Returns:
        workers: int, at least 1
    """
    if settings["workers"] != "auto":
        return max(1, min(settings["workers"], n_tasks))
    cores, memory_gb = node_resources()
    return max(1, min(n_tasks, cores // max(int(settings["threads"]), 1), int(0.8 * memory_gb / gb_per_task)))


def make_pool(workers):
    """
    Process pool whose processes are forks of a clean server process (cheap to start on a shared file system, no threads to inherit).

    Args:
        workers: int
            Number of processes.

    Returns:
        pool: concurrent.futures.ProcessPoolExecutor
    """
    context = mp.get_context("forkserver")
    context.set_forkserver_preload(["pyflextrkr.remap_driver", "numpy", "netCDF4", "cftime"])
    os.environ.update({k: v for k, v in THREAD_ENV.items() if k == "HDF5_USE_FILE_LOCKING"})
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=context)


########################################################################################################################
# Grids and weights
########################################################################################################################
def axis_edges(centres, limit=None):
    """
    Cell edges (n + 1) of an axis: the midpoints, half a cell more at both ends.

    Args:
        centres: np.array
            Cell centres, monotonic.
        limit: float (default: None)
            Cut the edges to -limit .. limit (90 for latitudes: a grid with centres at the poles).

    Returns:
        edges: np.array
    """
    mid = 0.5 * (centres[1:] + centres[:-1])
    edges = np.concatenate([[1.5 * centres[0] - 0.5 * centres[1]], mid, [1.5 * centres[-1] - 0.5 * centres[-2]]])
    return edges if limit is None else np.clip(edges, -limit, limit)


def read_destination(path):
    """
    Axes of the destination grid.

    Args:
        path: string
            A netCDF file with 1-D lat and lon (or latitude and longitude), or a SCRIP file of a regular lat-lon grid.

    Returns:
        lat, lon, is_scrip: np.array, np.array, bool
            The cell centres [degrees] (float64) and whether the file is a SCRIP file.

    Raises:
        ValueError: the file has no regular lat-lon grid.
    """
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        if "grid_dims" in ds.variables:
            dims = [int(x) for x in ds["grid_dims"][:]]
            if len(dims) != 2:
                raise ValueError(f"{path}: the destination must be a lat-lon grid (grid_dims of two values), not {dims}")
            lat2d = ds["grid_center_lat"][:].astype(np.float64).reshape(dims[1], dims[0])
            lon2d = ds["grid_center_lon"][:].astype(np.float64).reshape(dims[1], dims[0])
            if "rad" in getattr(ds["grid_center_lat"], "units", "degrees").lower():
                lat2d, lon2d = np.degrees(lat2d), np.degrees(lon2d)
            if np.ptp(lat2d, axis=1).max() > 1e-6 or np.ptp(lon2d, axis=0).max() > 1e-6:
                raise ValueError(f"{path}: the destination grid is not a regular lat-lon grid")
            return lat2d[:, 0], lon2d[0, :], True
        # The first names that the file has
        axes = []
        for names in (("lat", "latitude"), ("lon", "longitude")):
            name = next((n for n in names if n in ds.variables), None)
            if name is None or ds[name].ndim != 1 or ds[name].size < 2:
                raise ValueError(f"{path}: the destination grid needs a 1-D variable {' or '.join(names)}, or a SCRIP file")
            axes.append(ds[name][:].astype(np.float64))
        return axes[0], axes[1], False


def write_scrip(path, lat, lon, title):
    """
    Write the SCRIP file of a regular lat-lon grid (cell index = ilat * nlon + ilon, corners counter-clockwise from the lower left).

    Args:
        path: string
            Output file; it appears only when it is complete.
        lat, lon: np.array
            Cell centres [degrees].
        title: string
            Attribute title.
    """
    n, late, lone = lat.size * lon.size, axis_edges(lat, 90.0), axis_edges(lon)
    grid = lambda a, b: np.meshgrid(a, b, indexing="ij")
    # Lower / upper edge of every cell, whatever the order of the axes
    south, north = np.minimum(late[:-1], late[1:]), np.maximum(late[:-1], late[1:])
    west, east = np.minimum(lone[:-1], lone[1:]), np.maximum(lone[:-1], lone[1:])
    centre_lat, centre_lon = grid(lat, lon)
    corners = [grid(y, x) for y, x in ((south, west), (south, east), (north, east), (north, west))]
    part = f"{path}.{os.getpid()}.part"
    try:
        with Dataset(part, "w", format="NETCDF3_64BIT_OFFSET") as ds:
            ds.title = title
            ds.createDimension("grid_size", n)
            ds.createDimension("grid_corners", 4)
            ds.createDimension("grid_rank", 2)
            ds.createVariable("grid_dims", "i4", ("grid_rank",))[:] = [lon.size, lat.size]
            ds.createVariable("grid_imask", "i4", ("grid_size",))[:] = np.ones(n, dtype=np.int32)
            # The centres and the corners, in degrees
            for name, values, dims in (("grid_center_lat", centre_lat.reshape(n), ("grid_size",)),
                                       ("grid_center_lon", centre_lon.reshape(n), ("grid_size",)),
                                       ("grid_corner_lat", np.stack([c[0].reshape(n) for c in corners], -1), ("grid_size", "grid_corners")),
                                       ("grid_corner_lon", np.stack([c[1].reshape(n) for c in corners], -1), ("grid_size", "grid_corners"))):
                var = ds.createVariable(name, "f8", dims)
                var.units = "degrees"
                var[:] = values
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def destination_scrip(settings, work_dir):
    """
    The SCRIP file of the destination grid: dst_grid_file if it is one, otherwise a file made from its axes in work_dir.

    Args:
        settings: dictionary
            Settings of the remap block (remap_settings).
        work_dir: string
            Folder for the SCRIP file that is made.

    Returns:
        path: string
    """
    lat, lon, is_scrip = read_destination(settings["dst_grid_file"])
    if is_scrip:
        return os.path.abspath(settings["dst_grid_file"])
    path = os.path.join(work_dir, f"SCRIP_{settings['dst_name']}.nc")
    write_scrip(path, lat, lon, f"SCRIP file of the grid in {settings['dst_grid_file']} (pyflextrkr/remap_driver.py)")
    return path


def source_scrip(settings, sample_file, work_dir):
    """
    The SCRIP file of the source grid: src_grid_file, or the grid that NCO infers from the coordinates of an input file.

    Args:
        settings: dictionary
            Output of remap_settings.
        sample_file: string or None
            An input file (only used without src_grid_file).
        work_dir: string
            Folder for the inferred file.

    Returns:
        path: string
    """
    if settings["src_grid_file"]:
        return os.path.abspath(settings["src_grid_file"])
    path = os.path.join(work_dir, f"SCRIP_{settings['src_name']}.nc")
    first = settings["variables"][0]["sources"][0]
    run_tool(settings, "ncks", ["-O", "-h", "-v", first, "-d", f"{settings['time_name']},0", "--rgr", "infer", "--rgr", f"scrip={path}", sample_file,
                                os.path.join(work_dir, "infer_out.nc")], cwd=work_dir)
    return path


def check_map(path, shape, n_source, full=False):
    """
    Check that a weights file belongs to the two grids and, for a new one, that the weights are good.

    Args:
        path: string
            Weights file.
        shape: tuple of int
            (nlat, nlon) of the destination grid.
        n_source: int
            Cells of the source grid.
        full: bool (default: False)
            Also read the weights: their sum for every destination cell must be the covered fraction of the cell.

    Returns:
        info: dictionary
            The numbers of cells and weights; with full also the largest deviation of the sums and the numbers of cells that the source
            does not cover or covers partly.

    Raises:
        ValueError: the file does not fit.
    """
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        n_a, n_b, n_s = (len(ds.dimensions[d]) for d in ("n_a", "n_b", "n_s"))
        dims = [int(x) for x in ds["dst_grid_dims"][:]]
        if dims != [shape[1], shape[0]] or n_a != n_source:
            raise ValueError(f"{path} maps {n_a} cells to {dims} (nlon, nlat); this run needs {n_source} cells to {[shape[1], shape[0]]}. "
                             "Give the grids other names (src_name, dst_name) or remove the file")
        info = {"n_a": n_a, "n_b": n_b, "n_s": n_s}
        if not full:
            return info
        # The sum of the weights of every destination cell
        total = np.bincount(ds["row"][:].astype(np.int64) - 1, weights=ds["S"][:], minlength=n_b)
        frac = ds["frac_b"][:] if "frac_b" in ds.variables else np.where(total > 0, 1.0, 0.0)
    # Bilinear and nearest maps have no covered fraction: their sums are 1 where there is a source
    covered = total > 0
    target = np.where(frac > 0, frac, 1.0)
    info.update(max_sum_error=float(np.abs(total - target)[covered].max()) if covered.any() else None, n_not_covered=int((~covered).sum()),
                n_partly_covered=int((covered & (target < 0.999)).sum()))
    if not covered.any() or info["max_sum_error"] > 1e-4:
        raise ValueError(f"{path}: the weights are wrong ({info})")
    return info


def make_map(settings, method, sample_file, n_source):
    """
    Make the weights file of a method with ncremap (ESMF_RegridWeightGen for the ESMF algorithms).

    Args:
        settings: dictionary
            Output of remap_settings.
        method: string
            Algorithm of ncremap -a.
        sample_file: string or None
            An input file (a source without SCRIP file).
        n_source: int
            Cells of the source grid (check of the result).

    Returns:
        info: dictionary
            path, seconds and the output of check_map.
    """
    logger = logging.getLogger(__name__)
    path = map_path(settings, method)
    os.makedirs(settings["map_dir"], exist_ok=True)
    start = time.time()
    lat, lon, _ = read_destination(settings["dst_grid_file"])
    logger.info(f"Making the weights {path}")
    # A folder of its own: ESMF writes log files into the working directory
    with tempfile.TemporaryDirectory(dir=settings["map_dir"], prefix=".weights_") as work_dir:
        src, dst = source_scrip(settings, sample_file, work_dir), destination_scrip(settings, work_dir)
        part = os.path.join(work_dir, "map.nc")
        args = ["--no_stdin", "-a", method, "-s", src, "-g", dst, "-m", part, "--devnull=No"]
        # The options are those of ESMF_RegridWeightGen; the NCO algorithms have none
        if settings["weight_options"] and not method.startswith("nco"):
            args += ["-W", settings["weight_options"]]
        if settings["weight_command_prefix"]:
            args += ["--mpi_pfx=" + settings["weight_command_prefix"]]
        if settings["weight_env_script"]:
            # The programs of the environment script (MPI builds). srun takes the CPU binding of the step it is started in: remove it, or all the MPI
            # tasks share the cores of that step. A failing script (non-zero status) stops here rather than going on with the programs on PATH
            script = 'unset ${!SLURM_CPU_BIND@}; source "$0" > /dev/null || exit 1; export MPICH_GPU_SUPPORT_ENABLED=0; exec ncremap "$@"'
            proc = subprocess.run(["bash", "-c", script, settings["weight_env_script"], *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  env={**os.environ, "TMPDIR": work_dir, "HDF5_USE_FILE_LOCKING": "FALSE"}, cwd=work_dir)
            if proc.returncode != 0 or not os.path.exists(part):
                raise RuntimeError(f"ncremap (with {settings['weight_env_script']}) failed with exit code {proc.returncode}: {(proc.stderr + proc.stdout).strip()[-1500:]}")
        else:
            run_tool(settings, "ncremap", args, env={"TMPDIR": work_dir}, cwd=work_dir)
        info = check_map(part, (lat.size, lon.size), n_source, full=True)
        os.replace(part, path)
    info.update(path=path, seconds=round(time.time() - start, 1))
    logger.info(f"Weights made: {info}")
    return info


def source_size(settings, sample_file):
    """
    Number of cells of the source grid: the size of the dimensions of the first variable after time.

    Args:
        settings: dictionary
            Settings of the remap block (remap_settings).
        sample_file: string
            A raw input file.

    Returns:
        ncells: int
    """
    with Dataset(sample_file) as ds:
        var = ds[settings["variables"][0]["sources"][0]]
        return int(np.prod([n for d, n in zip(var.dimensions, var.shape) if d != settings["time_name"]]))


def ensure_maps(settings, sample_file):
    """
    Make the weights files that do not exist and check those that do.

    Args:
        settings: dictionary
            Output of remap_settings.
        sample_file: string
            An input file.

    Returns:
        made: list of dictionaries
            Output of make_map for the maps that were made.
    """
    n_source = source_size(settings, sample_file)
    lat, lon, _ = read_destination(settings["dst_grid_file"])
    made = []
    # Loop over the methods of the variables
    for method, path in map_paths(settings).items():
        if os.path.exists(path):
            check_map(path, (lat.size, lon.size), n_source)
        else:
            made.append(make_map(settings, method, sample_file, n_source))
    return made


########################################################################################################################
# Times of the input files
########################################################################################################################
def input_files(settings, start_basetime, end_basetime):
    """
    The input files that can have times of the period.

    Args:
        settings: dictionary
            Output of remap_settings (input_path, input_pattern).
        start_basetime, end_basetime: int
            Period [s since 1970].

    Returns:
        files: list of strings
            Sorted. With strftime fields in the pattern: the files of the days of the period, two days more before it and one day more after
            it. The files of some runs have the hours 01:00 to 24:00 of their day, so the first hour of the period is in the file of the day
            before; the days are counted in the Gregorian calendar, and a run with the noleap calendar has no file of 29 February: in a leap
            year its first hour of 1 March is in the file of 28 February, two Gregorian days before. Without: all the files of the pattern.
    """
    pattern = os.path.join(settings["input_path"], settings["input_pattern"])
    if "%" not in pattern:
        return sorted(glob.glob(pattern))
    first, last = (dt.datetime.fromtimestamp(float(t), tz=dt.timezone.utc).date() for t in (start_basetime, end_basetime))
    # Loop over the days, from two days before the period (see above) to one day after it; days of the same month or year give the same pattern
    patterns = {(first + dt.timedelta(days=d)).strftime(pattern) for d in range(-2, (last - first).days + 2)}
    return sorted({f for p in patterns for f in glob.glob(p)})


def scan_file(path, time_name):
    """
    The times of an input file, and whether the file is complete.

    Args:
        path: string
            Input file.
        time_name: string
            Time variable.

    Returns:
        info: dictionary
            path, times (list of int: seconds since 1970 of the date, a date of the Gregorian calendar), calendar, units, and problem ('' or
            why the file cannot be used: not readable, or shorter than its variables, e.g. a copy that has not finished).
    """
    info = {"path": path, "times": [], "calendar": None, "units": None, "problem": ""}
    try:
        with Dataset(path) as ds:
            ds.set_auto_mask(False)
            var = ds[time_name]
            info["units"], info["calendar"] = var.units, getattr(var, "calendar", "standard").lower()
            dates = np.atleast_1d(cftime.num2date(var[:], var.units, info["calendar"], only_use_cftime_datetimes=True))
            # A truncated file of the classic formats opens without an error and its end reads as zeros: compare its size with that of its variables.
            # (A truncated netCDF4 file does not open.)
            if not ds.data_model.startswith("NETCDF4"):
                need = sum(int(np.prod(v.shape, dtype=np.int64)) * v.dtype.itemsize for v in ds.variables.values())
                if os.path.getsize(path) < need:
                    info["problem"] = f"truncated: {os.path.getsize(path)} bytes, its variables have {need}"
    except (OSError, RuntimeError, KeyError, IndexError, AttributeError, ValueError) as err:
        info["problem"] = f"cannot be read: {err}"
        return info
    if info["calendar"] not in NOLEAP_CALENDARS + GREGORIAN_CALENDARS:
        info["problem"] = f"calendar {info['calendar']} is not supported"
        return info
    # Round to a second: times in days have a rounding error
    for d in dates:
        d = d + dt.timedelta(microseconds=500000)
        info["times"].append(pycalendar.timegm((d.year, d.month, d.day, d.hour, d.minute, d.second)))
    return info


def expected_times(start_basetime, end_basetime, step_seconds, phase=0, noleap=False):
    """
    The times that the period must have.

    Args:
        start_basetime, end_basetime: int
            Period [s since 1970], both ends included.
        step_seconds: int
            Time resolution of the tracking.
        phase: int (default: 0)
            Offset of the times from the multiples of step_seconds [s].
        noleap: bool (default: False)
            The data have no 29 February.

    Returns:
        times: list of int
    """
    first = int(start_basetime) + (phase - int(start_basetime)) % step_seconds
    times = range(first, int(end_basetime) + 1, step_seconds)
    if not noleap:
        return list(times)
    return [t for t in times if time.gmtime(t)[1:3] != (2, 29)]


def format_times(times, limit=8):
    """
    Text of a list of times for a message: ranges are not merged, the first `limit` are shown.

    Args:
        times: list of float
            Epoch seconds.
        limit: int (default: 8)
            Number of times shown.

    Returns:
        text: string
    """
    text = ", ".join(time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)) for t in times[:limit])
    return text + (f", ... ({len(times)} in all)" if len(times) > limit else "")


def find_times(infos, start_basetime, end_basetime, step_seconds):
    """
    Where every time of the period is.

    Args:
        infos: list of dictionaries
            Output of scan_file for the input files.
        start_basetime, end_basetime: int
            Period [s since 1970], both ends included.
        step_seconds: int
            Time resolution of the tracking.

    Returns:
        index: list of tuples
            (time, path of the file, index in the file), in time order.

    Raises:
        ValueError: a time is missing or in two files, or a file that has times of the period is truncated; the message has the list.
    """
    where, duplicates, problems = {}, [], []
    # Loop over the files: the place of every time of the period
    for info in infos:
        inside = [(t, i) for i, t in enumerate(info["times"]) if start_basetime <= t <= end_basetime]
        if info["problem"] and (inside or not info["times"]):
            problems.append(f"{info['path']} {info['problem']}")
            continue
        for t, i in inside:
            if t in where:
                duplicates.append(f"{format_times([t])} in {os.path.basename(where[t][0])} and {os.path.basename(info['path'])}")
            else:
                where[t] = (info["path"], i)
    noleap = any(info["calendar"] in NOLEAP_CALENDARS for info in infos)
    # The times of the data can be between the full hours (time means with the time in the middle): the phase is that of the data
    phases = {t % step_seconds for t in where}
    phase = 0 if 0 in phases or not phases else min(phases)
    expected = expected_times(start_basetime, end_basetime, step_seconds, phase, noleap)
    missing = [t for t in expected if t not in where]
    if missing or duplicates or not expected:
        lines = [f"the input does not have every time of {format_times([int(start_basetime)])} to {format_times([int(end_basetime)])} once "
                 f"({len(infos)} input files looked at):"]
        if missing or not expected:
            lines.append(f"  missing: {format_times(missing, 24) if missing else 'the period has no time'}")
        lines += [f"  twice: {d}" for d in duplicates[:10]] + [f"  {p}" for p in problems[:10]]
        raise ValueError("\n".join(lines))
    return [(t, *where[t]) for t in expected]


def check_input(config, start_basetime=None, end_basetime=None, workers=8, min_disk_fraction=0.95):
    """
    Is the model output of a period complete? Every time of the period must be in the input once, no file may be truncated and no file may have
    holes. The check that the campaign generator runs before it submits, and `python -m pyflextrkr.remap_driver check-input config.yml`.

    The step itself (remap_driver) checks the same, without the holes: a file that a parallel copy (e.g. hsi / htar from HPSS) is still writing
    can have its final size while some of its blocks are not written yet, and only the blocks on disk show it. That test is not in the step,
    because a file system that compresses files has fewer blocks than bytes for a complete file too; here it only stops a submission.

    Args:
        config: dictionary
            Config with the block remap and datatimeresolution; the raw YAML mapping is enough when both times are given, otherwise a config of
            ft_utilities.load_config (start_basetime, end_basetime).
        start_basetime, end_basetime: int (default: None = those of the config)
            Period [s since 1970], both ends included.
        workers: int (default: 8)
            Processes that open the files.
        min_disk_fraction: float (default: 0.95)
            A file whose blocks on disk hold less than this fraction of its size has holes.

    Returns:
        n_times, n_files: int
            The times of the period, and the input files that hold them.

    Raises:
        ValueError: no input file, a file with holes, or a time missing or twice or a file truncated (find_times); the message has the list.
    """
    settings = remap_settings(config)
    start = int(config["start_basetime"] if start_basetime is None else start_basetime)
    end = int(config["end_basetime"] if end_basetime is None else end_basetime)
    # The files that can have times of the period
    files = input_files(settings, start, end)
    if not files:
        raise ValueError(f"no input file {os.path.join(settings['input_path'], settings['input_pattern'])} for the period")
    # Files with holes: fewer bytes in the blocks on disk than the size of the file says
    holes = [f for f in files if os.stat(f).st_blocks * 512 < min_disk_fraction * os.path.getsize(f)]
    if holes:
        raise ValueError(f"{len(holes)} of {len(files)} input files are not completely written (holes), e.g. " + ", ".join(holes[:5]))
    # The time coordinate of every file (a process pool), then the place of every time of the period
    with make_pool(max(1, min(workers, len(files)))) as pool:
        infos = list(pool.map(scan_file, files, [settings["time_name"]] * len(files), chunksize=1))
    index = find_times(infos, start, end, int(round(float(config["datatimeresolution"]) * 3600)))
    return len(index), len({e[1] for e in index})


########################################################################################################################
# Output files and tasks
########################################################################################################################
def output_path(config, basetime):
    """
    Name of the output file that starts at a time: the name that idfeature (ft_utilities.subset_files_timerange) reads.

    Args:
        config: dictionary
            Config (clouddata_path, clouddata_subdir_format, databasename, time_format).
        basetime: int
            First time of the file [s since 1970].

    Returns:
        path: string
            <clouddata_path>/[<sub-folder>/]<databasename><time in time_format>.nc
    """
    t = time.gmtime(basetime)
    # The tokens of time_format are those of get_basetime_from_filename
    stamp = config["time_format"]
    for token, code in (("yyyy", "%Y"), ("mo", "%m"), ("dd", "%d"), ("hh", "%H"), ("mm", "%M"), ("ss", "%S")):
        stamp = stamp.replace(token, time.strftime(code, t))
    subdir = config.get("clouddata_subdir_format")
    folder = os.path.join(config["clouddata_path"], time.strftime(subdir, t) if subdir else "")
    return os.path.join(folder, f"{config['databasename']}{stamp}.nc")


def output_blocks(config, index, output_hours):
    """
    The output files and their times: blocks of output_hours of the day, starting at 00:00.

    Args:
        config: dictionary
            Config (output_path).
        index: list of tuples
            Output of find_times.
        output_hours: int
            Hours per file.

    Returns:
        blocks: list of dictionaries
            path, and entries (the tuples of index of this file), in time order.
    """
    blocks = []
    # Loop over the times in order; a new block starts where the block of the day changes
    for entry in index:
        key = entry[0] // (3600 * output_hours)
        # One time per file for data with more than one time per hour would lose times: the key is the time itself with output_hours 1
        key = entry[0] if output_hours == 1 else key
        if not blocks or blocks[-1]["key"] != key:
            blocks.append({"key": key, "path": output_path(config, entry[0]), "entries": []})
        blocks[-1]["entries"].append(entry)
    return blocks


def output_state(path, n_times, signature):
    """
    Is an output file there, and is it one of this run?

    Args:
        path: string
            Output file.
        n_times: int
            Number of times it must have.
        signature: string
            settings_signature of this run.

    Returns:
        state: string
            'missing', 'ok', 'short' (fewer times than now needed) or 'other' (made with other settings, or not a file of this step).
    """
    if not os.path.exists(path):
        return "missing"
    try:
        with Dataset(path) as ds:
            if getattr(ds, "remap_settings", None) != signature:
                return "other"
            return "ok" if len(ds.dimensions["time"]) >= n_times else "short"
    except (OSError, RuntimeError, KeyError):
        return "other"


def make_tasks(blocks, max_times=MAX_TASK_TIMES):
    """
    Group the output files into tasks: consecutive files whose times are in the same input files, at most max_times times.

    Args:
        blocks: list of dictionaries
            The output files to make (output_blocks).
        max_times: int (default: MAX_TASK_TIMES)
            Times of a task; an output file with more is a task of its own.

    Returns:
        tasks: list of lists of blocks
    """
    tasks, previous = [], None
    # Loop over the output files in time order
    for block in blocks:
        files = {e[1] for e in block["entries"]}
        n = len(block["entries"])
        if tasks and files == previous and sum(len(b["entries"]) for b in tasks[-1]) + n <= max_times:
            tasks[-1].append(block)
        else:
            tasks.append([block])
        previous = files
    return tasks


def pack_field(values, variable, pack):
    """
    The array to store for a field.

    Args:
        values: np.array
            The remapped field.
        variable: dictionary
            The variable (out, scale_factor, add_offset).
        pack: string
            'int32', 'int16' or 'float32'.

    Returns:
        stored: np.array
            int: round((value - add_offset) / scale_factor), the fill value where the field is missing; float32: the values.

    Raises:
        OverflowError: a value does not fit the integer type (nothing is clipped).
    """
    bad = ~np.isfinite(values) | (np.abs(values) >= MISSING_LIMIT)
    if pack == "float32":
        stored = values.astype(np.float32)
        stored[bad] = FILL_VALUES[pack]
        return stored
    limit = np.iinfo(PACK_TYPES[pack]).max
    scaled = np.where(bad, 0.0, values).astype(np.float64)
    scaled = np.rint((scaled - variable["add_offset"]) / variable["scale_factor"])
    scaled[bad] = 0.0
    if scaled.size and np.abs(scaled).max() > limit:
        good = values[~bad]
        raise OverflowError(f"{variable['out']}: the values {good.min():.6g} to {good.max():.6g} do not fit {pack} with scale_factor "
                            f"{variable['scale_factor']:g} and add_offset {variable['add_offset']:g}")
    stored = scaled.astype(PACK_TYPES[pack])
    stored[bad] = FILL_VALUES[pack]
    return stored


def prepare_input(settings, entries, work_dir, steps):
    """
    The file that ncremap reads: the input file itself if all its times are needed and no sum has to be made, otherwise an extract.

    Args:
        settings: dictionary
            Output of remap_settings.
        entries: list of tuples
            The times of the task (time, path, index).
        work_dir: string
            Folder of the temporary files.
        steps: dictionary
            Seconds of the sub-steps (extract, sum), added to.

    Returns:
        path: string
    """
    sources = sorted({s for v in settings["variables"] for s in v["sources"]})
    derived = [v for v in settings["variables"] if v["expr"] != v["out"]]
    files = list(dict.fromkeys(e[1] for e in entries))
    with Dataset(files[0]) as ds:
        n_times = len(ds.dimensions[ds[settings["time_name"]].dimensions[0]])
        time_dim = ds[settings["time_name"]].dimensions[0]
    if len(files) == 1 and not derived and n_times == len(entries):
        return files[0]
    # The needed hours and variables of every file
    start, pieces = time.time(), []
    for k, path in enumerate(files):
        idx = [e[2] for e in entries if e[1] == path]
        stride = idx[1] - idx[0] if len(idx) > 1 else 1
        if stride < 1 or any(b - a != stride for a, b in zip(idx, idx[1:])):
            raise ValueError(f"{path}: the times that are needed are not evenly spaced in ascending order in the file")
        pieces.append(os.path.join(work_dir, f"piece{k}.nc"))
        run_tool(settings, "ncks", ["-O", "-h", "-v", ",".join(sources), "-d", f"{time_dim},{idx[0]},{idx[-1]},{stride}", path, pieces[-1]])
    current = pieces[0]
    if len(pieces) > 1:
        current = os.path.join(work_dir, "pieces.nc")
        run_tool(settings, "ncrcat", ["-O", "-h", *pieces, current])
        for p in pieces:
            os.remove(p)
    steps["extract"] = steps.get("extract", 0.0) + time.time() - start
    if derived:
        # The map is linear: the sum of the variables before the remapping is the sum after it, for half the work
        start = time.time()
        summed = os.path.join(work_dir, "sum.nc")
        run_tool(settings, "ncap2", ["-O", "-h", "-s", "".join(f"{v['out']}={v['expr']};" for v in derived), current, summed])
        os.remove(current)
        current = summed
        steps["sum"] = steps.get("sum", 0.0) + time.time() - start
    return current


def write_output(path, config, settings, block, fields, attributes, lat, lon, reference):
    """
    Write an output file; it appears under its name only when it is complete.

    Args:
        path: string
            Output file.
        config: dictionary
            Config (y_dimname, x_dimname: the names of the dimensions, which are also those of the coordinates).
        settings: dictionary
            Output of remap_settings.
        block: dictionary
            The output file (entries: its times).
        fields: dictionary
            {output variable: stored array [time, lat, lon]}.
        attributes: dictionary
            {output variable: attributes}.
        lat, lon: np.array
            Cell centres of the grid.
        reference: tuple
            (calendar, start of the input: text of the date) for the time coordinate.

    Returns:
        size: int
            Bytes of the file.
    """
    y, x = config.get("y_coordname", "lat"), config.get("x_coordname", "lon")
    t_name = config.get("time_coordname", "time")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    part = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.{os.uname().nodename}.{os.getpid()}.part")
    pack = settings["pack"]
    try:
        with Dataset(part, "w", format="NETCDF4") as ds:
            ds.createDimension(t_name, None)
            ds.createDimension(y, lat.size)
            ds.createDimension(x, lon.size)
            # Coordinates; the time is in whole seconds, so the decoded times are exact
            for name, values, attrs in ((y, lat, {"units": "degrees_north", "standard_name": "latitude"}),
                                        (x, lon, {"units": "degrees_east", "standard_name": "longitude"})):
                var = ds.createVariable(name, "f8", (name,))
                var.setncatts(attrs)
                var[:] = values
            dates = [cftime.datetime(*time.gmtime(e[0])[:6], calendar=reference[0]) for e in block["entries"]]
            var = ds.createVariable(t_name, "f8", (t_name,))
            var.setncatts({"units": f"seconds since {reference[1]}", "calendar": reference[0], "standard_name": "time"})
            var[:] = np.rint(cftime.date2num(dates, var.units, calendar=reference[0]))
            # The fields, one chunk per 300 x 600 cells and time
            for variable in settings["variables"]:
                name = variable["out"]
                var = ds.createVariable(name, PACK_TYPES[pack], (t_name, y, x), zlib=settings["deflate"] > 0, complevel=max(settings["deflate"], 1),
                                        shuffle=True, chunksizes=(1, min(300, lat.size), min(600, lon.size)), fill_value=FILL_VALUES[pack])
                var.setncatts(attributes[name])
                if pack != "float32":
                    var.setncatts({"scale_factor": np.float64(variable["scale_factor"]), "add_offset": np.float64(variable["add_offset"])})
                var.set_auto_maskandscale(False)
                var[:] = fields[name]
            ds.setncatts({"title": f"{', '.join(v['out'] for v in settings['variables'])} remapped to the grid of the tracking",
                          "source_grid": settings["src_name"], "destination_grid": settings["dst_name"],
                          "remap_maps": ", ".join(os.path.basename(p) for p in map_paths(settings).values()),
                          "source_files": ", ".join(sorted({os.path.basename(e[1]) for e in block["entries"]})),
                          "remap_settings": settings_signature(settings),
                          "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}: pyflextrkr/remap_driver.py"})
        size = os.path.getsize(part)
        os.replace(part, path)
        return size
    finally:
        if os.path.exists(part):
            os.remove(part)


def process_task(task, config, settings, tmp_dir):
    """
    Remap the times of a task and write its output files. Runs in a process of the pool.

    Args:
        task: list of dictionaries
            Output files (make_tasks).
        config: dictionary
            The keys of the config that the names and the coordinates need.
        settings: dictionary
            Output of remap_settings.
        tmp_dir: string
            Folder for the temporary folder of the task.

    Returns:
        result: dictionary
            source_files, n_files, n_times, bytes_read, bytes_written, seconds, steps (seconds of extract, sum, ncremap, read, pack, write), ranges
            ({variable: [minimum, maximum]}), n_missing ({variable: missing values}), all_zero (times whose field is zero everywhere).
    """
    start, steps = time.time(), {}
    entries = [e for block in task for e in block["entries"]]
    files = list(dict.fromkeys(e[1] for e in entries))
    result = {"source_files": [os.path.basename(f) for f in files], "n_files": 0, "n_times": len(entries), "bytes_read": 0, "bytes_written": 0,
              "ranges": {}, "n_missing": {}, "all_zero": []}
    lat, lon, _ = read_destination(settings["dst_grid_file"])
    # Attributes of the first source of every variable, and the reference of the time coordinate
    skip = {"_FillValue", "missing_value", "scale_factor", "add_offset", "coordinates", "Sampling_Sequence"}
    attributes = {}
    with Dataset(files[0]) as ds:
        tv = ds[settings["time_name"]]
        parts = re.split(r"\s+since\s+", tv.units, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            raise ValueError(f"{files[0]}: unexpected time units {tv.units!r}")
        reference = (getattr(tv, "calendar", "standard").lower(), parts[1])
        for v in settings["variables"]:
            src = ds[v["sources"][0]]
            attributes[v["out"]] = {k: src.getncattr(k) for k in src.ncattrs() if k not in skip}
            attributes[v["out"]].update({k: v[k] for k in ("units", "long_name") if v[k]})
            attributes[v["out"]].update(source_variable=v["expr"], remap_method=v["method"])
            result["bytes_read"] += sum(int(np.prod(ds[s].shape[1:], dtype=np.int64)) * ds[s].dtype.itemsize for s in v["sources"]) * len(entries)
    with tempfile.TemporaryDirectory(dir=tmp_dir, prefix="remap_") as work_dir:
        source = prepare_input(settings, entries, work_dir, steps)
        fields = {}
        # Loop over the methods: one ncremap for the variables of each
        for method, map_file in map_paths(settings).items():
            names = [v["out"] for v in settings["variables"] if v["method"] == method]
            remapped = os.path.join(work_dir, f"remapped_{method}.nc")
            t0 = time.time()
            run_tool(settings, "ncremap", ["--no_stdin", "--no_cll_msr", "-t", settings["threads"], "-m", map_file, "-v", ",".join(names), source, remapped],
                     env={"TMPDIR": work_dir, "OMP_NUM_THREADS": str(settings["threads"])}, cwd=work_dir)
            steps["ncremap"] = steps.get("ncremap", 0.0) + time.time() - t0
            # Read the remapped fields of this method
            t0 = time.time()
            with Dataset(remapped) as ds:
                ds.set_auto_mask(False)
                for name in names:
                    values = np.asarray(ds[name][:])
                    if values.shape != (len(entries), lat.size, lon.size):
                        raise ValueError(f"{name} of {files[0]}: the remapped field has the shape {values.shape}, not {(len(entries), lat.size, lon.size)}")
                    fields[name] = values
            os.remove(remapped)
            steps["read"] = steps.get("read", 0.0) + time.time() - t0
        # Loop over the variables: missing values, ranges, packing
        t0, stored = time.time(), {}
        for v in settings["variables"]:
            values = fields.pop(v["out"])
            bad = ~np.isfinite(values) | (np.abs(values) >= MISSING_LIMIT)
            # A time with zeros only: the first output of a run that starts from rest
            for k, entry in enumerate(entries):
                if not bad[k].all() and not np.any(values[k][~bad[k]]):
                    result["all_zero"].append(f"{v['out']} {format_times([entry[0]])}")
                    if v["mask_all_zero"]:
                        values[k] = np.nan
                        bad[k] = True
            good = values[~bad]
            result["ranges"][v["out"]] = [float(good.min()), float(good.max())] if good.size else None
            result["n_missing"][v["out"]] = int(bad.sum())
            stored[v["out"]] = np.stack([pack_field(values[k], v, settings["pack"]) for k in range(len(entries))])
        steps["pack"] = time.time() - t0
        # Loop over the output files of the task
        t0, first = time.time(), 0
        for block in task:
            n = len(block["entries"])
            result["bytes_written"] += write_output(block["path"], config, settings, block, {k: a[first:first + n] for k, a in stored.items()}, attributes,
                                                    lat, lon, reference)
            first, result["n_files"] = first + n, result["n_files"] + 1
        steps["write"] = time.time() - t0
    result.update(seconds=round(time.time() - start, 2), steps={k: round(v, 2) for k, v in steps.items()})
    return result


########################################################################################################################
# The step
########################################################################################################################
def report_path(config):
    """
    Path of the report of the step: <tracking_outpath>remap_report.json

    Args:
        config: dictionary
            Loaded config (tracking_outpath).

    Returns:
        path: string
    """
    return os.path.join(config["tracking_outpath"], "remap_report.json")


def run_tasks(tasks, config, settings, tmp_dir, workers):
    """
    Run the tasks in a process pool.

    Args:
        tasks: list
            Output of make_tasks.
        config, settings: dictionaries
            See process_task.
        tmp_dir: string
            Folder of the temporary folders.
        workers: int
            Processes.

    Returns:
        results: list of dictionaries
            Output of process_task, in the order of the tasks.

    Raises:
        RuntimeError: one or more tasks failed (all the others are finished first, so that a run that is repeated has less to do).
    """
    logger = logging.getLogger(__name__)
    keys = ("clouddata_path", "clouddata_subdir_format", "databasename", "time_format", "time_coordname", "x_coordname", "y_coordname")
    small = {k: config[k] for k in keys if k in config}
    results, failed, start = [None] * len(tasks), [], time.time()
    with make_pool(workers) as pool:
        futures = {pool.submit(process_task, task, small, settings, tmp_dir): i for i, task in enumerate(tasks)}
        # Loop over the tasks as they finish
        for done, future in enumerate(cf.as_completed(futures), 1):
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as err:  # noqa: BLE001 - every reason is reported below, with the others
                failed.append(f"{os.path.basename(tasks[i][0]['entries'][0][1])}: {type(err).__name__}: {err}")
                logger.error(f"Remapping failed: {failed[-1]}")
            if done % 10 == 0 or done == len(tasks):
                logger.info(f"Remapped {done} of {len(tasks)} tasks in {time.time() - start:.0f} s")
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(tasks)} remapping tasks failed, the first: {failed[0]}")
    return results


def remap_driver(config):
    """
    Remap the model output of the period to the grid of the tracking (module docstring).

    Args:
        config: dictionary
            Loaded config with the block remap.

    Returns:
        report: dictionary
            The report, also written to remap_report.json in the tracking folder.

    Raises:
        SystemExit: the config or the input cannot be used (the message has the reason, and the missing times).
    """
    logger = logging.getLogger(__name__)
    start = time.time()
    try:
        settings = remap_settings(config)
        # 1. The times of the input files
        files = input_files(settings, config["start_basetime"], config["end_basetime"])
        if not files:
            raise ValueError(f"no input file {os.path.join(settings['input_path'], settings['input_pattern'])} for the period")
        with make_pool(min(16, len(files), node_resources()[0])) as pool:
            infos = list(pool.map(scan_file, files, [settings["time_name"]] * len(files), chunksize=1))
        step_seconds = int(round(float(config["datatimeresolution"]) * 3600))
        index = find_times(infos, config["start_basetime"], config["end_basetime"], step_seconds)
    except ValueError as err:
        sys.exit(f"Step remap: {err}")
    scan_seconds = time.time() - start
    logger.info(f"Remapping {len(index)} times of {len({e[1] for e in index})} input files ({scan_seconds:.0f} s for the times of {len(files)} files)")
    # 2. The weights
    try:
        maps = ensure_maps(settings, index[0][1])
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        sys.exit(f"Step remap: {err}")
    # 3. The output files that are not there
    signature = settings_signature(settings)
    blocks = output_blocks(config, index, settings["output_hours"])
    states = [output_state(b["path"], len(b["entries"]), signature) for b in blocks]
    if "other" in states:
        sys.exit(f"Step remap: {states.count('other')} of the output files exist but were made with other settings, the first "
                 f"{blocks[states.index('other')]['path']}. Remove them or write to another folder (clouddata_path).")
    tasks = make_tasks([b for b, s in zip(blocks, states) if s != "ok"])
    logger.info(f"{states.count('ok')} of {len(blocks)} output files exist, {len(tasks)} tasks to run")
    results, workers = [], 0
    if tasks:
        tmp_dir = settings["tmp_dir"] or os.path.join(config["clouddata_path"], "_tmp_remap")
        os.makedirs(tmp_dir, exist_ok=True)
        most = max(sum(len(b["entries"]) for b in task) for task in tasks)
        gb = memory_per_task_gb(settings, source_size(settings, index[0][1]), most)
        workers = pick_workers(settings, len(tasks), gb)
        logger.info(f"{workers} processes of {settings['threads']} thread(s), about {gb:.1f} GB each")
        try:
            results = run_tasks(tasks, config, settings, tmp_dir, workers)
        except RuntimeError as err:
            sys.exit(f"Step remap: {err}")
        # The folder of the temporary files is removed if no other job uses it
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    # 4. The report
    report = make_report(config, settings, blocks, states, results, maps, workers, scan_seconds, time.time() - start)
    rpath = report_path(config)
    rdir = os.path.dirname(rpath)
    if rdir:
        os.makedirs(rdir, exist_ok=True)
    with open(rpath, "w") as f:
        json.dump(report, f, indent=1)
    logger.info(f"Done with the remapping: {report['n_files_written']} files, {report['gb_written']:.1f} GB in {report['seconds']:.0f} s")
    return report


def make_report(config, settings, blocks, states, results, maps, workers, scan_seconds, seconds):
    """
    The report of the step.

    Args:
        config, settings: dictionaries
            Config and remap_settings.
        blocks, states: lists
            The output files and what was there before (output_state).
        results: list of dictionaries
            Output of process_task.
        maps: list of dictionaries
            The weights that were made (make_map).
        workers: int
            Processes.
        scan_seconds, seconds: float
            Time of the scan of the input files and of the whole step.

    Returns:
        report: dictionary
    """
    names = [v["out"] for v in settings["variables"]]
    total = lambda key: sum(r[key] for r in results)
    step_names = sorted({k for r in results for k in r["steps"]})
    ranges = {n: [r["ranges"][n] for r in results if r["ranges"][n]] for n in names}
    return {"startdate": config["startdate"], "enddate": config["enddate"], "settings": settings_signature(settings),
            "files": [b["path"] for b in blocks], "n_times": sum(len(b["entries"]) for b in blocks),
            "n_files_existed": states.count("ok"), "n_files_written": total("n_files"), "n_tasks": len(results), "workers": workers,
            "threads": settings["threads"], "seconds": round(seconds, 1), "scan_seconds": round(scan_seconds, 1), "maps_made": maps,
            "gb_read": round(total("bytes_read") / 1e9, 2), "gb_written": round(total("bytes_written") / 1e9, 3),
            "process_seconds": {k: round(sum(r["steps"].get(k, 0.0) for r in results), 1) for k in step_names},
            "task_seconds": {"mean": round(total("seconds") / len(results), 1), "max": max(r["seconds"] for r in results)} if results else None,
            "ranges": {n: [min(a for a, _ in v), max(b for _, b in v)] for n, v in ranges.items() if v},
            "n_missing": {n: sum(r["n_missing"][n] for r in results) for n in names}, "all_zero_fields": [z for r in results for z in r["all_zero"]]}


def check_outputs(config):
    """
    Are the output files of the period complete? (The files are those of the report of the step, which knows the calendar of the input.)

    Args:
        config: dictionary
            Loaded config with the block remap.

    Returns:
        ok, message: bool, string
    """
    try:
        with open(report_path(config)) as f:
            report = json.load(f)
        settings = remap_settings(config)
    except (OSError, ValueError) as err:
        return False, f"no report of the remapping ({err})"
    if (report["startdate"], report["enddate"]) != (config["startdate"], config["enddate"]) or report["settings"] != settings_signature(settings):
        return False, "the report of the remapping is of another period or other settings"
    missing = [f for f in report["files"] if not os.path.exists(f)]
    if missing or not report["files"]:
        return False, f"{len(missing)} of {len(report['files'])} remapped files are missing, e.g. {missing[0] if missing else 'all'}"
    return True, f"{len(report['files'])} remapped files, {report['n_times']} times"


def main(argv=None):
    """
    Command line: make the weights of a config (make-weights), or check the model output of its period (check-input).

    Args:
        argv: list of strings (default: None = sys.argv)

    Returns:
        status: int
            0; the errors end the program with their message (sys.exit).
    """
    from pyflextrkr.ft_utilities import load_config, setup_logging
    parser = argparse.ArgumentParser(description="make-weights: make the weights of the remap block of a tracking config (if they do not exist). "
                                                 "check-input: is the model output of the period of the config complete (every time once, no file "
                                                 "truncated or with holes)?")
    parser.add_argument("action", choices=["make-weights", "check-input"])
    parser.add_argument("config", help="config file")
    args = parser.parse_args(argv)
    setup_logging()
    config = load_config(args.config, make_dirs=False)
    # check-input: only the input files are read
    if args.action == "check-input":
        try:
            n_times, n_files = check_input(config)
        except ValueError as err:
            sys.exit(f"check-input: {err}")
        print(f"check-input: {n_times} times of {config['startdate']} to {config['enddate']} in {n_files} files, complete")
        return 0
    # make-weights: the weights files that do not exist, made with the first input file of the period (the source grid)
    try:
        settings = remap_settings(config)
        files = input_files(settings, config["start_basetime"], config["end_basetime"])
        if not files:
            raise ValueError(f"no input file {os.path.join(settings['input_path'], settings['input_pattern'])} for the period")
        made = ensure_maps(settings, files[0])
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        sys.exit(f"make-weights: {err}")
    logging.getLogger(__name__).info(f"{len(made)} map(s) made, {len(map_paths(settings)) - len(made)} existed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
