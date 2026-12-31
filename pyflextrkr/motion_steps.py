"""
The two optional steps that describe how the tracked features move, in one place for all feature types: speed (movement by cross-correlation of
two times, pyflextrkr/movement_speed.py) and trajectory (smooth positions close to the masks, pyflextrkr/trajectory.py). They are separate
steps with their own flags (run_speed, run_trajectory). Both need the track numbers in the pixel files, so every runscript calls motion_steps
once, after mapfeature; runscripts/run_trajectory.py calls it for a finished run.

Also here: the functions that add variables to an existing statistics file, dense netCDF or row tables. They write a changed copy and put it in
the place of the file at the end, so an interrupted step leaves the old file.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import logging
import os
import shutil

import numpy as np
from netCDF4 import Dataset

# Speed settings of the feature types that had no speed step; a key in the config replaces them. The MCS configs have their own
SPEED_DEFAULTS = dict(lag_for_speed=1, track_number_for_speed="tracknumber", min_size_thresh_for_speed=20, max_speed_thresh=50)


def motion_steps(config, client=None, state=None, speed_input=None, statistics=None, pixeltracking_outpath=None, fail_wrapper=None, **kwargs):
    """
    Run the speed step and the trajectory step, each if its flag is on.

    Args:
        config: dictionary
            Loaded config (run_speed, run_trajectory, stats_format, the settings of the steps).
        client: dask.distributed.Client, default=None
            Client of the run (for the timing record).
        state: dictionary, default=None
            State of run_step (skip_completed_steps); None: the steps always run.
        speed_input: string, default=None
            Base name of the statistics that the speed step reads. None: the same as statistics (the variables are added to that file).
        statistics: string, default=None
            Base name of the statistics that get the variables. None: mcsfinal_filebase, finalstats_filebase or trackstats_filebase.
        pixeltracking_outpath: string, default=None
            Folder of the pixel files, None: that of the config.
        fail_wrapper: callable, default=None
            fail_wrapper(step name, function) returns the function that is run (run_mcs_tbpf_unified.fail_on_silent_exit).
        **kwargs:
            Passed to the speed function (sets).

    Returns:
        config: dictionary
            Copy of the config with the settings that were used.
    """
    from pyflextrkr.step_outputs import rows_mode, run_step, trackstats_ntracks
    from pyflextrkr.trajectory import statistics_filebase, trajectory_driver
    config = motion_config(config, statistics, pixeltracking_outpath)
    statistics = statistics_filebase(config)
    # A period without any track has no statistics file to add to
    if state is None and "trackstats_sparse_filebase" in config and trackstats_ntracks(config) == 0:
        logging.getLogger(__name__).warning("No tracks in the period: no speed and no trajectories")
        return config
    if rows_mode(config):
        from pyflextrkr.movement_speed_rows import movement_speed_rows as speed_step
    else:
        from pyflextrkr.movement_speed import movement_speed as speed_step
    state = {"stale": True, "empty": False} if state is None else state
    wrap = fail_wrapper or (lambda step, func: func)
    # Speed: from the statistics of the step before to the final ones, or added to the same file
    run_step("speed", config, state, wrap("speed", speed_step), client, trackstats_filebase=speed_input or statistics,
             trackstats_outfilebase=statistics, in_place=speed_input in (None, statistics), **kwargs)
    # Trajectory: uses the movement of the speed step if the file has it
    run_step("trajectory", config, state, wrap("trajectory", trajectory_driver), client)
    return config


def motion_config(config, statistics=None, pixeltracking_outpath=None):
    """
    Config for the two steps: the file that they change, and the speed settings that a config of cells or generic features does not have.

    Args:
        config: dictionary
            Loaded config.
        statistics, pixeltracking_outpath: string, default=None
            See motion_steps.

    Returns:
        config: dictionary
            A copy.
    """
    config = dict(config)
    if statistics:
        config["motion_stats_filebase"] = statistics
    if pixeltracking_outpath:
        config["pixeltracking_outpath"] = pixeltracking_outpath
    if "tb_pf" not in str(config.get("feature_type", "")) and "mcsfinal_filebase" not in config:
        for key, value in SPEED_DEFAULTS.items():
            config.setdefault(key, value)
        # The field that the features were identified in: reflectivity of the cells, the variable of the generic features
        config.setdefault("track_field_for_speed", config.get("ref_varname", "dbz_comp") if config.get("feature_type") == "radar_cells"
                          else config.get("field_varname"))
    from pyflextrkr.trajectory import statistics_filebase
    if {"stats_outpath", "startdate", "enddate"} <= set(config):
        restore_interrupted(f"{config['stats_outpath']}{statistics_filebase(config)}{config['startdate']}_{config['enddate']}.rows")
    return config


def statistics_variables(path):
    """
    Names of the variables of a statistics file.

    Args:
        path: string
            Dense netCDF file or .rows folder.

    Returns:
        names: set of strings
            The [tracks, times] variables (all the variables of a dense file).
    """
    if os.path.isdir(path):                     # a .rows folder, also under its temporary name
        from pyflextrkr.rowstats import RowStats
        return set(RowStats.open(path).meta["vars_2d"])
    with Dataset(path) as ds:
        return set(ds.variables)


def add_variables(path, variables, global_attrs=None, tracks_dimname="tracks", times_dimname="times"):
    """
    Add [tracks, times] variables to a statistics file, or replace them if the file has them.

    Args:
        path: string
            Dense netCDF file or .rows folder. It is replaced when the changed copy is complete.
        variables: dictionary
            {name: (values, attributes)}, values: np.array, shape [entries], the times of the first track, then of the second, ...
        global_attrs: dictionary, default=None
            Global attributes to set.
        tracks_dimname, times_dimname: string
            Names of the dimensions of a dense file.
    """
    temporary, old = path + ".adding_tmp", path + ".adding_old"
    # An interrupted step: put the tables back if they were moved away, then delete its leftovers
    if path.endswith(".rows"):
        restore_interrupted(path)
    for leftover in (temporary, old):
        _remove(leftover)
    if path.endswith(".rows"):
        from pyflextrkr.rowstats import TableBuilder, read_tables, write_rows
        builder = TableBuilder.from_tables(read_tables(path))
        for name, (values, attrs) in variables.items():
            builder.add_entry_var(name, np.asarray(values, dtype=np.float32), attrs, fill=np.nan)
        builder.global_attrs.update(global_attrs or {})
        write_rows(builder.build(), temporary)
        _check_copy(path, temporary, variables)
        # A folder cannot be replaced in one operation: the old one is renamed and deleted last. An interruption between the two renames
        # leaves both complete folders, restore_interrupted puts the old one back
        os.rename(path, old)
        os.rename(temporary, path)
        _remove(old)
        return
    shutil.copyfile(path, temporary)
    shutil.copymode(path, temporary)
    with Dataset(temporary, "a") as ds:
        inside = _inside(ds, times_dimname)
        for name, (values, attrs) in variables.items():
            out = ds[name] if name in ds.variables else ds.createVariable(name, "f4", (tracks_dimname, times_dimname), zlib=True, fill_value=np.nan)
            out.setncatts({k: v for k, v in attrs.items() if k != "_FillValue"})
            dense = np.full(inside.shape, np.nan, dtype=np.float32)
            dense[inside] = values
            out[:] = dense
        ds.setncatts(global_attrs or {})
    _check_copy(path, temporary, variables)
    os.replace(temporary, path)


def _remove(path):
    """
    Delete a file, a folder, or a link to one (not what it points to); nothing happens if it does not exist.

    Args:
        path: string
    """
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def _check_copy(path, temporary, variables):
    """
    Stop before the statistics are replaced if the changed copy cannot be read, or lacks a variable or tracks (OSError; the file is unchanged).

    Args:
        path, temporary: string
            Statistics file (dense netCDF file or .rows folder) and its changed copy.
        variables: iterable of strings
            Names of the new variables.
    """
    if path.endswith(".rows"):
        import pyarrow.parquet as pq
        shape = lambda p: {t: pq.read_metadata(os.path.join(p, f"{t}.parquet")).num_rows for t in ("tracks", "entries")}
    else:
        def shape(p):
            with Dataset(p) as ds:
                return {name: dim.size for name, dim in ds.dimensions.items()}
    missing = (statistics_variables(path) | set(variables)) - statistics_variables(temporary)
    if missing or shape(path) != shape(temporary):
        raise OSError(f"{temporary} is not complete (missing: {sorted(missing)}): {path} was not changed")


def restore_interrupted(path):
    """
    Put row tables back whose replacement was interrupted between its two renames (add_variables).

    Args:
        path: string
            .rows folder.
    """
    old = path + ".adding_old"
    if not os.path.lexists(path) and os.path.lexists(old):
        logging.getLogger(__name__).warning(f"{path}: an earlier step was interrupted while it replaced the tables; the old ones are put back")
        os.rename(old, path)


def add_speed_components(path, config):
    """
    Add movement_u and movement_v to statistics that have movement_speed and movement_theta of an older version.

    Args:
        path: string
            Dense netCDF file or .rows folder.
        config: dictionary
            Config parameters (speed_ccs, tracks_dimname, times_dimname).

    Returns:
        names: list of strings
            The variables that were added.
    """
    from pyflextrkr.movement_speed import movement_component_attrs, movement_sets, set_attrs, speed_components
    have, new, dims = statistics_variables(path), {}, (config.get("tracks_dimname", "tracks"), config.get("times_dimname", "times"))
    # Every movement in the file (default field, cloud shield) that has no components
    for prefix, _ in movement_sets(config):
        if f"{prefix}movement_speed" in have and f"{prefix}movement_u" not in have:
            _, _, columns = _columns(path, [f"{prefix}movement_speed", f"{prefix}movement_theta"], dims[1])
            components = speed_components(columns[f"{prefix}movement_speed"][0], columns[f"{prefix}movement_theta"][0])
            for (name, attrs), values in zip(movement_component_attrs().items(), components):
                new[prefix + name] = values, set_attrs(attrs, prefix)
    if new:
        add_variables(path, new, None, *dims)
    return list(new)


def copy_variables(source, target, names, tracks_dimname="tracks", times_dimname="times"):
    """
    Copy [tracks, times] variables between the two formats of the same statistics.

    Args:
        source, target: string
            Dense netCDF file or .rows folder; both have the same tracks and durations (a ValueError if not).
        names: list of strings
            Variables; the ones that the source does not have are left out.
        tracks_dimname, times_dimname: string
            Names of the dimensions of a dense file.
    """
    duration, base_time, values = _columns(source, names, times_dimname)
    duration_target, base_time_target, _ = _columns(target, [], times_dimname)
    if not np.array_equal(duration, duration_target) or not np.allclose(base_time, base_time_target, rtol=0, atol=1.0, equal_nan=True):
        raise ValueError(f"{source} and {target} do not have the same tracks: nothing was copied")
    add_variables(target, values, None, tracks_dimname, times_dimname)


def _columns(path, names, times_dimname):
    """
    Read variables of a statistics file as flat columns: the times of the first track, then of the second, ...

    Args:
        path: string
            Dense netCDF file or .rows folder.
        names: list of strings
            [tracks, times] variables; the ones that the file does not have are left out.
        times_dimname: string
            Name of the times dimension of a dense file.

    Returns:
        duration: np.array, shape [tracks]
            Number of times of the tracks.
        base_time: np.array, shape [entries]
            Times.
        columns: dictionary
            {name: (values, attributes)}.
    """
    if path.endswith(".rows"):
        from pyflextrkr.rowstats import read_tables
        t = read_tables(path)
        return np.asarray(t.duration), np.asarray(t.entries["base_time"], dtype=float), {
            n: (np.asarray(t.entries[n]), dict(t.meta["attrs"].get(n, {}))) for n in names if n in t.entries}
    with Dataset(path) as ds:
        ds.set_auto_scale(False)
        inside = _inside(ds, times_dimname)
        read = lambda n: np.ma.filled(np.ma.asarray(ds[n][:]).astype(float), np.nan)[inside]
        return inside.sum(axis=1), read("base_time"), {
            n: (read(n), {a: ds[n].getncattr(a) for a in ds[n].ncattrs()}) for n in names if n in ds.variables}


def _inside(ds, times_dimname):
    """
    The entries of a dense file that belong to a track.

    Args:
        ds: netCDF4.Dataset
            Statistics file with track_duration.
        times_dimname: string
            Name of the times dimension.

    Returns:
        inside: np.array(bool), shape [tracks, times]
    """
    duration = np.ma.filled(ds["track_duration"][:], 0).astype(np.int64)
    return np.arange(ds.dimensions[times_dimname].size)[None, :] < duration[:, None]
