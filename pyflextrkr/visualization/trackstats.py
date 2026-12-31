"""
Track statistics of a period as dictionaries, for the plot functions: the tracks that were initiated between a start and an
end time, with the arrays that the plot needs (times, positions, lifetime). The arrays stay lazily loaded from the file
(xarray), so the dictionary is cheap to send to Dask workers.

One function per kind of track statistics file:
    get_mcs_track_stats      MCS final statistics (cloud-system center, precipitation feature (PF) center and diameter), and the
                             isolated deep convection (IDC) of an MCS-IDC run (track_idc=True)
    get_cell_track_stats     convective cell tracks (radar_cells tracking)
    get_generic_track_stats  generic feature tracks (meanlon / meanlat)
    get_cartesian_track_stats  tracks of a domain in x/y (meters or km, optionally scaled)

The files are read with rowstats.load_trackstats: a dense netCDF file stays lazy (as xarray.open_dataset), a row folder
(stats_format: rows) is rebuilt as dense arrays of the variables the function uses.

Called by: mcs_cli, cell_cli, generic_cli, cartesian_cli. Calls: rowstats.load_trackstats, numpy.
"""
import numpy as np

from pyflextrkr.rowstats import load_trackstats, stats_exists

#-----------------------------------------------------------------------
def _select_tracks(dss, start_datetime, end_datetime):
    """
    Index of the tracks that were initiated within start/end datetime, and the time resolution [hour] of the file.

    Args:
        dss: xarray Dataset
            Track statistics (base_time, time_resolution_hour attribute).
        start_datetime, end_datetime: string or datetime
            The period.

    Returns:
        track_idx: numpy array of int
        time_res: float
            Time resolution [hour].
    """
    stats_starttime = dss['base_time'].isel(times=0)
    # Convert input datetime to np.datetime64
    stime = np.datetime64(start_datetime)
    etime = np.datetime64(end_datetime)
    time_res = dss.attrs['time_resolution_hour']

    # Find tracks initiated within the time window
    idx = np.where((stats_starttime >= stime) & (stats_starttime <= etime))[0]
    ntracks = len(idx)
    print(f'Number of tracks within input period: {ntracks}')
    if ntracks == 0:
        # An empty index array together with an integer index (nmaxpf=0) fails in the lazy indexing of xarray, an empty slice does not
        idx = slice(0, 0)
    return idx, ntracks, time_res

#-----------------------------------------------------------------------
def _select_mcs_idc_tracks(dss, start_datetime, end_datetime):
    """
    Index of the MCS and the IDC (isolated deep convection) tracks of an MCS-IDC run (config track_idc: True) that are alive at some
    time of the period. No lookback period is needed: a track that began long before the first frame is included.

    Args:
        dss: xarray Dataset
            Track statistics with track_type (1: MCS, 2: IDC), base_time and track_duration.
        start_datetime, end_datetime: string or datetime
            The period.

    Returns:
        idx_mcs, idx_idc: numpy arrays of int
            Track indices of the two classes.
        bt_last: numpy array of datetime64
            Time of the last step of every track in the file.
    """
    base_time = dss['base_time'].values
    duration = dss['track_duration'].values.astype(int)
    track_type = dss['track_type'].values
    bt_last = base_time[np.arange(len(duration)), np.maximum(duration, 1) - 1]
    # (NaT compares False: a track without any time is not selected)
    alive = (base_time[:, 0] <= np.datetime64(end_datetime)) & (bt_last >= np.datetime64(start_datetime))
    idx_mcs, idx_idc = (np.flatnonzero(alive & (track_type == code)) for code in (1, 2))
    print(f'Number of tracks within input period: {len(idx_mcs)} MCS, {len(idx_idc)} IDC')
    return idx_mcs, idx_idc, bt_last

#-----------------------------------------------------------------------
def center_candidates(track_center, trajectory, mean_names, use_smooth=True):
    """
    Names of the variables that can give the track positions, the preferred ones first.

    Args:
        track_center: string or None
            'auto' or None: the smooth trajectory of the step run_trajectory, else the smoothed centers, else the mean centers;
            'smooth': the smoothed centers; 'mean': the mean centers; another name (e.g. 'ccs', 'pf', 'feature'): only that trajectory.
        trajectory: string
            Name of the trajectory that 'auto' looks for ('ccs' for MCS, 'feature' for cells and generic features).
        mean_names: tuple of strings
            Longitude and latitude variables of the mean centers, e.g. ('meanlon', 'meanlat').
        use_smooth: bool (default: True)
            False: 'auto' does not use the smoothed centers.

    Returns:
        candidates: list of tuples of strings
            (longitude variable, latitude variable).
    """
    smooth_names = tuple(f'{name}_smooth' for name in mean_names)
    if track_center in (None, 'auto'):
        return [(f'{trajectory}_lon_track', f'{trajectory}_lat_track')] + ([smooth_names] if use_smooth else []) + [tuple(mean_names)]
    if track_center == 'smooth':
        return [smooth_names]
    if track_center == 'mean':
        return [tuple(mean_names)]
    return [(f'{track_center}_lon_track', f'{track_center}_lat_track')]

#-----------------------------------------------------------------------
def choose_center(names, candidates, trackstats_file):
    """
    The first candidate that the statistics have. Prints which positions are drawn.

    Args:
        names: container of strings
            Variables of the statistics.
        candidates: list of tuples of strings
            From center_candidates.
        trackstats_file: string
            File name of the statistics, for the message.

    Returns:
        lon_name, lat_name: string
    """
    # Loop over the candidates, the preferred one first
    for lon_name, lat_name in candidates:
        if lon_name in names and lat_name in names:
            hint = '' if (lon_name, lat_name) == candidates[0] else \
                ' (no smooth trajectories in the file; runscripts/run_trajectory.py adds them)'
            print(f'Track positions: {lon_name}, {lat_name}{hint}')
            return lon_name, lat_name
    hint = ': run the trajectory step first (runscripts/run_trajectory.py)' if candidates[-1][0].endswith('_track') else ''
    raise ValueError(f"{trackstats_file} has no {list(candidates[-1])}{hint}")

#-----------------------------------------------------------------------
def tb_trackstats_file(final_file, tb_file, track_center=None):
    """
    The statistics file for the maps of the Tb-only MCS: only the final statistics have the trajectories.

    A run with precipitation or radar in the same folder has final statistics of other tracks, so 'auto' takes the final statistics
    only if they have the trajectories and the same tracks as the Tb-only statistics.

    Args:
        final_file, tb_file: string
            Final statistics (mcsfinal_filebase) and Tb-only MCS statistics (mcstbstats_filebase).
        track_center: string or None
            See center_candidates.

    Returns:
        trackstats_file: string
    """
    if track_center in ('mean', 'smooth'):
        return tb_file
    if track_center not in (None, 'auto'):
        return final_file
    if not (stats_exists(final_file) and stats_exists(tb_file)):
        return tb_file
    # The trajectories, and the start and duration of every track in the two files
    final, tb = (load_trackstats(f, variables=['base_time', 'ccs_lon_track'], decode_times=False, fragments=False,
                                 track_variables=['track_duration']) for f in (final_file, tb_file))
    same = (np.array_equal(final['track_duration'].values, tb['track_duration'].values)
            and np.array_equal(final['base_time'].values[:, 0], tb['base_time'].values[:, 0], equal_nan=True))
    return final_file if same and 'ccs_lon_track' in final.variables else tb_file

#-----------------------------------------------------------------------
def get_mcs_track_stats(trackstats_file, start_datetime, end_datetime, dt_thres, use_smooth=True, track_idc=False, track_center='auto'):
    """
    Subset tracks statistics data within start/end datetime

    Args:
        trackstats_file: string
            Track statistics file name.
        start_datetime: string
            Start datetime to subset tracks.
        end_datetime: dstring
            End datetime to subset tracks.
        dt_thres: timedelta
            A timedelta threshold to retain tracks.
        use_smooth: bool
            Use the smoothed track center (meanlon_smooth, meanlat_smooth) if the file has it and no trajectory (default True).
        track_idc: bool
            The file is from an MCS-IDC run (config track_idc: True, track_type 1: MCS, 2: IDC) (default False). The tracks are then
            the MCS that are alive in the period, and track_dict has two more entries (see Returns).
        track_center: string, optional
            Track positions, see center_candidates (default 'auto': the smooth trajectory 'ccs' if the file has it, else the
            smoothed centers, else the mean centers).

    Returns:
        track_dict: dictionary
            Dictionary containing track stats data. With track_idc also
                mcs_number: (ntracks,) number of each MCS in the file (1, 2, 3, ...), written on the maps instead of the track number
                idc: dictionary of the IDC tracks: bt, lon, lat (tracks, times) and bt_last (tracks,), numpy arrays
    """
    # Read track stats file
    candidates = center_candidates(track_center, 'ccs', ('meanlon', 'meanlat'), use_smooth)
    dss = load_trackstats(trackstats_file, variables=['base_time', 'meanlon', 'meanlat', 'meanlon_smooth', 'meanlat_smooth', 'pf_lon', 'pf_lat', 'pf_lon_centroid', 'pf_lat_centroid', 'pf_area'] + list(candidates[0]), fragments=False)
    lon_name, lat_name = choose_center(dss.variables, candidates, trackstats_file)
    if track_idc:
        idx, idx_idc, bt_last = _select_mcs_idc_tracks(dss, start_datetime, end_datetime)
        ntracks, time_res = len(idx), dss.attrs['time_resolution_hour']
        idx = idx if ntracks > 0 else slice(0, 0)       # (as in _select_tracks)
    else:
        idx, ntracks, time_res = _select_tracks(dss, start_datetime, end_datetime)

    # Positions of the tracks: trajectory, smoothed or mean center
    track_ccs_lon = dss[lon_name].isel(tracks=idx)
    track_ccs_lat = dss[lat_name].isel(tracks=idx)

    # Check if PF centroid coordinates exist, otherwise use PF mean lat/lon coordinates
    if 'pf_lon_centroid' in dss.variables and 'pf_lat_centroid' in dss.variables:
        track_pf_lon = dss['pf_lon_centroid'].isel(tracks=idx, nmaxpf=0)
        track_pf_lat = dss['pf_lat_centroid'].isel(tracks=idx, nmaxpf=0)
        track_pf_diam = 2 * np.sqrt(dss['pf_area'].isel(tracks=idx, nmaxpf=0) / np.pi)
    elif 'pf_lon' in dss.variables:
        track_pf_lon = dss['pf_lon'].isel(tracks=idx, nmaxpf=0)
        track_pf_lat = dss['pf_lat'].isel(tracks=idx, nmaxpf=0)
        track_pf_diam = 2 * np.sqrt(dss['pf_area'].isel(tracks=idx, nmaxpf=0) / np.pi)
    else:
        # If PF variables do not exist (Tb-only or Tb + radar MCS tracking), use CCS variables
        track_pf_lon = track_ccs_lon
        track_pf_lat = track_ccs_lat
        # Replace all valid values as NaN (PF diameter circles will not be plotted)
        track_pf_diam = track_pf_lon.where(np.isnan(track_pf_lon), other=np.nan)

    # Subset these tracks and put in a dictionary
    track_dict = {
        'ntracks': ntracks,
        'lifetime': dss['track_duration'].isel(tracks=idx) * time_res,
        'track_bt': dss['base_time'].isel(tracks=idx),
        'track_ccs_lon': track_ccs_lon,
        'track_ccs_lat': track_ccs_lat,
        'track_pf_lon': track_pf_lon,
        'track_pf_lat': track_pf_lat,
        'track_pf_diam': track_pf_diam,
        'dt_thres': dt_thres,
        'time_res': time_res,
    }
    if track_idc:
        # Read the few MCS of the period now (every frame uses them), and the IDC tracks as plain arrays
        track_dict = {k: v.load() if hasattr(v, 'load') else v for k, v in track_dict.items()}
        track_dict['mcs_number'] = dss['mcs_number'].values[idx].astype(int)
        track_dict['idc'] = {'bt': dss['base_time'].values[idx_idc], 'lon': dss[lon_name].values[idx_idc],
                             'lat': dss[lat_name].values[idx_idc], 'bt_last': bt_last[idx_idc]}

    return track_dict

#-----------------------------------------------------------------------
def get_cell_track_stats(trackstats_file, start_datetime, end_datetime, dt_thres, min_hours=0.0, track_center='auto'):
    """
    Subset tracks statistics data within start/end datetime

    Args:
        trackstats_file: string
            Track statistics file name.
        start_datetime: string
            Start datetime to subset tracks.
        end_datetime: dstring
            End datetime to subset tracks.
        dt_thres: timedelta
            A timedelta threshold to retain tracks.
        min_hours: float, optional
            Only the tracks that live at least this long [hour] (0: all). The track numbers (track index + 1 in the
            whole file) of these tracks are returned as 'tracknumbers_all' (None: all tracks), to take the other
            tracks out of the pixel-level masks.
        track_center: string, optional
            Track positions, see center_candidates (default 'auto': the smooth trajectory 'feature' if the file has it, else the
            smoothed centers, else the mean centers).

    Returns:
        track_dict: dictionary
            Dictionary containing track stats data.
    """
    # Read track stats file
    candidates = center_candidates(track_center, 'feature', ('cell_meanlon', 'cell_meanlat'))
    dss = load_trackstats(trackstats_file, variables=['base_time'] + [name for pair in candidates for name in pair], fragments=False)
    lon_name, lat_name = choose_center(dss.variables, candidates, trackstats_file)
    idx, ntracks, time_res = _select_tracks(dss, start_datetime, end_datetime)

    # Only the tracks that live at least min_hours
    tracknumbers_all = None
    if min_hours and min_hours > 0:
        tracknumbers_all = np.where(dss['track_duration'].values * time_res >= min_hours)[0] + 1
        if ntracks > 0:
            idx = idx[np.isin(idx + 1, tracknumbers_all)]
            ntracks = len(idx)
            if ntracks == 0:
                idx = slice(0, 0)
        print(f'Number of tracks that live at least {min_hours} h: {ntracks}')

    # Calculate cell lifetime
    lifetime = dss.track_duration.isel(tracks=idx) * time_res

    # # Select long-lived tracks
    # idx_long = np.where(lifetime > lifetime_longtracks)[0]
    # ntracks_long = len(idx_long)
    # lifetime_long = lifetime.isel(tracks=idx_long)
    # print(f'Number of long tracks within input period: {ntracks_long}')

    # Subset these tracks and put in a dictionary
    track_dict = {
        'ntracks' : ntracks,
        'tracknumbers_all' : tracknumbers_all,
        'lifetime' : lifetime,
        'cell_bt' : dss['base_time'].isel(tracks=idx),
        'cell_lon' : dss[lon_name].isel(tracks=idx),
        'cell_lat' : dss[lat_name].isel(tracks=idx),
        'start_split_tracknumber' : dss['start_split_tracknumber'].isel(tracks=idx),
        'end_merge_tracknumber' : dss['end_merge_tracknumber'].isel(tracks=idx),
        'dt_thres': dt_thres,
        'time_res': time_res,
    }

    return track_dict

#-----------------------------------------------------------------------
def get_generic_track_stats(trackstats_file, start_datetime, end_datetime, dt_thres, track_center='auto'):
    """
    Subset tracks statistics data within start/end datetime

    Args:
        trackstats_file: string
            Track statistics file name.
        start_datetime: string
            Start datetime to subset tracks.
        end_datetime: dstring
            End datetime to subset tracks.
        dt_thres: timedelta
            A timedelta threshold to retain tracks.
        track_center: string, optional
            Track positions, see center_candidates (default 'auto': the smooth trajectory 'feature' if the file has it, else the
            smoothed centers, else the mean centers).

    Returns:
        track_dict: dictionary
            Dictionary containing track stats data.
    """
    # Read track stats file
    candidates = center_candidates(track_center, 'feature', ('meanlon', 'meanlat'))
    dss = load_trackstats(trackstats_file, variables=['base_time'] + [name for pair in candidates for name in pair], fragments=False)
    lon_name, lat_name = choose_center(dss.variables, candidates, trackstats_file)
    idx, ntracks, time_res = _select_tracks(dss, start_datetime, end_datetime)

    # Calculate track lifetime
    lifetime = dss.track_duration.isel(tracks=idx) * time_res

    # Subset these tracks and put in a dictionary
    track_dict = {
        'ntracks': ntracks,
        'lifetime': lifetime,
        'base_time': dss['base_time'].isel(tracks=idx),
        'meanlon': dss[lon_name].isel(tracks=idx),
        'meanlat': dss[lat_name].isel(tracks=idx),
        # 'start_split_tracknumber': dss['start_split_tracknumber'].isel(tracks=idx),
        # 'end_merge_tracknumber': dss['end_merge_tracknumber'].isel(tracks=idx),
        'dt_thres': dt_thres,
        'time_res': time_res,
    }

    return track_dict

#-----------------------------------------------------------------------
def get_cartesian_track_stats(trackstats_file, start_datetime, end_datetime, dt_thres, xscale=1, yscale=1, with_pf=True):
    """
    Subset tracks statistics data within start/end datetime for a domain in x/y (no map): the track positions are
    meanlon / meanlat (and the PF positions) times xscale / yscale (e.g. 1e-3 for meters -> kilometers).

    Args:
        trackstats_file, start_datetime, end_datetime, dt_thres: as in get_mcs_track_stats
        xscale, yscale: float, scale factors of the x and y positions
        with_pf: bool, also return the positions of the first precipitation feature (pf_lon, pf_lat)

    Returns:
        track_dict: dictionary
            Dictionary containing track stats data.
    """
    # Read track stats file
    dss = load_trackstats(trackstats_file, variables=['base_time', 'meanlon', 'meanlat', 'pf_lon', 'pf_lat'], fragments=False)
    idx, ntracks, time_res = _select_tracks(dss, start_datetime, end_datetime)

    # Calculate track lifetime
    lifetime = dss.track_duration.isel(tracks=idx) * time_res

    # Subset these tracks and put in a dictionary
    track_dict = {
        'ntracks': ntracks,
        'lifetime': lifetime,
        'track_bt': dss['base_time'].isel(tracks=idx),
        'track_meanlon': dss['meanlon'].isel(tracks=idx) * xscale,
        'track_meanlat': dss['meanlat'].isel(tracks=idx) * yscale,
        'dt_thres': dt_thres,
        'time_res': time_res,
    }
    if with_pf:
        track_dict['track_pflon'] = dss['pf_lon'].isel(tracks=idx, nmaxpf=0) * xscale
        track_dict['track_pflat'] = dss['pf_lat'].isel(tracks=idx, nmaxpf=0) * yscale

    return track_dict
