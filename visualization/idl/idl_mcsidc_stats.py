"""
Track statistics of the IDL FLEXTRKR US MCS-IDC tracking (Li et al. 2021, ESSD 13, 827, doi:10.5194/essd-13-827-2021) for the
track maps: the MCS and IDC (isolated deep convection) tracks of a period as dictionaries of numpy arrays.

This is for the statistics files of the OLD IDL FLEXTRKR (robust_mcs_tracks_YYYYMMDD_YYYYMMDD.nc), not for the files of
PyFLEXTRKR (pyflextrkr/visualization/trackstats.py reads those). What is different:
    - no track_duration, start_basetime, end_basetime, meanlon_smooth: the steps of a track are the first `length` columns
      of the (tracks, times) arrays, and the first / last step time is taken from base_time
    - one file holds both classes: mcsconvection_index is 1 for an MCS and 2 for deep convection (IDC)
    - the track number in the pixel-level files (cloudtracknumber) is the row of the track in this file + 1, the same
      convention as PyFLEXTRKR (the `tracks` coordinate of the file is 0-based)
    - the time resolution is the attribute time_resolution_hour (1 hour)

Called by: idl_mcsidc_cli.main. Calls: numpy, xarray.
"""
import numpy as np
import xarray as xr

# Class name -> value of mcsconvection_index in the statistics file
CLASS_CODES = {'mcs': 1, 'idc': 2}

#-----------------------------------------------------------------------
def get_idl_mcsidc_track_stats(trackstats_file, start_datetime, end_datetime, dt_thres, classes=('mcs', 'idc')):
    """
    The MCS and IDC tracks that are alive at some time of [start_datetime, end_datetime].

    A track is selected when its first step is at or before end_datetime and its last step at or after start_datetime, so a track
    that began days before the first frame is included (no lookback period has to be guessed). Only the (tracks, times) arrays
    of the selected tracks are kept, as numpy arrays (cheap to send to Dask workers).

    Args:
        trackstats_file: string
            IDL FLEXTRKR track statistics file (robust_mcs_tracks_*.nc).
        start_datetime: string
            First time of the period, e.g. '2025-05-18T00:00:00'.
        end_datetime: string
            Last time of the period.
        dt_thres: datetime.timedelta
            A track that ended longer than this before a frame is not drawn in that frame.
        classes: tuple of string, optional
            The classes to read, 'mcs' and / or 'idc' (default both); a class that is left out gets zero tracks.

    Returns:
        track_dict: dictionary
            One entry per class ('mcs', 'idc'), each a dictionary with
                ntracks: number of selected tracks
                tracknumbers: (ntracks,) track number in the pixel-level files (row in the file + 1)
                bt: (ntracks, ntimes) datetime64[ns] time of each step, NaT after the last step
                lon, lat: (ntracks, ntimes) center of the cloud system [degree], NaN after the last step
                bt_first, bt_last: (ntracks,) time of the first and last step
                dt_thres, time_res: as the arguments / the file attribute time_resolution_hour [hour]
    """
    stime = np.datetime64(start_datetime)
    etime = np.datetime64(end_datetime)

    with xr.open_dataset(trackstats_file) as dss:
        time_res = float(dss.attrs.get('time_resolution_hour', 1.0))
        # Time of every step, (tracks, times) datetime64 with NaT where a track has no step
        base_time = dss['base_time'].values
        track_class = dss['mcsconvection_index'].values
        # Last step time of every track: the largest valid time (NaT is the smallest integer, so it never wins)
        bt_first = base_time[:, 0]
        bt_last = base_time.astype('datetime64[ns]').view(np.int64).max(axis=1).view('datetime64[ns]')
        # Tracks that overlap the period (a NaT compares False, so a track without any step is dropped)
        overlap = (bt_first <= etime) & (bt_last >= stime)

        # The center positions of all tracks are read once (a variable is about 40 MB) and then indexed
        meanlon = dss['meanlon'].values
        meanlat = dss['meanlat'].values

    track_dict = {}
    for name, code in CLASS_CODES.items():
        # Index of the selected tracks of this class (a class that is not asked for has none)
        if name in classes:
            idx = np.where(overlap & (track_class == code))[0]
        else:
            idx = np.array([], dtype=int)
        print(f'Number of {name.upper()} tracks within input period: {len(idx)}')
        track_dict[name] = {
            'ntracks': len(idx),
            'tracknumbers': idx + 1,
            'bt': base_time[idx],
            'lon': meanlon[idx],
            'lat': meanlat[idx],
            'bt_first': bt_first[idx],
            'bt_last': bt_last[idx],
            'dt_thres': dt_thres,
            'time_res': time_res,
        }
    return track_dict
