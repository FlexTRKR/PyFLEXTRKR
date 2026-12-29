"""
Step 5 of MCS tracking: identify MCS candidates from the area and duration of the cold cloud features (dense statistics).
"""
import numpy as np
import time
import os
import sys
import xarray as xr
import logging
from pyflextrkr.ft_utilities import get_calendar, load_sparse_trackstats, time_steps
from pyflextrkr.smooth_trajectory import smooth_trajectory

def identifymcs_tb(config):
    """
    Identify MCS using track Tb features.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        statistics_outfile: string
            MCS track statistics file name.
    """

    mcstbstats_filebase = config["mcstbstats_filebase"]
    trackstats_sparse_filebase = config["trackstats_sparse_filebase"]
    stats_path = config["stats_outpath"]
    startdate = config["startdate"]
    enddate = config["enddate"]
    time_resolution = config["datatimeresolution"]
    duration_range = config["duration_range"]
    mcs_tb_area_thresh = config["mcs_tb_area_thresh"]
    duration_thresh = config["mcs_tb_duration_thresh"]
    split_duration = config["mcs_tb_split_duration"]
    merge_duration = config["mcs_tb_merge_duration"]
    nmaxmerge = config["nmaxlinks"]
    timegap = config["mcs_tb_gap"]
    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    max_speed_ms = config.get("max_speed_for_trajectory_smoothing", 50)  # m/s
    tracks_idx_varname = f"{tracks_dimname}_indices"
    times_idx_varname = f"{times_dimname}_indices"
    fillval = config["fillval"]
    fillval_f = np.nan
    max_trackduration = int(max(duration_range))

    logger = logging.getLogger(__name__)
    logger.info("Identifying MCS based on Tb statistics")

    # Convert max speed threshold from m/s to km/h
    max_speed_kmh = max_speed_ms * 3.6

    # Output stats file name
    statistics_outfile = f"{stats_path}{mcstbstats_filebase}{startdate}_{enddate}.nc"

    ##########################################################################
    # Load statistics file
    statistics_file = f"{stats_path}{trackstats_sparse_filebase}{startdate}_{enddate}.nc"
    logger.debug(statistics_file)

    # Load sparse tracks statistics file and convert to sparse arrays.
    # max_trackduration is returned as 4th value (derived from the file) so
    # that files written with duration_range_auto_update are handled correctly.
    ds_1d, \
    sparse_attrs_dict, \
    sparse_dict, \
    max_trackduration = load_sparse_trackstats(max_trackduration, statistics_file,
                                               times_idx_varname, tracks_dimname,
                                               tracks_idx_varname,
                                               duration_range_auto_update=config.get("duration_range_auto_update", False),
                                               duration_range_round_base=config.get("duration_range_round_base", 10))

    # Get necessary variables
    ntracks_all = ds_1d.sizes[tracks_dimname]
    logger.debug(f"max_trackduration: {max_trackduration}")
    track_duration = ds_1d["track_duration"].values
    end_merge_tracknumber = ds_1d["end_merge_tracknumber"].values
    start_split_tracknumber = ds_1d["start_split_tracknumber"].values
    trackstat_corearea = sparse_dict["core_area"]
    trackstat_coldarea = sparse_dict["cold_area"]
    basetime = sparse_dict["base_time"]
    cloudnumbers = sparse_dict["cloudnumber"]
    track_status = sparse_dict["track_status"]

    logger.info(f"Number of tracks to process: {ntracks_all}")
    logger.debug(f"MCS CCS area threshold: {mcs_tb_area_thresh}")
    logger.debug(f"MCS duration threshold: {duration_thresh}")

    # Convert track duration to physical time unit
    trackstat_lifetime = np.multiply(track_duration, time_resolution)

    ###################################################################
    # Identify MCSs
    trackidx_mcs, trackid_nonmcs, mcstype, mcsstatus = identify_mcs_tracks(
        trackstat_corearea, trackstat_coldarea, ntracks_all, mcs_tb_area_thresh,
        timegap, time_resolution, duration_thresh, max_trackduration, fillval, logger,
        basetime, get_calendar(config)
    )

    ################################################################
    # Get unique track indices
    trackidx_mcs = np.unique(np.asarray(trackidx_mcs).astype(int))
    nmcs = len(trackidx_mcs)
    # Provide warning message and exit if no MCS identified
    if nmcs == 0:
        logger.critical("WARNING: No MCS identified.")
        logger.critical(f"Tracking will now exit.")
        sys.exit()

    ################################################################   
    logger.info(f"Number of Tb defined MCS: {nmcs}")

    mcsstatus = mcsstatus[trackidx_mcs, :]
    mcstype = mcstype[trackidx_mcs]

    # Get duration when MCS status is met
    mcs_duration = np.nansum(mcsstatus > 0, axis=1)

    # trackidx_mcs is the index number, want the track number so add one
    mcstracknumbers = np.copy(trackidx_mcs) + 1

    ###########################################################################
    # Find small merging and splitting clouds and add to MCS
    (
        mcs_merge_cloudnumber,
        mcs_merge_status,
        mcs_merge_ccsarea,
        mcs_split_cloudnumber,
        mcs_split_status,
        mcs_split_ccsarea
    ) = identify_merge_split_clouds(
        nmcs, 
        mcstracknumbers, 
        end_merge_tracknumber, 
        start_split_tracknumber,
        trackstat_lifetime,
        merge_duration,
        split_duration,
        trackidx_mcs,
        cloudnumbers,
        basetime,
        track_status,
        trackstat_corearea,
        trackstat_coldarea,
        max_trackduration,
        nmaxmerge,
        fillval,
        fillval_f,
        logger
    )

    ###########################################################################
    # Prepare output dataset

    # Subset tracks in sparse array dictionary
    for ivar in sparse_dict.keys():
        sparse_dict[ivar] = sparse_dict[ivar][trackidx_mcs, :]
    # Remove the tracks/times indices variables
    sparse_dict.pop(tracks_idx_varname, None)
    sparse_dict.pop(times_idx_varname, None)

    # Create a dense mask for no clouds
    mask = sparse_dict['base_time'].toarray() == 0
    # Convert sparse dictionary to dataset
    varlist = {}
    # Define output variable dictionary
    for key, value in sparse_dict.items():
        dense_array = value.toarray()
        # Replace missing values based on variable type
        if isinstance(dense_array[0, 0], np.floating):
            dense_array[mask] = fillval_f
        else:
            dense_array[mask] = fillval
        varlist[key] = ([tracks_dimname, times_dimname], dense_array, sparse_attrs_dict[key])
    # Define coordinate
    tracks_coord = np.arange(0, nmcs)
    times_coord = np.arange(0, max_trackduration)
    coordlist = {
        tracks_dimname: ([tracks_dimname], tracks_coord),
        times_dimname: ([times_dimname], times_coord),
    }
    # Define 2D Xarray dataset
    ds_2d = xr.Dataset(varlist, coords=coordlist)
    # Subset MCS tracks from 1D dataset
    ds_1d = ds_1d.sel({tracks_dimname: trackidx_mcs})
    # Replace tracks coordinate
    ds_1d[tracks_dimname] = tracks_coord
    # Merge 1D & 2D datasets
    dsout = xr.merge([ds_1d, ds_2d], compat="override", combine_attrs="no_conflicts")
    # Remove no use variables
    drop_vars_list = [
        "merge_tracknumbers", "split_tracknumbers",
        "start_split_tracknumber", "start_split_timeindex",
        "end_merge_tracknumber", "end_merge_timeindex",
    ]
    dsout = dsout.drop_vars(drop_vars_list)

    ###########################################################################
    # Run smoothing on the trajectory
    lon_smooth = np.full((nmcs, max_trackduration), fillval_f, dtype=np.float32)
    lat_smooth = np.full((nmcs, max_trackduration), fillval_f, dtype=np.float32)
    for itrack in tracks_coord:
        lon_0 = dsout['meanlon'][itrack].values
        lat_0 = dsout['meanlat'][itrack].values
        lon_s, lat_s = smooth_trajectory(lon_0, lat_0, max_speed_kmh=max_speed_kmh, time_step_h=time_resolution)
        lon_smooth[itrack, :] = lon_s
        lat_smooth[itrack, :] = lat_s

    # Convert to Xarray DataArray
    lon_smooth = xr.DataArray(
        lon_smooth,
        dims=[tracks_dimname, times_dimname],
        coords={tracks_dimname: tracks_coord, times_dimname: times_coord},
    )
    lat_smooth = xr.DataArray(
        lat_smooth,
        dims=[tracks_dimname, times_dimname],
        coords={tracks_dimname: tracks_coord, times_dimname: times_coord},
    )
    # Add smoothed variables to the dataset
    dsout['meanlon_smooth'] = lon_smooth
    dsout['meanlat_smooth'] = lat_smooth
    # Add attributes to the new variables
    dsout['meanlon_smooth'].attrs = {
        "long_name": "Smoothed longitude of a feature",
        "units": "degrees_east",
        "_FillValue": fillval_f,
        "comments": f"Smoothed using a maximum speed threshold of {max_speed_kmh} km/h",
    }
    dsout['meanlat_smooth'].attrs = {
        "long_name": "Smoothed latitude of a feature",
        "units": "degrees_north",
        "_FillValue": fillval_f,
        "comments": f"Smoothed using a maximum speed threshold of {max_speed_kmh} km/h",
    }

    # Create a flag for MCS status
    ccs_area = dsout['core_area'].data + dsout['cold_area'].data
    mcs_status = np.full(ccs_area.shape, fillval, dtype=np.int16)
    mcs_status[ccs_area > mcs_tb_area_thresh] = 1
    mcs_status[(ccs_area <= mcs_tb_area_thresh) & (ccs_area > 0)] = 0

    # Define new variables dictionary
    var_dict = {
        "mcs_duration": mcs_duration,
        "mcs_status": mcs_status,
        "ccs_area": ccs_area,
        "merge_cloudnumber": mcs_merge_cloudnumber,
        "split_cloudnumber": mcs_split_cloudnumber,
        "merge_ccs_area": mcs_merge_ccsarea,
        "split_ccs_area": mcs_split_ccsarea,
    }
    var_attrs = {
        "mcs_duration": {
            "long_name": "Duration of MCS stage",
            "units": "unitless",
            "comments": "Multiply by time_resolution_hour to convert to physical units",
        },
        "mcs_status": {
            "long_name": "Flag indicating the status of MCS based on Tb. 1 = Yes, 0 = No",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "ccs_area": {
            "long_name": "Area of cold cloud shield",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
        "merge_cloudnumber": {
            "long_name": "Cloud numbers that merge into MCS",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "split_cloudnumber": {
            "long_name": "Cloud numbers that split from MCS",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "merge_ccs_area": {
            "long_name": "Cold cloud shield area that merge into MCS",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
        "split_ccs_area": {
            "long_name": "Cold cloud shield area that split from MCS",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
    }

    # Create mergers/splits coordinates
    mergers_dimname = "mergers"
    mergers_coord = np.arange(0, nmaxmerge)

    # Define output variable dictionary
    varlist = {}
    for key, value in var_dict.items():
        if value.ndim == 1:
            varlist[key] = ([tracks_dimname], value, var_attrs[key])
        if value.ndim == 2:
            varlist[key] = ([tracks_dimname, times_dimname], value, var_attrs[key])
        if value.ndim == 3:
            varlist[key] = ([tracks_dimname, times_dimname, mergers_dimname], value, var_attrs[key])
    # Define coordinate list
    coordlist = {
        tracks_dimname: ([tracks_dimname], tracks_coord),
        times_dimname: ([times_dimname], times_coord),
        mergers_dimname: ([mergers_dimname], mergers_coord),
    }
    # Define extra variable Dataset
    ds_vars = xr.Dataset(varlist, coords=coordlist)

    # Merge Datasets
    dsout = xr.merge([dsout, ds_vars], compat="override", combine_attrs="no_conflicts")
    # Update global attributes
    dsout.attrs["Title"] = "Statistics of each MCS track"
    dsout.attrs["MCS_duration_hr"] = duration_thresh
    dsout.attrs["MCS_area_km^2"] = mcs_tb_area_thresh
    dsout.attrs["Created_on"] = time.ctime(time.time())


    ###########################################################################
    # Write statistics to netcdf file

    # Delete file if it already exists
    if os.path.isfile(statistics_outfile):
        os.remove(statistics_outfile)

    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in dsout.data_vars}

    # Write to netcdf file
    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(statistics_outfile, 'ab').close()
    dsout.to_netcdf(path=statistics_outfile, mode="w",
                    format="NETCDF4", unlimited_dims=tracks_dimname, encoding=encoding)
    logger.info(f"{statistics_outfile}")

    return statistics_outfile


def identify_mcs_tracks(
        trackstat_corearea, 
        trackstat_coldarea, 
        ntracks_all, 
        mcs_tb_area_thresh,
        timegap,
        time_resolution, 
        duration_thresh,
        max_trackduration,
        fillval, 
        logger,
        basetime,
        calendar="standard",
):
    """
    Identify tracks that meet MCS criteria based on area and duration thresholds.
    
    Args:
        trackstat_corearea: numpy sparse array
            Core area for each track and time
        trackstat_coldarea: numpy sparse array
            Cold area for each track and time
        ntracks_all: int
            Total number of tracks to check
        mcs_tb_area_thresh: float
            Area threshold for MCS cold cloud shield
        timegap: float
            Largest number of time steps from one time to the next in one period: 1 joins only consecutive times
        time_resolution: float
            Time resolution of the data
        duration_thresh: float
            Minimum duration required for MCS classification
        max_trackduration: int
            Maximum track duration
        fillval: int
            Fill value for missing data
        logger: object
            Logger object for messages
        basetime: numpy sparse array
            Epoch time [s] for each track and time: hours without data are gaps
        calendar: string (default: 'standard')
            'standard' or 'noleap' (ft_utilities.get_calendar)
        
    Returns:
        tuple: (trackidx_mcs, trackid_nonmcs, mcstype, mcsstatus)
            trackidx_mcs: list
                Indices of tracks classified as MCS
            trackid_nonmcs: list
                Indices of tracks not classified as MCS
            mcstype: ndarray
                Array indicating MCS type for each track
            mcsstatus: ndarray
                2D array of MCS status for each track and time
    """
    trackidx_mcs = []
    trackid_nonmcs = []

    mcstype = np.zeros(ntracks_all, dtype=np.int16)
    mcsstatus = np.full((ntracks_all, max_trackduration), fillval, dtype=np.int16)

    logger.debug(f"Total number of tracks to check: {ntracks_all}")
    for nt in range(0, ntracks_all):
        # Get data for a given track
        track_corearea = trackstat_corearea[nt, :].data
        # Get CCS area
        track_ccsarea = trackstat_corearea[nt, :].data + trackstat_coldarea[nt, :].data

        # Remove fill values
        track_corearea = track_corearea[
            (~np.isnan(track_corearea)) & (track_corearea != 0)
        ]
        # Time step of every entry (hours without data are gaps)
        track_steps = time_steps(basetime[nt, :].data, time_resolution, calendar)
        track_steps = track_steps[~np.isnan(track_ccsarea)]
        track_ccsarea = track_ccsarea[~np.isnan(track_ccsarea)]

        # Must have a cold core
        if np.shape(track_corearea)[0] != 0 and np.nanmax(track_corearea > 0):

            # Cold cloud shield area requirement
            iccs = np.array(np.where(track_ccsarea > mcs_tb_area_thresh))[0, :]
            nccs = len(iccs)

            # Find continuous times
            groups = np.split(iccs, np.where(np.diff(track_steps[iccs]) > timegap)[0] + 1)
            nbreaks = len(groups)

            # System may have multiple periods satisfying area and duration requirements
            # Loop over each period
            if len(iccs) > 0:
                for t in range(0, nbreaks):
                    # Duration requirement
                    # Duration length should be group's last step - first step + 1
                    duration_group = np.multiply(
                        (track_steps[groups[t][-1]] - track_steps[groups[t][0]] + 1), time_resolution
                    )
                    if duration_group >= duration_thresh:
                        mcstype[nt] = 1
                        mcsstatus[nt, groups[t][:]] = 1
                        trackidx_mcs = np.append(trackidx_mcs, nt)
                    else:
                        # Size requirement met but too short of a period
                        trackid_nonmcs = np.append(trackid_nonmcs, nt)

            else:
                # Size requirement not met
                trackid_nonmcs = np.append(trackid_nonmcs, nt)
                
    return trackidx_mcs, trackid_nonmcs, mcstype, mcsstatus


def identify_merge_split_clouds(
    nmcs, 
    mcstracknumbers, 
    end_merge_tracknumber, 
    start_split_tracknumber,
    trackstat_lifetime,
    merge_duration,
    split_duration,
    trackidx_mcs,
    cloudnumbers,
    basetime,
    track_status,
    trackstat_corearea,
    trackstat_coldarea,
    max_trackduration,
    nmaxmerge,
    fillval,
    fillval_f,
    logger
):
    """
    Identify small cloud systems that merge into or split from MCSs.
    
    Args:
        nmcs: int
            Number of MCSs identified
        mcstracknumbers: ndarray
            Track numbers of identified MCSs (1-based)
        end_merge_tracknumber: ndarray
            Track numbers that other tracks merge into at their end
        start_split_tracknumber: ndarray
            Track numbers that other tracks split from at their start
        trackstat_lifetime: ndarray
            Lifetime of each track in physical time units
        merge_duration: float
            Maximum duration for merging tracks to be considered "small"
        split_duration: float
            Maximum duration for splitting tracks to be considered "small"
        trackidx_mcs: ndarray
            Indices of tracks classified as MCS (0-based)
        cloudnumbers: sparse array
            Cloud numbers for each track and time
        basetime: sparse array
            Base time for each track and time
        track_status: sparse array
            Status for each track and time
        trackstat_corearea: sparse array
            Core area for each track and time
        trackstat_coldarea: sparse array
            Cold area for each track and time
        max_trackduration: int
            Maximum track duration
        nmaxmerge: int
            Maximum number of merging/splitting tracks to store
        fillval: int
            Fill value for integer data
        fillval_f: float
            Fill value for floating-point data
        logger: Logger
            Logger object for messages
            
    Returns:
        tuple: (mcs_merge_cloudnumber, mcs_merge_status, mcs_merge_ccsarea,
                mcs_split_cloudnumber, mcs_split_status, mcs_split_ccsarea)
            Arrays containing information about merging and splitting clouds
    """
    # Initialize arrays for merging and splitting clouds
    mcs_merge_cloudnumber = np.full((nmcs, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    mcs_merge_status = np.full((nmcs, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    mcs_merge_ccsarea = np.full((nmcs, max_trackduration, nmaxmerge), fillval_f, dtype=np.float32)
    mcs_split_cloudnumber = np.full((nmcs, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    mcs_split_status = np.full((nmcs, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    mcs_split_ccsarea = np.full((nmcs, max_trackduration, nmaxmerge), fillval_f, dtype=np.float32)

    # Loop through each MCS and link small clouds merging in
    for imcs in np.arange(0, nmcs):
        # Find tracks that end as merging with the MCS
        mergetrack_idx = np.where(end_merge_tracknumber == mcstracknumbers[imcs])[0]
        if len(mergetrack_idx) > 0:
            # Isolate merge tracks that have short duration
            mergetrack_idx = mergetrack_idx[trackstat_lifetime[mergetrack_idx] < merge_duration]

            # Make sure the merge tracks are not MCS
            mergetrack_idx = mergetrack_idx[np.isin(mergetrack_idx, trackidx_mcs, invert=True)]
            if len(mergetrack_idx) > 0:
                # Get data for merging tracks
                mergingcloudnumber = cloudnumbers[mergetrack_idx, :].data
                mergingbasetime = basetime[mergetrack_idx, :].data
                mergingstatus = track_status[mergetrack_idx, :].data
                mergingccsarea = trackstat_corearea[mergetrack_idx, :].data +\
                                trackstat_coldarea[mergetrack_idx, :].data

                # Get MCS basetime
                imcsbasetime = basetime[int(mcstracknumbers[imcs])-1, :].data

                # Loop through each timestep in the MCS track
                for t in np.arange(0, len(imcsbasetime)):
                    # Find merging cloud times that match current MCS track time
                    timematch = np.where(mergingbasetime == imcsbasetime[int(t)])[0]
                    nmergers = len(timematch)
                    if nmergers > 0:
                        # Find the smaller value between the two
                        # to make sure it fits into the array
                        nmergers_sav = np.min([nmergers, nmaxmerge])
                        mcs_merge_cloudnumber[imcs, int(t), 0:nmergers_sav] = mergingcloudnumber[timematch[0:nmergers_sav]]
                        mcs_merge_status[imcs, int(t), 0:nmergers_sav] = mergingstatus[timematch[0:nmergers_sav]]
                        mcs_merge_ccsarea[imcs, int(t), 0:nmergers_sav] = mergingccsarea[timematch[0:nmergers_sav]]
                        if (nmergers > nmaxmerge):
                            logger.warning(f'WARNING: nmergers ({nmergers}) > nmaxmerge ({nmaxmerge}), ' + \
                                'only partial merge clouds are saved.')
                            logger.warning(f'MCS track index: {imcs}')
                            logger.warning(f'Increase nmaxmerge to avoid this WARNING.')

        # Find tracks that split from the MCS
        splittrack_idx = np.where(start_split_tracknumber == mcstracknumbers[imcs])[0]
        if len(splittrack_idx) > 0:
            # Isolate split tracks that have short duration
            splittrack_idx = splittrack_idx[trackstat_lifetime[splittrack_idx] < split_duration]

            # Make sure the split tracks are not MCS
            splittrack_idx = splittrack_idx[np.isin(splittrack_idx, trackidx_mcs, invert=True)]
            if len(splittrack_idx) > 0:
                # Get data for split tracks
                splittingcloudnumber = cloudnumbers[splittrack_idx, :].data
                splittingbasetime = basetime[splittrack_idx, :].data
                splittingstatus = track_status[splittrack_idx, :].data
                splittingccsarea = trackstat_corearea[splittrack_idx, :].data +\
                                trackstat_coldarea[splittrack_idx, :].data

                # Get MCS basetime
                imcsbasetime = basetime[int(mcstracknumbers[imcs]) - 1, :].data

                # Loop through each timestep in the MCS track
                for t in np.arange(0, len(imcsbasetime)):
                    # Find splitting cloud times that match current MCS track time
                    timematch = np.where(splittingbasetime == imcsbasetime[int(t)])[0]
                    nspliters = len(timematch)
                    if nspliters > 0:
                        # Find the smaller value between the two
                        # to make sure it fits into the array
                        nspliters_sav = np.min([nspliters, nmaxmerge])
                        mcs_split_cloudnumber[imcs, int(t), 0:nspliters_sav] = splittingcloudnumber[timematch[0:nspliters_sav]]
                        mcs_split_status[imcs, int(t), 0:nspliters_sav] = splittingstatus[timematch[0:nspliters_sav]]
                        mcs_split_ccsarea[imcs, int(t), 0:nspliters_sav] = splittingccsarea[timematch[0:nspliters_sav]]
                        if (nspliters > nmaxmerge):
                            logger.warning(f'WARNING: nspliters ({nspliters}) > nmaxmerge ({nmaxmerge}), ' + \
                                'only partial split clouds are saved.')
                            logger.warning(f'MCS track index: {imcs}')
                            logger.warning(f'Increase nmaxmerge to avoid this WARNING.')
    
    return (
        mcs_merge_cloudnumber,
        mcs_merge_status,
        mcs_merge_ccsarea,
        mcs_split_cloudnumber,
        mcs_split_status,
        mcs_split_ccsarea
    )