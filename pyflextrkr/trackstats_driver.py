"""
Step 4: calculate the statistics of the tracks and write them as sparse, dense or row-based files.
"""
import numpy as np
import xarray as xr
from netCDF4 import chartostring
from scipy.sparse import csr_matrix
import os
import shutil
import sys
import time
import copy
import gc
import logging
import dask
from pyflextrkr.trackstats_func import calc_stats_singlefile, adjust_mergesplit_numbers, get_track_startend_status
from pyflextrkr.ft_utilities import get_pixel_area, get_mean_pixel_length

def trackstats_driver(config):
    """
    Calculate statistics of track features.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        trackstats_outfile: string
            Track statistics file name.
    """

    logger = logging.getLogger(__name__)

    logger.info('Calculating track statistics')

    # Get values from config dictionary
    tracknumbers_filebase = config["tracknumbers_filebase"]
    trackstats_filebase = config["trackstats_filebase"]
    trackstats_sparse_filebase = config["trackstats_sparse_filebase"]
    startdate = config["startdate"]
    enddate = config["enddate"]
    tracking_outpath = config["tracking_outpath"]
    stats_path = config["stats_outpath"]
    duration_range = config["duration_range"]
    duration_range_auto_update = config.get("duration_range_auto_update", False)
    duration_range_round_base  = config.get("duration_range_round_base", 10)
    run_parallel = config["run_parallel"]
    fillval = config["fillval"]
    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    remove_shorttracks = config["remove_shorttracks"]
    trackstats_dense_netcdf = config["trackstats_dense_netcdf"]
    stats_format = config.get("stats_format", "dense")
    if stats_format not in ("dense", "rows"):
        raise ValueError(f"stats_format must be 'dense' or 'rows', not {stats_format!r}")
    feature_type = config.get("feature_type", None)
    fillval_f = np.nan

    #Get PBC condition
    pbc_direction = config.get('pbc_direction', "none")
    # domain_max = config.get('domain_max', "none")
    pbc_max_domain_fraction = config.get('pbc_max_domain_fraction', 0.5)

    # Set output filename
    trackstats_outfile = f"{stats_path}{trackstats_filebase}{startdate}_{enddate}.nc"
    trackstats_rows_outfolder = f"{stats_path}{trackstats_filebase}{startdate}_{enddate}.rows"
    trackstats_sparse_outfile = f"{stats_path}{trackstats_sparse_filebase}{startdate}_{enddate}.nc"

    # Load track data
    logger.debug("Loading tracknumbers data")
    cloudtrack_file = f"{stats_path}{tracknumbers_filebase}{startdate}_{enddate}.nc"
    ds = xr.open_dataset(cloudtrack_file,
                         mask_and_scale=False,
                         decode_times=False,
                         concat_characters=True)
    numtracks = ds["ntracks"]
    cloudidfiles = ds["cloudid_files"].values
    nfiles = ds.sizes["nfiles"]
    tracknumbers = ds["track_numbers"].squeeze()
    trackreset = ds["track_reset"].squeeze()
    tracksplit = ds["track_splitnumbers"].squeeze()
    trackmerge = ds["track_mergenumbers"].squeeze()
    trackstatus = ds["track_status"].squeeze()
    ds.close()

    # import pdb; pdb.set_trace()

    # Read one cloudid file to get domain & coordinates information
    fname = chartostring(cloudidfiles[0]).item()
    dspix = xr.open_dataset(f"{tracking_outpath}{fname}")

    # Get 2D lat/lon coordinates
    latitude = dspix["latitude"].values
    longitude = dspix["longitude"].values
    dy = np.median(np.diff(latitude[:,0]))
    dx = np.median(np.diff(longitude[0,:]))
    nx = dspix.sizes["lon"]
    ny = dspix.sizes["lat"]
    if feature_type == "radar_cells":
        # Get x, y coordinates, and convert units from [m] to [km]
        # Positions of radar cells are calculated in [km] in calc_stats_singlefile
        x_coords = dspix["x"] / 1000.
        y_coords = dspix["y"] / 1000.
    dspix.close()
    # TODO: @laurapaccini: here is where we can convert domain fraction thresholds to absolute distance thresholds

    if pbc_direction != 'none':
        if feature_type == "radar_cells":
            thresh_x = pbc_max_domain_fraction*len(x_coords)
            thresh_y = pbc_max_domain_fraction*len(y_coords)
        else:
            thresh_x = pbc_max_domain_fraction*nx*dx
            thresh_y = pbc_max_domain_fraction*ny*dy

    #########################################################################################
    # loop over files. Calculate statistics and organize matrices by tracknumber and cloud
    logger.info(f"Total number of files to process: {nfiles}")
    logger.debug("Looping over pixel files and calculating feature statistics")
    t0_files = time.time()

    results = []

    # Serial
    if run_parallel == 0:
        for nf in range(0, nfiles):
            result = calc_stats_singlefile(
                tracknumbers[nf, :],
                cloudidfiles[nf],
                trackstatus[nf, :],
                trackmerge[nf, :],
                tracksplit[nf, :],
                trackreset[nf, :],
                config,
            )
            results.append(result)

        # Serial
        final_result = results

    # Parallel
    elif run_parallel >= 1:
        for nf in range(0, nfiles):
            result = dask.delayed(calc_stats_singlefile)(
                tracknumbers[nf, :],
                cloudidfiles[nf],
                trackstatus[nf, :],
                trackmerge[nf, :],
                tracksplit[nf, :],
                trackreset[nf, :],
                config,
            )
            results.append(result)

        # Trigger dask computation
        final_result = dask.compute(*results)
        from dask.distributed import wait       # only the parallel mode needs the `distributed` package (the CI environment has none)
        wait(final_result)

    else:
        sys.exit('Valid parallelization flag not provided.')


    #########################################################################################
    # Create arrays to store output
    logger.info(f"trackstats: per-file statistics of {nfiles} files done in {(time.time() - t0_files) / 60.0:.2f} min")
    logger.debug("Collecting track statistics")
    t0_collect = time.time()

    max_trackduration = int(max(duration_range))
    numtracks = int(numtracks.item())

    # Make a variable list and get attributes from one of the returned dictionaries
    # Loop over each return results till one that is not None. A file without tracks returns the tuple (None, None), so the
    # dictionary (first entry) is tested: a first frame without features used to fail here although later frames had tracks.
    counter = 0
    var_names = None
    while counter < nfiles:
        if final_result[counter] is not None and final_result[counter][0] is not None:
            var_names = list(final_result[counter][0].keys())
            # Get variable attributes
            var_attrs = final_result[counter][1]
            break
        counter += 1
    if var_names is None:
        # No file has a tracked feature (a period or a small domain without features): nothing to collect. Write an empty
        # sparse file (zero tracks) so that the files of the later steps exist and the run ends cleanly instead of failing here.
        logger.warning(f"trackstats: none of the {nfiles} files has a tracked feature, writing an empty trackstats file")
        write_empty_trackstats_sparse(config, trackstats_sparse_outfile)
        return trackstats_outfile
    # Drop variables from the list
    var_names.remove("uniquetracknumbers")
    var_names.remove("numtracks")

    # Sparse array indices
    tracks_idx_varname = f"{tracks_dimname}_indices"
    times_idx_varname = f"{times_dimname}_indices"
    # Create a dictionary with variable name as key, and output arrays as values
    out_dict = {
        "track_duration": np.zeros(numtracks, dtype=np.int32),
    }
    # Create a matching dictionary for variable attributes
    out_dict_attrs = {
        "track_duration": {
            "long_name": "Duration of each track",
            "units": "unitless",
            "comments": "Multiply by time_resolution_hour to convert to physical units",
        },
    }
    # Variables that should be int type
    var_names_int = ["cloudnumber",
                     "track_status",
                     "track_interruptions",
                     "merge_tracknumbers",
                     "split_tracknumbers",
                     "ncells"]
    # Loop over variable list to create the dictionary entry
    for ivar in var_names:
        out_dict[ivar] = np.array([])
        out_dict_attrs[ivar] = var_attrs[ivar]

    # Per-file pieces of the variables and of the row/col indices: concatenated once after the loop (concatenating onto the
    # growing arrays at every file copies everything again each time: 6 s for 1,189 files, 5.6 min for a month and 13 h for a
    # year of 105,000 files). The empty float array in front gives the same dtype as the file-by-file concatenation did.
    pieces = {ivar: [] for ivar in var_names}
    row_pieces, col_pieces = [], []

    # Collect results
    for nf in range(0, nfiles):
        # Get the return results for this pixel file
        # The result is a tuple: (out_dict, out_dict_attrs)
        # The first entry is the dictionary containing the variables
        iResult = final_result[nf][0]
        if iResult is not None:
            # unique tracknumbers in the current file
            tracknumbertmp = iResult["uniquetracknumbers"] - 1
            # number of tracks in the current file
            numtrackstmp = iResult["numtracks"]

            # Record the current length of the track by adding 1
            out_dict["track_duration"][tracknumbertmp] = (
                    out_dict["track_duration"][tracknumbertmp] + 1
            )

            itracklength = out_dict["track_duration"][tracknumbertmp]
            # Keep the values of this file
            for ivar in var_names:
                pieces[ivar].append(iResult[ivar])
            # row, column indices for sparse matrix (row:tracks, col:times)
            # Collect all entries unconditionally; filtering happens after the
            # auto-update check so that max_trackduration is already final.
            row_pieces.append(tracknumbertmp)
            col_pieces.append(itracklength - 1)

    # Assign the values of all files to the output dictionary
    for ivar in var_names:
        out_dict[ivar] = np.concatenate([np.array([])] + pieces[ivar])
    row_idx = np.concatenate([np.array([])] + row_pieces).astype(int)
    col_idx = np.concatenate([np.array([])] + col_pieces).astype(int)

    logger.info(f"trackstats: collecting the per-file results took {(time.time() - t0_collect) / 60.0:.2f} min")

    #########################################################################################
    # Check data max duration against config set up
    data_max_trackduration = np.nanmax(out_dict["track_duration"])
    if data_max_trackduration > max_trackduration:
        if duration_range_auto_update:
            # Round up to the nearest multiple of duration_range_round_base
            new_max = int(
                np.ceil(data_max_trackduration / duration_range_round_base)
                * duration_range_round_base
            )
            logger.warning(
                f"Max track duration in data ({data_max_trackduration}) exceeds "
                f"'duration_range' max ({max_trackduration}). "
                f"Auto-updating max_trackduration: {max_trackduration} -> {new_max} "
                f"(rounded up to nearest {duration_range_round_base})."
            )
            max_trackduration = new_max
            # Propagate the updated value back into config so that downstream
            # functions called in the same run (e.g. identifymcs) see the
            # correct max_trackduration when they read duration_range.
            config["duration_range"] = [min(duration_range), max_trackduration]
        else:
            logger.critical(f"WARNING: Max track duration in data ({data_max_trackduration}) " +
                            f"exceeds 'duration_range' ({duration_range}) in the config file!")
            logger.critical(f"This would cause missing statistics in long-lived tracks!")
            logger.critical(f"Increase 'duration_range' in the config file, or set "
                            f"'duration_range_auto_update: True' to allow automatic expansion.")
            logger.critical(f"Tracking will now exit.")
            sys.exit()

    # Filter row/col indices and variable data to the (possibly updated) max_trackduration.
    # This is the single, correct filtering point — data was collected unconditionally above.
    valid_mask = col_idx < max_trackduration
    for ivar in var_names:
        out_dict[ivar] = out_dict[ivar][valid_mask]
    row_idx = row_idx[valid_mask].astype(int)
    col_idx = col_idx[valid_mask].astype(int)

    # Convert 2D variables to sparse arrays
    row_col_ind = (row_idx, col_idx)
    shape_2d = (numtracks, max_trackduration)
    for ivar in var_names:
        if ivar not in var_names_int:
            if ivar == "base_time":
                out_dict[ivar] = csr_matrix(
                    (out_dict[ivar], row_col_ind), shape=shape_2d, dtype=np.float64,
                )
            else:
                out_dict[ivar] = csr_matrix(
                    (out_dict[ivar], row_col_ind), shape=shape_2d, dtype=np.float32,
                )
        else:
            out_dict[ivar] = csr_matrix(
                (out_dict[ivar], row_col_ind), shape=shape_2d, dtype=np.int32,
            )

    t1_files = (time.time() - t0_files) / 60.0
    logger.info(f"trackstats: files stage + collect + sparse arrays took {t1_files:.2f} min")
    logger.debug("Finish collecting track statistics")

    trackidx_all = np.arange(0, len(out_dict["track_duration"]))


    #########################################################################################
    # Record starting and ending status
    logger.debug("Getting starting and ending status")
    t0_status = time.time()

    out_dict, out_dict_attrs = get_track_startend_status(
        out_dict, out_dict_attrs, fillval, max_trackduration)

    t1_status = (time.time() - t0_status) / 60.0
    logger.info(f"trackstats: start/end status took {t1_status:.2f} min")
    logger.debug("Starting and ending status done")

    #########################################################################################
    # Remove short duration tracks
    if remove_shorttracks == 1:
        logger.debug("Removing short duration tracks")
        gc.collect()

        # Find tracks that have positive duration
        trackidx_hascloud = np.where(out_dict["track_duration"] > 0)[0]
        # Tracks that are not starting from a split, or ending in a merge
        mask_notmergesplit = np.logical_and(
            (out_dict['start_split_cloudnumber'] == fillval),
            (out_dict['end_merge_cloudnumber'] == fillval),
        )
        # Tracks that are shorter than the minimum duration
        mask_shortduration = out_dict["track_duration"] < min(duration_range)
        # Track indices that are short and not a merge or split
        # These tracks have no meaningful use
        trackidx_remove = np.where(mask_notmergesplit & mask_shortduration)[0]
        # Get track indices that exclude these short tracks
        trackidx_notshort = trackidx_all[~np.isin(trackidx_all, trackidx_remove)]

        # Find the track indices in both arrays
        trackidx_keep = np.intersect1d(trackidx_hascloud, trackidx_notshort)
        # Keep these tracks for all variables in the output dictionary
        numtracks = len(trackidx_keep)
        for ivar in out_dict.keys():
            if out_dict[ivar].ndim == 1:
                out_dict[ivar] = out_dict[ivar][trackidx_keep]
            elif out_dict[ivar].ndim == 2:
                out_dict[ivar] = out_dict[ivar][trackidx_keep, :]

    else:
        numtracks = len(out_dict["track_duration"])
        trackidx_keep = trackidx_all

    if numtracks == 0:
        # No track is left (every track was shorter than the minimum duration: a period or a small domain without features
        # has only the one-file tracks that gettracks gives the extra, unlinked cloud of each file). Write an empty sparse file
        # and end here; the merger/split correction below cannot work on zero tracks.
        logger.warning("trackstats: no track is left after removing the short tracks, writing an empty trackstats file")
        write_empty_trackstats_sparse(config, trackstats_sparse_outfile)
        return trackstats_outfile

    #########################################################################################
    # Correct merger and split cloud numbers
    logger.debug("Correcting mergers and splits")
    t0_ms = time.time()

    adjusted_out_mergenumber, \
    adjusted_out_splitnumber = adjust_mergesplit_numbers(
        out_dict["merge_tracknumbers"].data,
        out_dict["split_tracknumbers"].data,
        trackidx_keep,
        fillval,
    )

    # Get the row/col indices by converting 'base_time' to COO format
    row_out = out_dict['base_time'].tocoo().row
    col_out = out_dict['base_time'].tocoo().col

    # Convert adjusted merge/split number to sparse arrays
    # and update the dictionary
    row_col_ind = (row_out, col_out)
    shape_2d = (numtracks, max_trackduration)
    out_dict["merge_tracknumbers"] = csr_matrix(
        (adjusted_out_mergenumber, row_col_ind), shape=shape_2d, dtype=np.int32,
    )
    out_dict["split_tracknumbers"] = csr_matrix(
        (adjusted_out_splitnumber, row_col_ind), shape=shape_2d, dtype=np.int32,
    )
    t1_ms = (time.time() - t0_ms) / 60.0
    logger.info(f"trackstats: merge/split correction took {t1_ms:.2f} min")
    logger.debug("Merge and split adjustments done")

    #########################################################################################
    # Record starting and ending status again
    # because the tracknumbers have been adjusted
    out_dict, out_dict_attrs = get_track_startend_status(
        out_dict, out_dict_attrs, fillval, max_trackduration)

    #########################################################################################
    # Prepare to write output file
    # Add tracks/times indices to output dictionary
    out_dict[tracks_idx_varname] = row_out
    out_dict[times_idx_varname] = col_out
    out_dict_attrs[tracks_idx_varname] = {
        "long_name": "Tracks indices for constructing sparse array",
    }
    out_dict_attrs[times_idx_varname] = {
        "long_name": "Times indices for constructing sparse array",
    }

    #########################################################################################
    # Adjust lat,lon positions for PBC
    if pbc_direction != 'none':
        adjust_positions_for_tracks(out_dict, thresh_x,thresh_y, pbc_max_domain_fraction, feature_type)
        # Add attributes for the new variable
        out_dict_attrs['pbc_flag'] = {
            "long_name": "Flag indicating if position adjustment was applied due to PBC",
            "units": "unitless",
            "comments": "1: adjustment applied, 0: no adjustment",
        }

    # Write dense netCDF or row-table output file
    if trackstats_dense_netcdf == 1:
        t0_write = time.time()
        if stats_format == "rows":
            write_trackstats_rows(config, fillval, fillval_f,
                                  max_trackduration, numtracks, out_dict, out_dict_attrs, row_out, col_out,
                                  times_dimname, times_idx_varname, tracks_dimname, tracks_idx_varname,
                                  trackstats_rows_outfolder)
            logger.info(f"trackstats: row tables written in {(time.time() - t0_write) / 60.0:.2f} min")
        else:
            write_trackstats_dense(config, fillval, fillval_f,
                                   max_trackduration, numtracks, out_dict, out_dict_attrs, times_dimname,
                                   times_idx_varname, tracks_dimname, tracks_idx_varname, trackstats_outfile)
            logger.info(f"trackstats: dense file written in {(time.time() - t0_write) / 60.0:.2f} min")

    # Write sparse arrays output file
    t0_write = time.time()
    write_trackstats_sparse(config, numtracks, out_dict_attrs, out_dict, row_out, tracks_dimname,
                            trackstats_sparse_outfile)
    logger.info(f"trackstats: sparse file written in {(time.time() - t0_write) / 60.0:.2f} min")
    # import pdb; pdb.set_trace()
    return trackstats_rows_outfolder if (trackstats_dense_netcdf == 1 and stats_format == "rows") else trackstats_outfile


def adjust_positions_for_tracks(out_dict, thresh_x,thresh_y, pbc_max_domain_fraction, feature_type):
    """
    Adjust mean latitude and longitude for tracks to ensure continuity
    across periodic boundaries, while preserving sparse matrix structure.

    Args:
        out_dict: dictionary 
            Dictionary containing the output variables with tracks and times.
        thresh_x, thresh_y: float
            The maximum value for each axis of the domain.
        pbc_max_domain_fraction: float
            Fraction of the domain to determine the threshold for adjustment.
        feature_type: string
            Name of feature type.

    Returns:
        None. Modifies out_dict in-place, adding a 'pbc_flag' variable (int).
    """
    # Define variable names based on the feature type
    # if feature_type == 'tb_pf' or feature_type == 'generic' or feature_type == 'coldpool':
        # variable_names = ['meanlat', 'meanlon']
    if feature_type == 'radar_cells':
        variable_names = [
            'core_meanlat', 'core_meanlon', 'core_mean_y', 'core_mean_x',
            'cell_meanlat', 'cell_meanlon', 'cell_mean_y', 'cell_mean_x'
        ]
    elif feature_type == 'radar_feature':
        # mean_x/mean_y and x/y_weightedcentroid are projected [km] positions,
        # not lat/lon-like, and are intentionally left out here (same
        # limitation as radar_cells' core_mean_x/y use of pixel-count
        # thresholds against km values - not PBC-unwrapped for this type).
        variable_names = [
            'meanlat', 'meanlon', 'lat_weightedcentroid', 'lon_weightedcentroid',
        ]
    else:
        variable_names = ['meanlat', 'meanlon']
    
    overall_flag = None  # Will accumulate the overall flag (dense array) here.

    for var_name in variable_names:
        # Get the sparse matrix for the variable
        sparse_matrix = out_dict[var_name]
        data = sparse_matrix.data.copy()
        indices = sparse_matrix.indices
        indptr = sparse_matrix.indptr

        # Decide which threshold to use based on the variable name.
        var_lower = var_name.lower()
        if ('lon' in var_lower) or ('x' in var_lower):
            thresh = thresh_x
        elif ('lat' in var_lower) or ('y' in var_lower):
            thresh = thresh_y
        else:
            thresh = thresh_x  # Default case.
        
        # Adjust positions for the variable and collect adjustment flags
        adjustment_flags = adjust_sparse_positions(data, indptr, thresh, pbc_max_domain_fraction)
        
        # Reconstruct the sparse matrix with adjusted data
        out_dict[var_name] = csr_matrix((data, indices, indptr), shape=sparse_matrix.shape)

        # Accumulate overall flag (logical OR across variables)
        if overall_flag is None:
            overall_flag = adjustment_flags.copy()
        else:
            overall_flag = np.logical_or(overall_flag, adjustment_flags)
    
    # Add the pbc_flag to out_dict as int32
    out_dict['pbc_flag'] = overall_flag.astype(np.int32)


def adjust_sparse_positions(data, indptr, thresh, pbc_max_domain_fraction):
    """
    Adjust the positions in the sparse data array in-place to ensure continuity
    across periodic boundaries.

    Args:
        data: np.ndarray()
            Non-zero data values of the sparse matrix.
        indptr: np.ndarray()
            Index pointer array for the sparse matrix.
        thresh: float
            The maximum value for each axis of the domain.
        pbc_max_domain_fraction: float
            Fraction of the domain to determine the threshold for adjustment.

    Returns:
        adjustment_flag: np.ndarray()
            1D array of flags per track indicating if adjustment was made.
    """
    num_tracks = len(indptr) - 1
    adjustment_flag = np.zeros(num_tracks, dtype=bool)  # Initialize adjustment flags

    for i in range(num_tracks):
        start = indptr[i]
        end = indptr[i + 1]
        if start >= end:
            continue  # No data for this track
        # Every stored value is a position (the matrix has no entry where a track has no cloud): a value of exactly 0 is the equator, the
        # Greenwich meridian or the origin of an idealized domain, a missing position is NaN
        track_values = data[start:end]
        # Adjust positions and collect adjustment flag
        adjusted_values, adjustment_made = adjust_position_continuous_simple(track_values, thresh, pbc_max_domain_fraction)
        # Update the data array in-place
        data[start:end] = adjusted_values
        # Record the adjustment flag for this track
        adjustment_flag[i] = adjustment_made
    return adjustment_flag

def adjust_position_continuous_simple(values, thresh, pbc_max_domain_fraction):
    """
    Adjust positions in a 1D array to ensure continuity across periodic boundaries.

    Each value is compared with the last valid adjusted value before it, also across missing values (NaN), so that a crossing back during a
    gap takes its offset back. (Before 2026-12 a value next to a NaN was not compared: the offset of an earlier crossing stayed on after
    the gap, the next crossing added another one, and the positions were several domain sizes away.)

    Args:
        values: np.ndarray()
            Array of position values for a track.
        thresh: float
            The maximum value for each axis of the domain.
        pbc_max_domain_fraction: float
            Fraction of the domain to determine the threshold for adjustment.

    Returns:
        adjusted_values: np.array()
            Adjusted position values (may exceed domain_max).
        adjustment_made: bool
            True if any adjustments were made, False otherwise.
    """
    adjusted_values = np.copy(values)
    adjustment_made = False  # Initialize adjustment flag

    last = None   # index of the last valid value
    # Loop over the valid values: compare each with the one before it
    for i in np.flatnonzero(~np.isnan(values)):
        previous, last = last, i
        if previous is None:
            continue
        diff = adjusted_values[i] - adjusted_values[previous]
        if diff > thresh:
            adjusted_values[i:] -= thresh/pbc_max_domain_fraction
            adjustment_made = True  # Adjustment was made
        elif diff < -thresh:
            adjusted_values[i:] += thresh/pbc_max_domain_fraction
            adjustment_made = True  # Adjustment was made
            
    return adjusted_values, adjustment_made


def write_empty_trackstats_sparse(config, trackstats_sparse_outfile):
    """
    Write a sparse trackstats file without tracks (for a period in which no file has a tracked feature).

    It has the variables that the steps after trackstats read first (track_duration, the merge / split links and the two index
    variables of the sparse layout), all of length zero.

    Args:
        config: dictionary
            Config parameters (tracks_dimname, times_dimname).
        trackstats_sparse_outfile: string
            Output file name.
    """
    tracks_dimname = config["tracks_dimname"]
    sparse_dimname = "sparse_index"
    empty = np.zeros(0, dtype=np.int32)
    ds = xr.Dataset(
        {
            "track_duration": ([tracks_dimname], empty),
            "end_merge_tracknumber": ([tracks_dimname], empty),
            "start_split_tracknumber": ([tracks_dimname], empty),
            f"{tracks_dimname}_indices": ([sparse_dimname], empty),
            f"{config['times_dimname']}_indices": ([sparse_dimname], empty),
        },
        coords={tracks_dimname: np.zeros(0, dtype=np.int64), sparse_dimname: np.zeros(0, dtype=np.int64)},
        attrs={"Title": "Track statistics (sparse): no tracked feature in this period"},
    )
    if os.path.isfile(trackstats_sparse_outfile):
        os.remove(trackstats_sparse_outfile)
    ds.to_netcdf(trackstats_sparse_outfile, mode="w", format="NETCDF4", unlimited_dims=[tracks_dimname, sparse_dimname])


def write_trackstats_sparse(config, numtracks, out_dict_attrs, out_dict, row_out, tracks_dimname,
                            trackstats_sparse_outfile):
    """
    Write sparse array format track statistics to netCDF file.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        numtracks: int
            Number of tracks.
        out_dict_attrs: dictionary
            Output variable attributes dictionary.
        out_dict: dictionary
            Output variables dictionary.
        row_out: np.array
            Sparse array row indices.
        tracks_dimname: string
            Tracks dimension name.
        trackstats_sparse_outfile: string
            Output trackstats netCDF filename.

    Returns:
        None.
    """
    logger = logging.getLogger(__name__)
    logger.debug("Writing trackstats netcdf (sparse) ... ")
    # Delete file if it already exists
    if os.path.isfile(trackstats_sparse_outfile):
        os.remove(trackstats_sparse_outfile)

    # Flatten the sparse arrays in the output dictionary
    for ivar in out_dict.keys():
        if out_dict[ivar].ndim == 2:
            out_dict[ivar] = out_dict[ivar].data

    sparse_dimname = 'sparse_index'
    varlist = {}
    # Define output variable dictionary
    for key, value in out_dict.items():
        # For 1D variables
        if value.size == numtracks:
            varlist[key] = ([tracks_dimname], value, out_dict_attrs[key])
        # For sparse 2D variables
        if value.size == len(row_out):
            varlist[key] = ([sparse_dimname], value, out_dict_attrs[key])
    # Define coordinate list
    coordlist = {
        tracks_dimname: ([tracks_dimname], np.arange(0, numtracks)),
        sparse_dimname: ([sparse_dimname], np.arange(0, len(row_out))),
    }
    # Compute pixel length statistics for metadata
    _pixel_area = get_pixel_area(config)
    if np.ndim(_pixel_area) >= 2:
        _pixel_lengths = np.sqrt(_pixel_area.ravel())
        pixel_length_km_stats = np.array([
            np.nanmean(_pixel_lengths),
            np.nanmedian(_pixel_lengths),
            np.nanmin(_pixel_lengths),
            np.nanmax(_pixel_lengths),
        ])
    else:
        _pl = np.sqrt(float(_pixel_area))
        pixel_length_km_stats = np.array([_pl, _pl, _pl, _pl])

    # Define global attributes
    gattrlist = {
        "Title": 'Statistics of each track',
        "Institution": 'Pacific Northwest National Laboratory',
        "Contact": 'Zhe Feng, zhe.feng@pnnl.gov',
        "Created_on": time.ctime(time.time()),
        # "source": config["datasource"],
        # "description": config["datadescription"],
        "startdate": config["startdate"],
        "enddate": config["enddate"],
        "timegap_hour": config["timegap"],
        "time_resolution_hour": config["datatimeresolution"],
        "pixel_radius_km": config["pixel_radius"],
        "pixel_length_km_stats": pixel_length_km_stats,
        "pixel_length_km_stats_description": "Pixel length [mean, median, min, max] in km",
    }
    # Define output Xarray dataset
    dsout = xr.Dataset(varlist, coords=coordlist, attrs=gattrlist)
    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in dsout.data_vars}
    # Write to netcdf file
    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(trackstats_sparse_outfile, 'ab').close()
    dsout.to_netcdf(path=trackstats_sparse_outfile,
                    mode='w',
                    format='NETCDF4',
                    unlimited_dims=tracks_dimname,
                    encoding=encoding)
    logger.info(trackstats_sparse_outfile)
    return


def write_trackstats_dense(config, fillval, fillval_f,
                           max_trackduration, numtracks, out_dict, out_dict_attrs, times_dimname,
                           times_idx_varname, tracks_dimname, tracks_idx_varname, trackstats_outfile):
    """
    Write dense array format track statistics to netCDF file.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        fillval: int
            Fill value for int type variables.
        fillval_f: float
            Fill value for float type variables.
        max_trackduration: int
            Maximum track duration.
        numtracks: int
            Number of tracks.
        out_dict: dictionary
            Output variables dictionary.
        out_dict_attrs: dictionary
            Output variable attributes dictionary.
        times_dimname: string
            Times dimension name.
        times_idx_varname: string
            Times indices variable name.
        tracks_dimname: string
            Tracks dimension name.
        tracks_idx_varname: string
            Tracks indices variable name.
        trackstats_outfile: string
            Output trackstats netCDF filename.

    Returns:
        None.
    """
    logger = logging.getLogger(__name__)
    logger.debug("Writing trackstats netcdf (dense) ... ")
    # Delete file if it already exists
    if os.path.isfile(trackstats_outfile):
        os.remove(trackstats_outfile)

    # Create a deep copy of the sparse matrix dictionary
    out_dict_dense = copy.deepcopy(out_dict)

    # Convert the sparse arrays to dense arrays
    for ivar in out_dict_dense.keys():
        if out_dict_dense[ivar].ndim == 2:
            out_dict_dense[ivar] = out_dict_dense[ivar].toarray()
    # Remove the tracks/times indices variables
    out_dict_dense.pop(tracks_idx_varname, None)
    out_dict_dense.pop(times_idx_varname, None)

    # Create a dense mask for no feature
    mask = out_dict_dense['base_time'] == 0

    varlist = {}
    # Define output variable dictionary
    for key, value in out_dict_dense.items():
        if value.ndim == 1:
            varlist[key] = ([tracks_dimname], value, out_dict_attrs[key])
        if value.ndim == 2:
            # Replace missing values based on variable type
            if isinstance(value[0, 0], np.floating):
                value[mask] = fillval_f
            else:
                value[mask] = fillval
            varlist[key] = ([tracks_dimname, times_dimname], value, out_dict_attrs[key])
    # Define coordinate list
    coordlist = {
        tracks_dimname: ([tracks_dimname], np.arange(0, numtracks)),
        times_dimname: ([times_dimname], np.arange(0, max_trackduration)),
    }
    # Compute pixel length statistics for metadata
    _pixel_area = get_pixel_area(config)
    if np.ndim(_pixel_area) >= 2:
        _pixel_lengths = np.sqrt(_pixel_area.ravel())
        pixel_length_km_stats = np.array([
            np.nanmean(_pixel_lengths),
            np.nanmedian(_pixel_lengths),
            np.nanmin(_pixel_lengths),
            np.nanmax(_pixel_lengths),
        ])
    else:
        _pl = np.sqrt(float(_pixel_area))
        pixel_length_km_stats = np.array([_pl, _pl, _pl, _pl])

    # Define global attributes
    gattrlist = {
        "Title": 'Statistics of each track',
        "Institution": 'Pacific Northwest National Laboratory',
        "Contact": 'Zhe Feng, zhe.feng@pnnl.gov',
        "Created_on": time.ctime(time.time()),
        # "source": config["datasource"],
        # "description": config["datadescription"],
        "startdate": config["startdate"],
        "enddate": config["enddate"],
        "timegap_hour": config["timegap"],
        "time_resolution_hour": config["datatimeresolution"],
        "pixel_radius_km": config["pixel_radius"],
        "pixel_length_km_stats": pixel_length_km_stats,
        "pixel_length_km_stats_description": "Pixel length [mean, median, min, max] in km",
    }
    # Define output Xarray dataset
    dsout = xr.Dataset(varlist, coords=coordlist, attrs=gattrlist)
    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in dsout.data_vars}
    # Write to netcdf file
    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(trackstats_outfile, 'ab').close()
    dsout.to_netcdf(path=trackstats_outfile,
                    mode='w',
                    format='NETCDF4',
                    unlimited_dims=tracks_dimname,
                    encoding=encoding)
    logger.info(trackstats_outfile)
    return


def write_trackstats_rows(config, fillval, fillval_f,
                          max_trackduration, numtracks, out_dict, out_dict_attrs, row_out, col_out,
                          times_dimname, times_idx_varname, tracks_dimname, tracks_idx_varname,
                          trackstats_rows_outfolder):
    """
    Write track statistics directly from sparse CSR matrices to row-based Parquet tables (stats_format: rows)
    without materializing dense [numtracks, max_trackduration] arrays.

    The tables and metadata match rowstats.dense_to_rows(write_trackstats_dense(...)) exactly.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        fillval: int
            Fill value of the integer variables.
        fillval_f: float
            Fill value of the float variables.
        max_trackduration: int
            Length of the times dimension.
        numtracks: int
            Number of tracks.
        out_dict: dictionary
            Variables: 1D arrays [tracks] and sparse matrices [tracks, times].
        out_dict_attrs: dictionary
            Attributes of the variables.
        row_out: np.ndarray
            Row (track) of each entry.
        col_out: np.ndarray
            Column (time) of each entry.
        times_dimname: string
            Name of the times dimension.
        times_idx_varname: string
            Name of the times index variable.
        tracks_dimname: string
            Name of the tracks dimension.
        tracks_idx_varname: string
            Name of the tracks index variable.
        trackstats_rows_outfolder: string
            Row table folder to write (replaced if it exists).

    Returns:
        None
    """
    from pyflextrkr.rowstats import TableBuilder, write_rows

    logger = logging.getLogger(__name__)
    logger.debug("Writing trackstats row tables ... ")

    # Compute pixel length statistics for metadata (identical to write_trackstats_dense)
    _pixel_area = get_pixel_area(config)
    if np.ndim(_pixel_area) >= 2:
        _pixel_lengths = np.sqrt(_pixel_area.ravel())
        pixel_length_km_stats = np.array([
            np.nanmean(_pixel_lengths),
            np.nanmedian(_pixel_lengths),
            np.nanmin(_pixel_lengths),
            np.nanmax(_pixel_lengths),
        ])
    else:
        _pl = np.sqrt(float(_pixel_area))
        pixel_length_km_stats = np.array([_pl, _pl, _pl, _pl])

    gattrlist = {
        "Title": 'Statistics of each track',
        "Institution": 'Pacific Northwest National Laboratory',
        "Contact": 'Zhe Feng, zhe.feng@pnnl.gov',
        "Created_on": time.ctime(time.time()),
        "startdate": config["startdate"],
        "enddate": config["enddate"],
        "timegap_hour": config["timegap"],
        "time_resolution_hour": config["datatimeresolution"],
        "pixel_radius_km": config["pixel_radius"],
        "pixel_length_km_stats": pixel_length_km_stats,
        "pixel_length_km_stats_description": "Pixel length [mean, median, min, max] in km",
    }

    duration = out_dict["track_duration"]
    nentries = int(duration.sum())
    bt_indptr = out_dict["base_time"].indptr
    builder = TableBuilder(
        duration,
        max_trackduration,
        tracks_dim=tracks_dimname,
        times_dim=times_dimname,
        global_attrs=gattrlist,
    )

    skip_keys = {tracks_idx_varname, times_idx_varname}
    for key, value in out_dict.items():
        if key in skip_keys:
            continue
        if value.ndim == 1:
            builder.add_track_var(key, value, out_dict_attrs[key])
        elif value.ndim == 2:
            if value.nnz == nentries and np.array_equal(value.indptr, bt_indptr):
                flat = value.data
            else:
                flat = np.asarray(value[row_out, col_out]).ravel().astype(value.dtype)
            fill = fillval_f if np.issubdtype(flat.dtype, np.floating) else fillval
            builder.add_entry_var(key, flat, out_dict_attrs[key], fill=fill)

    if os.path.isdir(trackstats_rows_outfolder):
        shutil.rmtree(trackstats_rows_outfolder)
    write_rows(builder.build(), trackstats_rows_outfolder)
    logger.info(trackstats_rows_outfolder)
    return
