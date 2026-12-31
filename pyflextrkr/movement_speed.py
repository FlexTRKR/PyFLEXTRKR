"""
Step 9 of MCS tracking: movement of the tracked features by cross-correlation between two times.
"""
from __future__ import division, print_function
import sys
import os
import time
import shutil
import logging
import numpy as np
from netCDF4 import Dataset
import xarray as xr
from scipy.signal import fftconvolve
import dask
from pyflextrkr.ft_utilities import subset_files_timerange, load_grid_latlon, compute_grid_step_vectors

def movement_speed(
        config,
        trackstats_filebase=None,
        trackstats_outfilebase=None,
        pixelpath_basename=None,
        pixeltracking_filebase=None,
        in_place=False,
        sets=None,
):
    """
    Calculate movement speed using pixel level tracked feature.

    Args:
        config: dictionary
            Dictionary containing config parameters.
        trackstats_filebase: string, default=None
            Input track statistics file basename.
        trackstats_outfilebase: string, default=None
            Output track statistics file basename.
        pixelpath_basename: string, default=None,
            Pixel-level files base path name.
            If None, pixeltracking_outpath defaults to config["pixeltracking_outpath"].
            Otherwise, pixeltracking_outpath is constructed using the config info:
                f'{config["root_path"]}/{pixelpath_basename}/{config["startdate"]}_{config["enddate"]}/'
        pixeltracking_filebase=None, default=None
            Pixel-level file basename.
            If None, defaults to config["pixeltracking_filebase"].
        in_place: bool, default=False
            True: the variables are added to the input file (trackstats_outfilebase is the same as trackstats_filebase).
        sets: list of strings, default=None
            Prefixes of the movements to calculate ("" and "ccs_"); None: all of movement_sets(config).

    Returns:
        statistics_outfile: string
            MCS track statistics file name.
    """

    stats_outpath = config["stats_outpath"]
    startdate = config["startdate"]
    enddate = config["enddate"]
    start_basetime = config["start_basetime"]
    end_basetime = config["end_basetime"]
    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    run_parallel = config["run_parallel"]
    feature_type = config["feature_type"]
    pixel_radius = config["pixel_radius"]
    area_method = config.get("area_method", "fixed")
    lag = config["lag_for_speed"]
    max_speed_thresh = config["max_speed_thresh"]
    get_speed_max_nan_pair_fraction(config)         # a value outside 0-1 stops the step now, not after the pairs were computed

    logger = logging.getLogger(__name__)
    logger.info('Calculating movement speed using pixel-level tracked feature')

    # Set trackstats file basenames
    if trackstats_filebase is None:
        trackstats_filebase = config["mcsrobust_filebase"]
    if trackstats_outfilebase is None:
        trackstats_outfilebase = config["mcsfinal_filebase"]
    # Set pixel file path and basename
    if pixelpath_basename is None:
        pixeltracking_outpath = config["pixeltracking_outpath"]
    else:
        pixeltracking_outpath = f'{config["root_path"]}/{pixelpath_basename}/{config["startdate"]}_{config["enddate"]}/'
    if pixeltracking_filebase is None:
        pixeltracking_filebase = config["pixeltracking_filebase"]

    # Stats file name
    # if 'tb_pf' in feature_type:
    # Robust MCS track stats filename
    statistics_file = f"{stats_outpath}{trackstats_filebase}{startdate}_{enddate}.nc"
    # Output MCS track stats filename
    statistics_outfile = f"{stats_outpath}{trackstats_outfilebase}{startdate}_{enddate}.nc"

    # Identify pixel files to process
    filelist, \
    files_basetime, \
    files_datestring, \
    files_timestring = subset_files_timerange(pixeltracking_outpath,
                                              pixeltracking_filebase,
                                              start_basetime,
                                              end_basetime)
    nfiles = len(filelist)
    logger.info(f"Total number of files to process: {nfiles}")

    # Open stats file to get maximum number of storms to track.
    ds_stats = xr.open_dataset(statistics_file,
                               mask_and_scale=False,
                               decode_times=False)
    ntracks = ds_stats.sizes[tracks_dimname]
    ntimes = ds_stats.sizes[times_dimname]
    tracks_coord = ds_stats.coords[tracks_dimname].data
    times_coord = ds_stats.coords[times_dimname].data
    # Only the first time of each track is needed (aligns the movement values to the track times)
    stats_start_basetime = ds_stats.variables['base_time'][:, 0].values
    ds_stats.close()

    # Make file pairs: the files `lag` steps apart, nfiles - lag pairs (nfiles - 1 for lag 1)
    filepairs = list(zip(filelist[0:-lag], filelist[lag::]))


    # Movement of every set (the default field, and the cloud shield with speed_ccs) of the measured tracks of every file pair
    new_variables, new_attrs = {}, {}
    for prefix, set_config in movement_sets(config, sets):
        results = []
        # Serial
        if run_parallel == 0:
            for ifile in range(len(filepairs)):
                results.append(movement_of_feature_fft(filepairs[ifile], ntracks, set_config, sparse=True))
            final_result = results
        # Parallel
        elif run_parallel >= 1:
            from dask.distributed import wait       # only the parallel mode needs the `distributed` package (the CI environment has none)
            for ifile in range(len(filepairs)):
                results.append(dask.delayed(movement_of_feature_fft)(filepairs[ifile], ntracks, set_config, sparse=True))
            final_result = dask.compute(*results)
            wait(final_result)
        else:
            sys.exit('Valid parallelization flag not provided')

        # Feature pairs without a measurable movement (NaN lag): counted, recorded in the output, the step stops above the limit
        n_pairs_measured, n_pairs_nan = count_unmeasurable_pairs(final_result, config)

        # Movement of the measured tracks of every file pair -> [tracks, times] arrays aligned to the track times.
        # (Only the few hundred tracks that are measured in a pair are kept, never an array over all pairs and tracks.)
        tracks_movement = align_movement_to_tracks(final_result, stats_start_basetime, ntimes, lag)

        # Put the movement variables in an Xarray Dataset consistent with track statistics, interpolate over high movement speeds
        ds_set = define_movement_dataset(tracks_movement, lag, times_coord, times_dimname, tracks_coord, tracks_dimname)
        ds_set = filter_interp_speed(ds_set, config)
        # Components of the speed, after the filter
        u, v = speed_components(ds_set["movement_speed"].values, ds_set["movement_theta"].values)
        for name, values in (("movement_u", u), ("movement_v", v)):
            ds_set[name] = ((tracks_dimname, times_dimname), values, movement_component_attrs()[name])
        new_variables.update({prefix + name: set_attrs(ds_set[name], prefix) for name in ds_set.data_vars})
        new_attrs.update({f"{prefix}speed_pairs_measured": n_pairs_measured, f"{prefix}speed_pairs_without_movement": n_pairs_nan})
    ds_vars_filt = xr.Dataset(new_variables)
    ds_vars_filt.attrs.update(movement_global_attrs(config))

    ###########################################################################
    # Write statistics to netcdf file: a copy of the input statistics file with the movement variables added.
    # (Merging the movement variables with the opened input and writing the result would read every variable of the
    # input into memory: 180 GB for a month of 240,000 tracks.)
    if in_place:
        # Add the variables to the input file (its times beyond the end of a track have no movement)
        from pyflextrkr.motion_steps import add_variables
        with Dataset(statistics_file) as ds:
            inside = np.arange(ntimes)[None, :] < np.ma.filled(ds["track_duration"][:], 0).astype(np.int64)[:, None]
        add_variables(statistics_file, {name: (var.values[inside], var.attrs) for name, var in ds_vars_filt.data_vars.items()},
                      {**ds_vars_filt.attrs, **new_attrs, "max_speed_thresh": max_speed_thresh}, tracks_dimname, times_dimname)
        logger.info(f"{statistics_file}")
        return statistics_file
    if statistics_file == statistics_outfile:
        logger.critical(f"The input and output statistics files are the same ({statistics_file}). Tracking will now exit.")
        sys.exit()

    # Delete file if it already exists
    if os.path.isfile(statistics_outfile):
        os.remove(statistics_outfile)
    shutil.copyfile(statistics_file, statistics_outfile)

    # Update global attributes
    ds_vars_filt.attrs["Created_on"] = time.ctime(time.time())
    ds_vars_filt.attrs["max_speed_thresh"] = max_speed_thresh
    ds_vars_filt.attrs.update(new_attrs)

    # Set encoding/compression for the new variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in ds_vars_filt.data_vars}

    # Append to the copy (the dimensions and their coordinates are in the file already)
    ds_vars_filt.drop_vars([tracks_dimname, times_dimname], errors="ignore").to_netcdf(
        path=statistics_outfile, mode="a", format="NETCDF4", encoding=encoding)
    logger.info(f"{statistics_outfile}")

    return statistics_outfile



def movement_sets(config, prefixes=None):
    """
    The movements that the step calculates: that of track_field_for_speed, and with speed_ccs: True a second one of the cloud shield. In wind
    shear the rain and the anvil move differently, so each has its own.

    Args:
        config: dictionary
            Config parameters. speed_ccs (default False); ccs_track_number_for_speed (cloudtracknumber), ccs_field_for_speed (tb): mask and
            field of the cloud shield; cloudtb_cloud (261 K): the correlation uses cloudtb_cloud - Tb, which is largest at the coldest tops.
        prefixes: list of strings, default=None
            Only these ("" and "ccs_"); None: all.

    Returns:
        sets: list of tuples (prefix of the variable names, config for movement_of_feature_fft)
    """
    sets = [("", config)]
    if config.get("speed_ccs", False):
        sets.append(("ccs_", dict(config, track_number_for_speed=config.get("ccs_track_number_for_speed", "cloudtracknumber"),
                                  track_field_for_speed=config.get("ccs_field_for_speed", "tb"),
                                  speed_field_maximum=float(config.get("cloudtb_cloud", 261.0)))))
    return [s for s in sets if prefixes is None or s[0] in prefixes]


def speed_components(speed, theta):
    """
    Components of the movement speed.

    Args:
        speed: np.array
            Movement speed [m/s].
        theta: np.array
            Direction [degrees], 0: northward, 90: eastward; NaN without movement.

    Returns:
        u, v: np.array(float32)
            Eastward and northward speed [m/s]; 0 for a speed of 0.
    """
    angle = np.radians(np.where(speed == 0, 0.0, theta))
    return (speed * np.sin(angle)).astype(np.float32), (speed * np.cos(angle)).astype(np.float32)


def movement_component_attrs():
    """
    Attributes of movement_u and movement_v.

    Returns:
        attrs: dictionary
            {variable name: attributes}.
    """
    return {"movement_u": {"long_name": "East-West component of movement speed", "units": "m/s", "_FillValue": np.nan},
            "movement_v": {"long_name": "North-South component of movement speed", "units": "m/s", "_FillValue": np.nan}}


def set_attrs(variable, prefix):
    """
    The variable with the name of the cloud shield in its long_name, for the set with the prefix ccs_.

    Args:
        variable: xr.DataArray or dictionary of attributes
        prefix: string
            Prefix of the set.

    Returns:
        variable: the same type, unchanged for the prefix "".
    """
    if not prefix:
        return variable
    attrs = dict(variable if isinstance(variable, dict) else variable.attrs)
    attrs["long_name"] += " of the cold cloud shield"
    return attrs if isinstance(variable, dict) else variable.assign_attrs(attrs)


def movement_of_feature_fft(
        filepairs,
        ntracks,
        config,
        optimize_sub_array=True,
        sparse=False,
):
    """
    Calculate movement of tracked features.

    Only the tracks that have at least min_size_thresh_for_speed pixels in both files are measured (a few hundred
    of the tracks of a month); the other tracks have NaN. A measured track without a defined correlation peak has NaN as well, it is
    logged, and count_unmeasurable_pairs counts it (with sparse=True such a track is in track_index and has a NaN lag). That is the case when
    its bounding box is empty (it occupies a single row or column of the grid in both files) and when the largest values of the correlation
    map are tied (no pixel above the 99.5 % quantile).

    Args:
        filepairs: tuple
            Pairs of pixel file names.
        ntracks: int
            Number of tracks.
        config: dictionary
            Dictionary containing config parameters.
        optimize_sub_array: boolean
            Flag to subset each tracked feature from the full image.
        sparse: boolean
            False (default): return arrays over all ntracks tracks. True: return only the measured tracks.

    Returns:
        sparse=False: (y_lag, x_lag, time_lag, base_time, pixel_length_per_feature)
        sparse=True: (track_index, y_lag, x_lag, time_lag, base_time, pixel_length) for the measured tracks
        y_lag: np.array
            Movement magnitude in y-direction.
        x_lag: np.array
            Movement magnitude in x-direction.
        time_lag: float
            Time difference between two pixel files.
        base_time: float
            Base time for the first pixel file.
        pixel_length: np.array
            Conversion from pixels to km of every track.
            area_method 'fixed': pixel_radius [km], one value per track.
            area_method 'latlon': the mean grid step vectors of the feature [km per grid step], shape [tracks, 4] with the columns
            x_east, x_north, y_east, y_north (see get_feature_grid_step).
    """

    tracknumber = config["track_number_for_speed"]
    track_field = config["track_field_for_speed"]
    min_size_thresh = config["min_size_thresh_for_speed"]
    pixel_radius = config["pixel_radius"]
    area_method = config.get("area_method", "fixed")
    # Parameters for handling perdiodic boundary condition
    pbc_direction = config.get("pbc_direction", "none")
    max_feature_frac_x = 0.95   # Max fraction of domain size for a feature in x-direction
    max_feature_frac_y = 0.95   # Max fraction of domain size for a feature in y-direction

    # Load the latitude/longitude of the grid to convert the movement of each feature from pixels to km
    if area_method == "latlon":
        lat2d, lon2d = load_grid_latlon(config["grid_area_file"])
    else:
        lat2d, lon2d = None, None

    logger = logging.getLogger(__name__)
    logger.debug("Starting Storm File: %s" % filepairs[0])
    sys.stdout.flush()

    dset1 = Dataset(filepairs[0], 'r')
    dset2 = Dataset(filepairs[1], 'r')
    y_lag = np.full(ntracks, np.nan)
    x_lag = np.full(ntracks, np.nan)
    # Per-feature conversion from pixels to km
    if lat2d is not None:
        pixel_length_per_feature = np.full((ntracks, 4), np.nan)
    else:
        pixel_length_per_feature = np.full(ntracks, pixel_radius)

    # Get minimum size of feature from pixel files
    min_cloud_size = np.minimum(get_pixel_size_of_clouds(dset1, ntracks, tracknumber),
                                get_pixel_size_of_clouds(dset2, ntracks, tracknumber))
    # Get tracknumber and field values
    tracknumber_1 = dset1.variables[tracknumber][:].squeeze()
    tracknumber_2 = dset2.variables[tracknumber][:].squeeze()
    field_1 = dset1.variables[track_field][:].squeeze()
    field_2 = dset2.variables[track_field][:].squeeze()
    # Brightness temperature: how much colder than the maximum, so that the coldest tops weigh most (missing values: NaN, replaced below)
    if config.get("speed_field_maximum") is not None:
        field_1, field_2 = (np.maximum(config["speed_field_maximum"] - np.ma.filled(f.astype(np.float64), np.nan), 0.0) for f in (field_1, field_2))
    # Get dimensions of data
    ydim, xdim = np.shape(field_1)
    if lat2d is not None and lat2d.shape != (ydim, xdim):
        raise ValueError(f"The grid of {config['grid_area_file']} {lat2d.shape} is not the one of the pixel files {(ydim, xdim)}")

    # Loop over the tracks that are big enough in both files
    measured = np.where(min_cloud_size >= min_size_thresh)[0]
    for track_number in measured:
        # In pixel mask files, track number need to +1
        # track indices start from 0, pixel mask track numbers start from 1
        track_number_pix = track_number + 1
        if optimize_sub_array:
            # Subset array to only contain the current track mask area
            # Calculate size of bounding box
            ymin, ymax, xmin, xmax = get_bounding_box_for_fft(tracknumber_1, tracknumber_2, track_number_pix)
            masked_field_1 = field_1[ymin:ymax, xmin:xmax].copy()
            masked_field_2 = field_2[ymin:ymax, xmin:xmax].copy()

            # Replace data outside of the current track mask area or NaN with 0
            masked_field_1[tracknumber_1[ymin:ymax, xmin:xmax] != track_number_pix] = 0
            masked_field_1[np.isnan(masked_field_1)] = 0

            masked_field_2[tracknumber_2[ymin:ymax, xmin:xmax] != track_number_pix] = 0
            masked_field_2[np.isnan(masked_field_2)] = 0

            # Check feature boundary span
            # If boundary span > X fraction of domain, and periodic boundary condition is set,
            # roll the data such that the feature does not span across the domain boundary
            if (((xmax - xmin) >= xdim * max_feature_frac_x) or \
                ((ymax - ymin) >= ydim * max_feature_frac_y)) and \
                (pbc_direction != 'none'):
                # Combine non-zero pixels from both time steps to detect
                # which boundaries the feature crosses.
                masked_fields = (np.abs(masked_field_1) > 0) | (np.abs(masked_field_2) > 0)
                # Sub-array dimensions; indices are 0-based within the sub-box.
                sub_ydim, sub_xdim = masked_fields.shape
                occ_y, occ_x = np.where(masked_fields)
                # Gap-based boundary detection:
                # The largest gap in sorted occupied indices > 50% of the
                # sub-array span indicates the feature wraps across that edge.
                # The shift amount is chosen so the right/top cluster rolls
                # to the left/bottom, compacting the feature away from the border.
                sorted_x = np.sort(np.unique(occ_x))
                gap_x = np.diff(sorted_x)
                max_gap_x_idx = np.argmax(gap_x) if len(gap_x) > 0 else 0
                if len(gap_x) > 0 and gap_x[max_gap_x_idx] > sub_xdim * 0.5:
                    shift_x_right = sub_xdim - int(sorted_x[max_gap_x_idx + 1])
                else:
                    shift_x_right = 0
                sorted_y = np.sort(np.unique(occ_y))
                gap_y = np.diff(sorted_y)
                max_gap_y_idx = np.argmax(gap_y) if len(gap_y) > 0 else 0
                if len(gap_y) > 0 and gap_y[max_gap_y_idx] > sub_ydim * 0.5:
                    shift_y_top = sub_ydim - int(sorted_y[max_gap_y_idx + 1])
                else:
                    shift_y_top = 0
                # Roll both sub-arrays by the detected shifts so the
                # feature is compact and does not straddle the boundary.
                masked_field_1 = np.roll(masked_field_1, (shift_y_top, shift_x_right), axis=(0, 1))
                masked_field_2 = np.roll(masked_field_2, (shift_y_top, shift_x_right), axis=(0, 1))
        else:
            masked_field_1 = field_1.copy()
            masked_field_2 = field_2.copy()

            # Replace data outside of the current track mask area or NaN with 0
            masked_field_1[tracknumber_1 != track_number_pix] = 0
            masked_field_1[np.isnan(masked_field_1)] = 0

            masked_field_2[tracknumber_2 != track_number_pix] = 0
            masked_field_2[np.isnan(masked_field_2)] = 0

        # Flip the second image, do an FFT convolution
        result = fftconvolve(masked_field_1, masked_field_2[::-1, ::-1], mode='same')

        # An empty correlation map (a track that occupies a single row or column of the grid in both files has a bounding box
        # without a row or column) has no peak: the movement can not be measured. The lags keep their NaN (the value of every
        # track that is not measured), the track is logged and counted by count_unmeasurable_pairs, and the next track follows.
        # (Before this check np.quantile of the empty map stopped the whole step with an IndexError.)
        if result.size == 0:
            logger.warning(f"No movement measurable for track {track_number} (empty bounding box of the mask): "
                           f"{os.path.basename(filepairs[0])} -> {os.path.basename(filepairs[1])}")
            continue

        # Get the index with max value (highest correlation)
        # then reshape it to 2D to get x, y index

        # ALTERNATIVE No. 1
        peak = np.where(result>np.quantile(result, .995))
        if peak[0].size == 0:
            # No pixel is strictly above the 99.5 % quantile: the largest values of the map are tied (a constant map, or a plateau at the
            # maximum, which happens for a field that is constant over blocks of pixels, e.g. a model regridded from a coarse grid), so
            # the peak position is not defined. The mean of the empty selection would be NaN and its cast to int a huge number (a huge lag
            # that max_speed_thresh removes and the filter interpolates, with a direction of exactly 45 degrees). The lags keep their NaN,
            # the pair is logged and counted by count_unmeasurable_pairs, and the next track follows.
            logger.warning(f"No movement measurable for track {track_number} (no pixel above the 99.5 % quantile of the correlation map, "
                           f"tied maximum): {os.path.basename(filepairs[0])} -> {os.path.basename(filepairs[1])}")
            continue
        y_step, x_step = np.apply_along_axis(np.mean, 1, np.asarray(peak)).round(0).astype('int')

        y_dim, x_dim = np.shape(masked_field_1)
        # Get the relative position from the center of the image
        # This is the movement in x, y direction
        y_lag[track_number] = np.floor(y_dim/2) - y_step
        x_lag[track_number] = np.floor(x_dim/2) - x_step

        # Mean distance of one grid step in x and in y over the pixels of the feature at both times
        if lat2d is not None:
            if not optimize_sub_array:
                ymin, ymax, xmin, xmax = 0, ydim, 0, xdim
            feat_mask = (
                (tracknumber_1[ymin:ymax, xmin:xmax] == track_number_pix) |
                (tracknumber_2[ymin:ymax, xmin:xmax] == track_number_pix)
            )
            # (the track numbers are masked arrays if they have missing values: those are not pixels of the feature)
            pixel_length_per_feature[track_number] = get_feature_grid_step(lat2d, lon2d, np.ma.filled(feat_mask, False), ymin, xmin)

    # Get time difference between the file pair (respecting non-standard calendars such as noleap)
    from pyflextrkr.ft_utilities import elapsed_seconds, get_calendar
    t1 = float(dset1.variables['time'][0])
    t2 = float(dset2.variables['time'][0])
    time_lag = float(elapsed_seconds(t2, t1, calendar=get_calendar(config)))
    base_time = dset1.variables['time'][0].copy()

    dset1.close()
    dset2.close()
    if sparse:
        return (measured, y_lag[measured], x_lag[measured], time_lag, base_time,
                pixel_length_per_feature[measured])
    return y_lag, x_lag, time_lag, base_time, pixel_length_per_feature


def get_feature_grid_step(lat2d, lon2d, feature_mask, ymin, xmin):
    """
    Mean distance towards the east and north of one grid step in x and one grid step in y, over the pixels of a feature.

    Args:
        lat2d: np.array, shape [y, x]
            Latitude of the pixels of the full domain [degrees].
        lon2d: np.array, shape [y, x]
            Longitude of the pixels of the full domain [degrees].
        feature_mask: np.array(bool), shape of the bounding box of the feature
            True for the pixels of the feature.
        ymin: int
            First row of the bounding box in the full domain.
        xmin: int
            First column of the bounding box in the full domain.

    Returns:
        grid_step: np.array, shape [4]
            x_east, x_north, y_east, y_north [km per grid step]; NaN if no pixel of the feature has a valid latitude/longitude.
    """
    ny, nx = feature_mask.shape
    # One more pixel on each side (where the domain has one), so the differences at the edges of the box are centered as well
    y0, x0 = max(ymin - 1, 0), max(xmin - 1, 0)
    box = (slice(y0, ymin + ny + 1), slice(x0, xmin + nx + 1))
    vectors = compute_grid_step_vectors(lat2d[box], lon2d[box])
    # Vectors of the pixels of the feature [4, pixels], without the ones with missing latitude/longitude
    values = vectors[:, ymin - y0:ymin - y0 + ny, xmin - x0:xmin - x0 + nx][:, feature_mask]
    values = values[:, np.isfinite(values).all(axis=0)]
    if values.shape[1] == 0:
        return np.full(4, np.nan)
    return values.mean(axis=1)


def get_pixel_size_of_clouds(
        dataset,
        ntracks,
        tracknumber,
):
    """
    Calculate pixel size of each identified cloud in the file.

    Args:
        dataset: Dataset
            netcdf Dataset
        ntracks: int
            Largest track number of the file.
        tracknumber: string
            variable that contains pixel level values.

    Returns:
        counts: array_like
            Pixel size of every cloud in file. Cloud 0 is stored at 0.
    """
    storm_sizes = np.zeros(ntracks + 1)

    track, counts = np.unique(dataset.variables[tracknumber][:], return_counts=True)
    storm_sizes[track] = counts
    # storm_sizes[0] = 0
    # Remove the first value (background, which is not storm)
    storm_sizes = storm_sizes[1:]
    return storm_sizes


def get_bounding_box_for_fft(in1, in2, track_number):
    """
    Given two masks and a track number, calculate the maximum bounding box to fit both

    Args:
        in1: np.array
            First mask array
        in2: np.array
            Second mask array
        track_number: int
            Track number for masking.

    Returns:
        ymin, ymax, xmin, xmax: int
            Bounding box x, y indices.
    """

    a = in1 == track_number
    b = in2 == track_number

    rows = np.any(a, axis=1)
    cols = np.any(a, axis=0)
    rmin1, rmax1 = np.where(rows)[0][[0, -1]]
    cmin1, cmax1 = np.where(cols)[0][[0, -1]]

    rows = np.any(b, axis=1)
    cols = np.any(b, axis=0)
    rmin2, rmax2 = np.where(rows)[0][[0, -1]]
    cmin2, cmax2 = np.where(cols)[0][[0, -1]]

    ymin = min(rmin1, rmin2)
    ymax = max(rmax1, rmax2)
    xmin = min(cmin1, cmin2)
    xmax = max(cmax1, cmax2)
    return ymin, ymax, xmin, xmax

def get_speed_max_nan_pair_fraction(config):
    """
    Largest share of the measured feature pairs that may have no measurable movement (config key speed_max_nan_pair_fraction).

    Args:
        config: dictionary
            Config parameters. speed_max_nan_pair_fraction: float between 0 and 1; 0: the step stops if any pair has no
            measurable movement, 1: it never stops. Default (key missing or null): 0.05.

    Returns:
        fraction: float
            The limit, between 0 and 1. A value outside that range raises a ValueError.
    """
    value = config.get("speed_max_nan_pair_fraction", None)
    if value is None:
        return 0.05
    fraction = float(value)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"speed_max_nan_pair_fraction must be between 0 and 1, it is {value}")
    return fraction


def count_unmeasurable_pairs(results, config):
    """
    Count the feature pairs without a measurable movement and stop the step if there are too many.

    A feature pair (one track in two pixel files) was measured if the track is in the result of the file pair
    (movement_of_feature_fft with sparse=True) and has no movement if its lag is NaN (empty bounding box or tied maximum of the correlation, see there). A few such
    pairs are a corner case; a large share means that the pixel files or the precipitation field are not consistent.

    Args:
        results: list of tuples
            One per file pair: (track_index, y_lag, x_lag, time_lag, base_time, pixel_length), movement_of_feature_fft with sparse=True.
        config: dictionary
            Config parameters (speed_max_nan_pair_fraction, see get_speed_max_nan_pair_fraction).

    Returns:
        n_measured: int
            Number of feature pairs that were measured.
        n_nan: int
            Number of them without a measurable movement.
    """
    logger = logging.getLogger(__name__)
    limit = get_speed_max_nan_pair_fraction(config)
    n_measured = int(sum(len(r[0]) for r in results))
    n_nan = int(sum(np.count_nonzero(np.isnan(np.asarray(r[1], dtype=float))) for r in results))
    share = n_nan / n_measured if n_measured > 0 else 0.0
    logger.info(f"Feature pairs measured: {n_measured:,}; without a measurable movement: {n_nan:,} ({100 * share:.4f} %), "
                f"limit speed_max_nan_pair_fraction: {limit}")
    if n_nan > limit * n_measured:
        raise RuntimeError(f"{n_nan:,} of {n_measured:,} measured feature pairs ({100 * share:.2f} %) have no measurable movement, "
                           f"more than speed_max_nan_pair_fraction = {limit}: the pixel files or the precipitation field are "
                           f"inconsistent (tracks in a single row or column of the grid, or correlation maps with a tied maximum?); raise the limit only if this is expected")
    return n_measured, n_nan


def offset_to_speed(x, y, time_lag):
    """
    Return normalized speed assuming uniform grid.

    Args:
        x: np.array
            Movement in x-direction.
        y: np.array
            Movement in y-direction.
        time_lag: np.array
            Time lag of each file pair: one value per row for 2-D x and y [pairs, tracks],
            one value per element (same shape as x) for 1-D x and y.

    Returns:
        r_mag: np.array
            Movement magnitude.
        r_dir: np.array
            Movement direction.
        r_speed: np.array
            Movement speed.
    """
    # Movement in grid point units
    r_mag = np.sqrt(x**2 + y**2)
    # Movement direction
    # ATERNATIVE No.1 (effective but maybe.too.complex?)
    z = np.logical_and((y+x)==0, (y*x)==0)
    r_dir = -np.arctan2(y, x) *180/np.pi +90
    negative = r_dir < 0
    r_dir[negative] = r_dir[negative] + 360
    r_dir[z] = np.nan
    # Movement speed [n_grid / second]
    time_lag = np.asarray(time_lag)
    if r_mag.ndim == 2:
        time_lag = time_lag.reshape(-1, 1)
    r_speed = r_mag / time_lag
    return r_mag, r_dir, r_speed

def nearest_pair_index(pair_basetime, start_basetime):
    """
    Index of the file pair whose base time is nearest to each start time: the first minimum of
    np.abs(pair_basetime - start_time), i.e. np.nanargmin, for all start times at once.

    Args:
        pair_basetime: np.array, shape [npairs]
            Base time of each file pair [seconds].
        start_basetime: np.array, shape [ntracks]
            Start time of each track [seconds]; NaN gives -1.

    Returns:
        index: np.array(int64), shape [ntracks]
    """
    pair_basetime = np.asarray(pair_basetime, dtype=float)
    start_basetime = np.asarray(start_basetime, dtype=float)
    npairs = len(pair_basetime)
    index = np.full(start_basetime.shape, -1, dtype=np.int64)
    valid = np.isfinite(start_basetime)
    if npairs == 0 or not valid.any():
        return index
    order = np.argsort(pair_basetime, kind="stable")
    sorted_time = pair_basetime[order]
    pos = np.searchsorted(sorted_time, start_basetime[valid])
    left = np.clip(pos - 1, 0, npairs - 1)
    right = np.clip(pos, 0, npairs - 1)
    pick = np.where(np.abs(sorted_time[left] - start_basetime[valid]) <= np.abs(sorted_time[right] - start_basetime[valid]),
                    left, right)
    index[valid] = order[pick]
    return index


def pixel_movement_to_km(x_lag, y_lag, time_lag, pixel_length):
    """
    Convert the movement of features from pixels to distance, speed and direction.

    Args:
        x_lag: np.array, shape [n]
            Movement in the grid x-direction [pixels], may be fractional.
        y_lag: np.array, shape [n]
            Movement in the grid y-direction [pixels], may be fractional.
        time_lag: np.array, shape [n]
            Time between the two files [seconds].
        pixel_length: np.array, shape [n] or [n, 4]
            [n]: pixel size [km] of a grid with the same spacing in x and y (area_method 'fixed'). The components are those along the
            grid x and y directions.
            [n, 4]: grid step vectors x_east, x_north, y_east, y_north [km per grid step] (area_method 'latlon', get_feature_grid_step).
            The components are zonal (positive towards the east) and meridional (positive towards the north) for any grid orientation.

    Returns:
        mag: np.array, shape [n]
            Movement distance [km].
        x_km, y_km: np.array, shape [n]
            Components of the movement [km], see pixel_length.
        speed: np.array, shape [n]
            Movement speed [m/s].
        theta: np.array, shape [n]
            Direction of the movement [degrees], 0: northward (along y), 90: eastward (along x); NaN without movement.
    """
    # Magnitude and direction in grid units
    r_mag, theta, r_speed = offset_to_speed(x_lag, y_lag, time_lag)
    if pixel_length.ndim == 1:
        return r_mag * pixel_length, x_lag * pixel_length, y_lag * pixel_length, r_speed * pixel_length * 1000., theta

    # Sum of the displacement vectors of the x steps and of the y steps
    x_east, x_north, y_east, y_north = pixel_length.T
    east = x_lag * x_east + y_lag * y_east
    north = x_lag * x_north + y_lag * y_north
    mag = np.hypot(east, north)
    # Direction of the vector, no direction without movement (theta of the grid units is NaN or mag == 0)
    theta = np.where(np.isnan(theta) | (mag == 0), np.nan, np.degrees(np.arctan2(east, north)) % 360.0)
    # An angle just below 360 is stored as 360 in float32: northward is 0
    theta[theta.astype(np.float32) >= 360.0] = 0.0
    return mag, east, north, mag / time_lag * 1000., theta


def movement_entries(results, stats_start_basetime, ntimes, lag):
    """
    Movement of the tracks as a list of (track, time index) entries, from the measurements of every file pair on the time axis
    of the track statistics (the first time of a track is the file pair nearest to its start time).

    Args:
        results: list of tuples
            One per file pair: (track_index, y_lag, x_lag, time_lag, base_time, pixel_length) of the tracks that
            were measured in that pair (movement_of_feature_fft with sparse=True).
        stats_start_basetime: np.array, shape [ntracks]
            Base time of the first time of every track.
        ntimes: int
            Length of the times dimension of the track statistics; entries at later time indices are dropped.
        lag: int
            Lag between the files of a pair (lag_for_speed).

    Returns:
        entries: dictionary or None
            None if nothing was measured. Else track and k (int64 arrays: track index and time index of every entry that is
            kept) and the arrays of the entries: movement_distance [km], movement_speed [m/s], movement_theta [degrees],
            movement_distance_x, movement_distance_y [km].
    """
    ntracks = len(stats_start_basetime)
    npairs = len(results)
    if npairs == 0:
        return None
    counts = np.array([len(r[0]) for r in results], dtype=np.int64)
    if counts.sum() == 0:
        return None
    pair_index = np.repeat(np.arange(npairs), counts)
    track = np.concatenate([np.asarray(r[0], dtype=np.int64) for r in results])
    y_lag = np.concatenate([np.asarray(r[1], dtype=float) for r in results])
    x_lag = np.concatenate([np.asarray(r[2], dtype=float) for r in results])
    pixel_length = np.concatenate([np.asarray(r[5], dtype=float) for r in results])
    time_lag = np.asarray([r[3] for r in results], dtype=float)[pair_index]
    pair_basetime = np.asarray([r[4] for r in results], dtype=float)

    # Movement magnitude [km], components [km], speed [m/s], direction (0 deg = North)
    movement_mag, movement_x, movement_y, movement_speed, r_dir = pixel_movement_to_km(x_lag, y_lag, time_lag, pixel_length)
    # Distances per time step
    movement_mag, movement_x, movement_y = movement_mag / lag, movement_x / lag, movement_y / lag

    # Time index of every entry in its track: pair index minus the pair index of the track start
    start = nearest_pair_index(pair_basetime, stats_start_basetime)
    k = pair_index - start[track]
    # A track's movement ends at its last finite speed (later pairs are not copied)
    finite = np.isfinite(movement_speed)
    last = np.full(ntracks, -1, dtype=np.int64)
    np.maximum.at(last, track[finite], pair_index[finite])
    keep = (start[track] >= 0) & (k >= 0) & (k < ntimes) & (pair_index <= last[track])
    return {"track": track[keep], "k": k[keep], "movement_distance": movement_mag[keep],
            "movement_speed": movement_speed[keep], "movement_theta": r_dir[keep],
            "movement_distance_x": movement_x[keep], "movement_distance_y": movement_y[keep]}


def align_movement_to_tracks(results, stats_start_basetime, ntimes, lag):
    """
    Movement of the tracks, from the measurements of every file pair to arrays [tracks, times] on the time axis of the
    track statistics (the first time of a track is the file pair nearest to its start time).

    Args:
        results: list of tuples
            One per file pair: (track_index, y_lag, x_lag, time_lag, base_time, pixel_length) of the tracks that
            were measured in that pair (movement_of_feature_fft with sparse=True).
        stats_start_basetime: np.array, shape [ntracks]
            Base time of the first time of every track.
        ntimes: int
            Length of the times dimension of the track statistics.
        lag: int
            Lag between the files of a pair (lag_for_speed).

    Returns:
        movement: dictionary of np.array(float32), shape [ntracks, ntimes], NaN where not measured:
            movement_distance [km], movement_speed [m/s], movement_theta [degrees],
            movement_distance_x, movement_distance_y [km]
    """
    ntracks = len(stats_start_basetime)
    out = {name: np.full((ntracks, ntimes), np.nan, dtype=np.float32) for name in
           ("movement_distance", "movement_speed", "movement_theta", "movement_distance_x", "movement_distance_y")}
    entries = movement_entries(results, stats_start_basetime, ntimes, lag)
    if entries is None:
        return out
    for name in out:
        out[name][entries["track"], entries["k"]] = entries[name]
    return out


def movement_attrs(lag):
    """
    Attributes of the movement variables.

    Note: movement_distance (and its x, y components) is the displacement between the two files of a pair divided by lag, i.e. km per
    time step, while its 'comments' attribute says "total movement ... between lag estimates"; the text is kept so that files of
    different versions have the same attributes. movement_speed is the full displacement over the time between the two files, in m/s,
    so it does not depend on lag. At lag 1 the two readings agree.

    Args:
        lag: int
            Lag between the files of a pair (lag_for_speed).

    Returns:
        attrs: dictionary
            {variable name: attributes} of movement_distance, movement_speed, movement_theta, movement_distance_x and
            movement_distance_y.
    """
    fillval_f = np.nan
    return {
        "movement_distance": {
            "long_name": "Movement distance along angle movement_theta",
            "units": "km",
            "_FillValue": fillval_f,
            "lag": lag,
            "comments": "This is the total movement along the angle theta between lag estimates.",
        },
        "movement_speed": {
            "long_name": "Movement speed along angle movement_theta",
            "units": "m/s",
            "_FillValue": fillval_f,
        },
        "movement_theta": {
            "long_name": "Movement direction",
            "units": "degrees",
            "_FillValue": fillval_f,
            "comments": "0:northward, 90:eastward, 180:southward, 270:westward.",
        },
        "movement_distance_x": {
            "long_name": "East-West component of movement distance",
            "units": "km",
            "_FillValue": fillval_f,
        },
        "movement_distance_y": {
            "long_name": "North-South component of movement distance",
            "units": "km",
            "_FillValue": fillval_f,
        },
    }


def movement_global_attrs(config):
    """
    Global attributes that tell how the movement was converted from pixels to km.

    Args:
        config: dictionary
            Config parameters (area_method, default 'fixed').

    Returns:
        attrs: dictionary
            movement_components for area_method 'latlon'; empty for 'fixed'. Files made with area_method 'latlon' without this attribute
            have the movement converted with one length for x and y, sqrt(mean pixel area of the feature): on a regular lat/lon grid the
            zonal component is too large by 1/sqrt(cos(lat)) and the meridional one too small by sqrt(cos(lat)).
    """
    if config.get("area_method", "fixed") != "latlon":
        return {}
    return {"movement_components": "zonal and meridional, from the mean east and north distance of the grid steps of each feature"}


def define_movement_dataset(
        movement,
        lag,
        times_coord,
        times_dimname,
        tracks_coord,
        tracks_dimname,
):
    """
    Dataset of the movement variables ([tracks, times], same structure as the track statistics).

    Args:
        movement: dictionary
            Arrays of align_movement_to_tracks.
        lag: int
            Lag between the files of a pair (lag_for_speed).
        times_coord, tracks_coord: np.array
            Coordinates of the times and tracks dimensions.
        times_dimname, tracks_dimname: string
            Dimension names.
    """
    var_dict = movement
    var_attrs = movement_attrs(lag)
    # Define output variable dictionary
    varlist = {}
    for key, value in var_dict.items():
        if value.ndim == 2:
            varlist[key] = ([tracks_dimname, times_dimname], value, var_attrs[key])
    # Define coordinate list
    coordlist = {
        tracks_dimname: ([tracks_dimname], tracks_coord),
        times_dimname: ([times_dimname], times_coord),
    }
    # Define Dataset
    ds_vars = xr.Dataset(varlist, coords=coordlist)
    return ds_vars

def filter_track_movement(m_mag, m_speed, m_theta, m_x, m_y, times, max_speed_thresh):
    """
    Filter and interpolate the movement of one track, in place.

    The values below max_speed_thresh are kept exactly as they were measured. A track with fewer than 3 of them gets NaN. The measured values
    at or above max_speed_thresh are replaced:
      - between two kept values: speed and distance are interpolated linearly in time, so they are never negative and never above the kept
        values around them; the direction is that of the linearly interpolated displacement vector (the direction of the rejected
        measurement is not used), the components are the distance along that direction (no direction, e.g. both neighbours without
        movement: NaN direction and zero components);
      - before the first or after the last kept value: all five variables are NaN.
    (Before 2026-12 all the values were evaluated from a quadratic spline through the kept ones: it overshot to negative speeds and speeds
    above the threshold in the gaps, and gave -1e-16 at times without movement.)

    Args:
        m_mag, m_speed, m_theta, m_x, m_y: np.array, shape [times of the track]
            Movement distance, speed, direction and the two components of the track (views of the arrays, they are changed).
        times: np.array, shape [times of the track]
            Time index of each value.
        max_speed_thresh: float
            Speeds below it are kept as measured.

    Returns:
        enough: bool
            False if the track had too few values and was set to NaN.
    """
    variables = (m_mag, m_speed, m_theta, m_x, m_y)
    measured = ~np.isnan(m_speed)
    keep = measured & (m_speed < max_speed_thresh)
    if np.count_nonzero(keep) < 3:
        for values in variables:
            values[:] = np.nan
        return False
    replace = measured & ~keep
    if not replace.any():
        return True
    # Linear interpolation in time between the kept values, NaN outside of them
    x, xnew = times[keep], times[replace]
    interp = lambda values: np.interp(xnew, x, values[keep].astype(np.float64), left=np.nan, right=np.nan)
    speed, mag, dx, dy = interp(m_speed), interp(m_mag), interp(m_x), interp(m_y)
    # Direction of the interpolated displacement: 0 north, 90 east; none if the vector is zero
    theta = np.degrees(np.arctan2(dx, dy)) % 360.0
    theta[theta.astype(np.float32) >= 360.0] = 0.0
    still = (dx == 0) & (dy == 0)
    m_speed[replace], m_mag[replace] = speed, mag
    m_theta[replace] = np.where(still, np.nan, theta)
    m_x[replace] = np.where(still, 0.0, mag * np.sin(np.radians(theta)))
    m_y[replace] = np.where(still, 0.0, mag * np.cos(np.radians(theta)))
    return True


def filter_interp_speed(dset, config):
    """
    Filter and interpolate high values of movement_speed.

    Tracks with fewer than 3 speed values below max_speed_thresh get NaN. For the others the values at or above the
    threshold are interpolated (linear) from the ones below it, see filter_track_movement. Only the tracks that have any movement value are
    visited (the others are NaN already and stay NaN), with numpy slices.

    Args:
        dset: Xarray Dataset
            Dataset containing movement variables.
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        dset: Xarray Dataset
            Update Dataset with filtered values.
    """

    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    max_speed_thresh = config["max_speed_thresh"]

    logger = logging.getLogger(__name__)

    fillval_f = np.nan
    times = dset[times_dimname].values
    m_mag = dset['movement_distance'].values
    m_speed = dset['movement_speed'].values
    m_theta = dset['movement_theta'].values
    m_x = dset['movement_distance_x'].values
    m_y = dset['movement_distance_y'].values
    m_mag_attrs = dset['movement_distance'].attrs
    m_speed_attrs = dset['movement_speed'].attrs
    m_theta_attrs = dset['movement_theta'].attrs
    m_x_attrs = dset['movement_distance_x'].attrs
    m_y_attrs = dset['movement_distance_y'].attrs

    for track in np.where(np.any(~np.isnan(m_speed), axis=1))[0]:
        if not filter_track_movement(m_mag[track], m_speed[track], m_theta[track], m_x[track], m_y[track], times, max_speed_thresh):
            logger.debug('Not enough values in Track %d' % track)

    # Update variables in dataset
    dset['movement_distance'] = ((tracks_dimname, times_dimname), m_mag, m_mag_attrs)
    dset['movement_speed'] = ((tracks_dimname, times_dimname), m_speed, m_speed_attrs)
    dset['movement_theta'] = ((tracks_dimname, times_dimname), m_theta, m_theta_attrs)
    dset['movement_distance_x'] = ((tracks_dimname, times_dimname), m_x, m_x_attrs)
    dset['movement_distance_y'] = ((tracks_dimname, times_dimname), m_y, m_y_attrs)

    return dset
