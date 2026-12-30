"""
Step 1 for MCS tracking: identify cold cloud features in brightness temperature and link them through precipitation features.
"""
import os
import sys
import logging
import numpy as np
import xarray as xr
import pandas as pd
from scipy.ndimage import label, filters
from astropy.convolution import Box2DKernel, convolve
from pyflextrkr import netcdf_io as net
from pyflextrkr.input_sources import add_input_sources, fill_missing_variables, select_pass_variables, minutes_apart
from pyflextrkr.ftfunctions import olr_to_tb
from pyflextrkr.futyan3 import futyan3
from pyflextrkr.label_and_grow_features import label_and_grow_features
from pyflextrkr.ftfunctions import sort_renumber, sort_renumber2vars, link_pf_tb, pad_and_extend, call_adjust_axis 
from pyflextrkr.sl3d_func import run_sl3d
from pyflextrkr.ft_utilities import get_timestamp_from_filename_single, get_pixel_area

def linkpf_field(values, observed=None):
    """
    The field that is smoothed to find the precipitation features (PF) that join clouds, from a variable of SL3D.

    The smoothing leaves out missing pixels: their neighbors are averaged over the rest of the window. That is right where there are no
    radar data, but not in clear air, where it would make the echo at the edge of a PF stronger than it is. So clear air is 0.

    Args:
        values: np.array [y, x]
            Reflectivity [dBZ] or another variable, NaN without echo and without data. It is not changed.
        observed: bool np.array [y, x] (default: None = not known, the missing pixels stay missing)
            Pixels that the radar observes, with or without echo.

    Returns:
        field: np.array [y, x]
            The values, 0 where they are 0 or less and in clear air, NaN without data.
    """
    field = np.copy(values)
    field[field <= 0] = 0
    if observed is not None:
        field[np.isnan(field) & observed] = 0
    return field


def fill_missing_median(field, size, chunk=200000):
    """
    Fill the missing pixels of a 2D field with the median of the valid pixels in a window around them.

    Only the missing pixels are calculated and the valid pixels do not change. Missing data are left out of the median:
    scipy.signal.medfilt2d, which was used before, sorts NaN as if they were numbers, so that many pixels with enough valid neighbors
    stayed missing and others got a wrong value, and it takes the outside of the domain as 0.

    Args:
        field: np.array [y, x]
            2D field with NaN for missing data.
        size: int
            Width of the window [pixels], odd (config medfiltsize).
        chunk: int (default: 200000)
            Number of pixels calculated at once (limits the memory).

    Returns:
        filled: np.array [y, x]
            Copy of the field; NaN only where the window has no valid pixel.
    """
    filled = np.copy(field)
    half = int(size) // 2
    yidx, xidx = np.nonzero(np.isnan(field))
    # View of the window around every pixel; the outside of the domain is missing
    padded = np.pad(field, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * half + 1, 2 * half + 1))
    # Loop over chunks of missing pixels
    for i in range(0, len(yidx), chunk):
        yc, xc = yidx[i:i + chunk], xidx[i:i + chunk]
        # Sort the values of each window (NaN is sorted last) and take the middle of the valid ones
        values = np.sort(windows[yc, xc].reshape(len(yc), -1), axis=1)
        nvalid = np.count_nonzero(~np.isnan(values), axis=1)
        row = np.arange(len(yc))
        # (a window without a valid pixel has NaN in every place)
        filled[yc, xc] = 0.5 * (values[row, np.maximum(nvalid - 1, 0) // 2] + values[row, nvalid // 2])
    return filled


def idclouds_tbpf(
    input_data,
    config,
):
    """
    Identifies convective cloud objects from infrared brightness temperature and precipitation data.

    Args:
        input_data: string or Xarray DataSet
            For input_format=='netcdf': filename of the input data
            For input_format=='zarr': Xarray DataSet
        config: dictionary
            Dictionary containing config parameters

    Returns:
        cloudid_outfile: string
            Cloudid file name.
    """
    logger = logging.getLogger(__name__)
    logger.debug(f"Processing {input_data}.")

    clouddata_path = config["clouddata_path"]
    databasename = config["databasename"]
    time_format = config["time_format"]
    input_format = config.get("input_format", "netcdf")
    # Flag to handle a special case for 'gpmirimerg'
    clouddatasource = config['clouddatasource']
    # Width of the window [pixels] that fills missing Tb with the median of its valid pixels
    medfiltsize = config.get('medfiltsize', 5)
    idclouds_hourly = config.get('idclouds_hourly', 0)
    idclouds_minute = config.get('idclouds_minute', 0)
    # Default idclouds minute difference allowed
    idclouds_dt_thresh = config.get('idclouds_dt_thresh', 5)
    # minimum and maximum brightness temperature thresholds. data outside of this range is filtered
    mintb_thresh = config['absolutetb_threshs'][0]
    maxtb_thresh = config['absolutetb_threshs'][1]

    # Periodic boundary conditions 
    pbc_direction  = config.get('pbc_direction', 'none') 

    # Get Tb thresholds
    thresh_core = config['cloudtb_core']
    thresh_cold = config['cloudtb_cold']
    thresh_warm = config['cloudtb_warm']
    thresh_cloud = config['cloudtb_cloud']
    cloudtb_threshs = [thresh_core, thresh_cold, thresh_warm, thresh_cloud]
    miss_thresh = config['miss_thresh']
    tb_varname = config.get("tb_varname", 'tb')
    geolimits = config['geolimits']
    cloudidmethod = config['cloudidmethod']
    pixel_radius = config['pixel_radius']
    area_thresh = config['area_thresh']
    area_method = config.get('area_method', 'fixed')
    mincoldcorepix = config['mincoldcorepix']
    smoothwindowdimensions = config['smoothwindowdimensions']
    warmanvilexpansion = config['warmanvilexpansion']
    olr2tb = config.get('olr2tb', False)
    olr_varname = config.get('olr_varname', None)
    # PF parameters
    linkpf = config.get('linkpf', 0)
    pcp_varname = config['pcp_varname']
    linkpf_varname = config.get('linkpf_varname', pcp_varname)
    pcp_convert_factor = config.get('pcp_convert_factor', 1)
    pf_smooth_window = config.get('pf_smooth_window', 0)
    pf_dbz_thresh = config.get('pf_dbz_thresh', 0)
    pf_link_area_thresh = config.get('pf_link_area_thresh', 0)
    feature_type = config['feature_type']
    # Output file name parameters
    tracking_outpath = config['tracking_outpath']
    cloudid_filebase = config['cloudid_filebase']

    time_coordname = config.get('time_coordname', 'time')
    x_coordname = config['x_coordname']
    y_coordname = config['y_coordname']
    time_dimname = config.get('time_dimname', 'time')
    x_dimname = config.get('x_dimname', 'lon')
    y_dimname = config.get('y_dimname', 'lat')
    z_dimname = config.get('z_dimname', None)

    cloudid_outfile = None

    # Initialize optional variables
    sl3d_dict = None
    sl3d_attrs = None

    # Zarr format (assumes HEALPix for now)
    if input_format.lower() == "zarr":
        import healpix as hp

        # Read landmask file to get target lat/lon grid
        landmask_filename = config.get('landmask_filename', None)
        dslm = xr.open_dataset(landmask_filename)
        lon = dslm.lon.values
        lat = dslm.lat.values
        dslm.close()

        # Find the HEALPix pixels that are closest to the target grid points
        pix = xr.DataArray(
            hp.ang2pix(input_data.crs.healpix_nside, *np.meshgrid(lon, lat), nest=True, lonlat=True),
            coords=((y_dimname, lat), (x_dimname, lon)),
        )
        # Convert time coordinate to Pandas datetime
        # Note this would change the calendar type of the original time coordinate
        time_coord = input_data[time_coordname]
        time_pd = pd.to_datetime(time_coord.dt.strftime("%Y-%m-%dT%H:%M:%S").item())
        # Drop lat/lon coordinates from input_data to avoid conflicts during isel
        input_data_dropped = input_data.drop_vars([y_coordname, x_coordname], errors='ignore')
        # The HEALPix pixel dimension: 'cell' in most stores, another name (e.g. 'healpix_index') in others; the variables of one time have no other
        cell_dimname = config.get('cell_dimname', None)
        if cell_dimname is None:
            cell_dimname = 'cell' if 'cell' in input_data.dims else input_data[pcp_varname].dims[-1]
        # Remap DataSet to lat/lon grid, expand time dimension so it has dimensions [time, y, x]
        rawdata = input_data_dropped.isel({cell_dimname: pix}).expand_dims({time_dimname:[time_pd]})

    # NetCDF format
    elif input_format.lower() == "netcdf":
        # Read in data
        # decode_timedelta=False suppresses FutureWarning for variables whose
        # units attribute looks timedelta-like (e.g. 'base_time' with units='seconds')
        # The file is read and closed at once: a file that is left open is closed later by Python's garbage collection, which can leave a netCDF
        # lock of xarray locked while this worker writes a file (this task, or a later step on this worker, then waits for ever)
        with xr.open_dataset(input_data, decode_timedelta=False) as ds_file:
            if "radar3d" not in feature_type:
                # Only the variables used below (SL3D reads more of them, whose names are in its own settings)
                ir_varname = olr_varname if olr2tb is True else tb_varname
                keep_vars = (ir_varname, pcp_varname, time_coordname, y_coordname, x_coordname, *(config.get("pass_varname") or ()),
                             *(config.get("input_convert") or ()))
                ds_file = ds_file[[var for var in keep_vars if var in ds_file.variables]]
            rawdata = ds_file.load()
        # Optional: variables in separate files on the same grid, and unit conversions of the input variables
        if config.get("input_sources", None) or config.get("input_convert", None):
            rawdata = add_input_sources(rawdata, config)
        # Optional: variables (other than the Tb and the reflectivity) that a file does not have are missing data, not an error
        if config.get("input_fill_missing", False):
            rawdata = fill_missing_variables(rawdata, config, filename=str(input_data))

        # Get dimension names from the file
        dims_file = []
        for key in rawdata.dims: dims_file.append(key)
        # Find extra dimensions beyond [time, z, y, x]
        dims_keep = [time_dimname, z_dimname, y_dimname, x_dimname]
        dims_drop = list(set(dims_file) - set(dims_keep))
        # Reorder Dataset dimensions
        if z_dimname is not None:
            # Drop extra dimensions, reorder to [time, z, y, x]
            rawdata = rawdata.drop_dims(dims_drop).transpose(
                time_dimname, z_dimname, y_dimname, x_dimname, missing_dims='ignore'
            )
        else:
            # Drop extra dimensions, reorder to [time, y, x]
            rawdata = rawdata.drop_dims(dims_drop).transpose(
                time_dimname, y_dimname, x_dimname, missing_dims='ignore'
            )

        # Handle no time coordinate in Dataset
        if time_coordname not in rawdata:
            logger.warning(f'No time coordinate: {time_coordname} found in input data')
            logger.warning(f'Will estimate time from filename based on time_format in config: {time_format}')
            # Get Timestamp from filename
            file_timestamp = get_timestamp_from_filename_single(
                input, databasename, time_format=time_format,
            )
            # Add Timestamp coordinate to the Dataset
            rawdata = rawdata.assign_coords({time_coordname:file_timestamp})
            # Add time dimension to all variables in the Dataset
            rawdata = xr.concat([rawdata], dim=time_dimname)
            logger.debug(f'Added Timestamp: {file_timestamp} calculated from filename to the input data')

    # Get data coordinates
    lat = rawdata[y_coordname].values
    lon = rawdata[x_coordname].values
    time_decode = rawdata[time_coordname]

    # Check coordinate dimensions
    if (lat.ndim == 1) | (lon.ndim == 1):
        # Mesh 1D coordinate into 2D
        in_lon, in_lat = np.meshgrid(lon, lat)
    elif (lat.ndim == 2) | (lon.ndim == 2):
        in_lon = lon
        in_lat = lat
    else:
        logger.critical("ERROR: Unexpected input data x, y coordinate dimensions.")
        logger.critical(f"{x_coordname} dimension: {lon.ndim}")
        logger.critical(f"{y_coordname} dimension: {lat.ndim}")
        logger.critical("Tracking will now exit.")
        sys.exit()

    # Make filename-like string for message printing
    if isinstance(input_data, str):
        filename = input_data
    else:
        time_str = time_decode.dt.strftime("%Y-%m-%d_%H:%M:%S").item()
        filename = f"{clouddata_path}{databasename}: {time_str}"

    ##############################################################################
    # Subset input dataset within geolimits
    # Find indices within lat/lon range set by geolimits
    indicesy, indicesx = np.array(
        np.where(
            (in_lat >= geolimits[0])
            & (in_lat <= geolimits[2])
            & (in_lon >= geolimits[1])
            & (in_lon <= geolimits[3])
        )
    )
    ymin, ymax = np.nanmin(indicesy), np.nanmax(indicesy) + 1
    xmin, xmax = np.nanmin(indicesx), np.nanmax(indicesx) + 1
    # Create a dictionary for dataset subset
    subset_dict = {
        y_dimname: slice(ymin, ymax),
        x_dimname: slice(xmin, xmax),
    }
    # Subset dataset
    rawdata = rawdata[subset_dict]
    # Get lat/lon coordinates again
    lat = rawdata[y_coordname].values
    lon = rawdata[x_coordname].values
    # Check coordinate dimensions
    if (lat.ndim == 1) | (lon.ndim == 1):
        # Mesh 1D coordinate into 2D
        in_lon, in_lat = np.meshgrid(lon, lat)
    elif (lat.ndim == 2) | (lon.ndim == 2):
        in_lon = lon
        in_lat = lat
    ##############################################################################

    # Get pixel area (scalar for fixed, 2D array for latlon)
    pixel_area = get_pixel_area(config)

    # Convert OLR to Tb if olr2tb flag is set
    if olr2tb is True:
        olr = rawdata[olr_varname].values
        original_ir = olr_to_tb(olr)
    else:
        # Read Tb from data
        original_ir = rawdata[tb_varname].values

    # Loop over each time
    ntimes = get_length(time_decode)
    for tt in range(ntimes):
        # Process time variable
        iTime = time_decode[tt]
        # Convert to basetime (i.e., Epoch time)
        iTimestamp = pd.to_datetime(iTime.dt.strftime("%Y-%m-%dT%H:%M:%S").item())
        file_basetime = np.array([(iTimestamp - pd.Timestamp('1970-01-01T00:00:00')).total_seconds()])
        # Convert to strings
        file_datestring = iTime.dt.strftime("%Y%m%d").item()
        file_timestring = iTime.dt.strftime("%H%M%S").item()
        iminute = iTime.dt.minute.item()

        # If idclouds_hourly is set to 1, then check if iminutes is
        # within the allowed difference from idclouds_dt_thresh
        # If so proceed, otherwise, skip this time
        if idclouds_hourly == 1:
            if minutes_apart(iminute, idclouds_minute) < idclouds_dt_thresh:
                idclouds_proceed = 1
            else:
                idclouds_proceed = 0
        else:
            idclouds_proceed = 1

        # Proceed to idclodus if flag is 1
        if idclouds_proceed == 1:
            # Check IR data array dimensions
            if original_ir.ndim == 3:
                in_ir = original_ir[tt, :, :]
            elif original_ir.ndim == 2:
                in_ir = original_ir[:, :]
            else:
                logger.error(f'Unexpected number of dimensions (2 or 3) in {tb_varname}: {original_ir.ndim}')
                logger.error(f'Tracking will exit now.')
                sys.exit()

            #####################################################
            # Mask brightness temperatures outside of normal range (before the filling, so that these pixels are filled too)
            out_ir = np.where((in_ir >= mintb_thresh) & (in_ir <= maxtb_thresh), in_ir, np.nan)
            # Fill the missing pixels with the median of the valid pixels around them, retain the rest
            out_ir = fill_missing_median(out_ir, medfiltsize)

            # proceed if file covers the geographic region in interest
            if (len(indicesx) > 0) and (len(indicesy) > 0):

                # Determine number of missing data
                missingcount = np.count_nonzero(np.isnan(out_ir))
                ny, nx = np.shape(out_ir)

                # Proceed if fraction of missing data does not exceed threshold
                if np.divide(missingcount, (ny * nx)) < miss_thresh:
                    ######################################################
                    # Call idclouds subroutine
                    if cloudidmethod == "label_grow":
                        clouddata = label_and_grow_features(
                            out_ir,
                            pixel_radius,
                            cloudtb_threshs,
                            area_thresh,
                            mincoldcorepix,
                            smoothwindowdimensions,
                            warmanvilexpansion,
                            config,
                            pixel_area=pixel_area,
                            core_operator=config.get('core_operator', 'lt'),
                            growth_method=config.get('growth_method', 'bfs'),
                        )
                    elif cloudidmethod == "futyan3":
                        clouddata = futyan3(
                            out_ir,
                            pixel_radius,
                            cloudtb_threshs,
                            area_thresh,
                            warmanvilexpansion,
                            pixel_area=pixel_area,
                        )
                    else:
                        logger.critical(f"ERROR: Unknown cloudidmethod: {cloudidmethod}")
                        logger.critical("Tracking will now exit.")
                        sys.exit()
                    

                    ######################################################
                    # Separate output into the separate variables
                    final_nclouds = int(clouddata["final_nFeature"])
                    # final_Core_npix = clouddata["final_Core_npix"] not used
                    # final_Secondary_npix = clouddata["final_Secondary_npix"] not used
                    final_ncorecoldpix = clouddata["final_CoreSecondary_npix"]
                    # final_Tertiary_npix = clouddata["final_Tertiary_npix"] not used
                    final_cloudtype = np.array([clouddata["final_Feature_Type"]])
                    final_cloudnumber = np.array([clouddata["final_Feature_Number"]])
                    final_convcold_cloudnumber = np.array(
                        [clouddata["final_CoreSecondary_Number"]]
                    )

                    # Option to linkpf
                    if linkpf == 1:

                        # Proceed if there is at least 1 cloud
                        if final_nclouds > 0:

                            # Convert precipitation factor to unit [mm/hour]
                            pcp = rawdata[pcp_varname].values * pcp_convert_factor

                            # For 'gpmirimerg', precipitation is averaged to 1-hourly
                            # and put in first time dimension
                            if clouddatasource == "gpmirimerg":
                                pcp = pcp[0, :, :]
                            else:
                                # For other data source take the same time as tb
                                pcp = pcp[tt, :, :]

                            # Run SL3D algorithm for 3D reflectivity data
                            if "radar3d" in feature_type:
                                # (one time: that of the Tb)
                                rawdata_tt = rawdata.isel({time_dimname: tt}) if time_dimname in rawdata.dims else rawdata
                                sl3d_dict, sl3d_attrs = run_sl3d(rawdata_tt, config)
                                # The pixels that the radar observes (not output variables)
                                observed = {"reflectivity_comp": sl3d_dict.pop("observed_comp"),
                                            "reflectivity_lowlevel": sl3d_dict.pop("observed_lowlevel")}
                                # Set linkpf variable: observed pixels without echo are 0, as those below 0 dBZ
                                pcp_linkpf = linkpf_field(sl3d_dict[linkpf_varname], observed.get(linkpf_varname))
                            else:
                                # Use precipitation as linkpf variable
                                pcp_linkpf = pcp                          
                                # Replace values <=0 with 0 before smoothing
                                pcp_linkpf[pcp_linkpf <= 0] = 0

                            # Check piriodic boundary conditions
                            if pbc_direction != 'none':
                                # Extend and pad data
                                pcp_linkpf_orig = np.copy(pcp_linkpf)
                                pcp_linkpf, padded_x, padded_y = pad_and_extend(pcp_linkpf, config)
                                # Smooth pcp_linkpf using convolve filter (handles NaN)
                                kernel = Box2DKernel(pf_smooth_window)
                                pcp_s = convolve(
                                    np.squeeze(pcp_linkpf), kernel, 
                                    boundary="extend", nan_treatment="interpolate", preserve_nan=True,
                                )
                                # Label precipitation features on extended array
                                pf_number, npf = label(pcp_s >= pf_dbz_thresh)
                                # Adjust axis and restore to original structure
                                pf_number = call_adjust_axis(pf_number, pcp_linkpf_orig, config, padded_x, padded_y)
                            else:
                                # Smooth pcp_linkpf using convolve filter (handles NaN)
                                kernel = Box2DKernel(pf_smooth_window)
                                pcp_s = convolve(
                                    np.squeeze(pcp_linkpf), kernel, 
                                    boundary="extend", nan_treatment="interpolate", preserve_nan=True,
                                )
                                # Smooth PF variable, then label PF exceeding threshold
                                # pcp_s = filters.uniform_filter(
                                #     np.squeeze(pcp_linkpf),
                                #     size=pf_smooth_window,
                                #     mode="nearest",
                                # )
                                pf_number, npf = label(pcp_s >= pf_dbz_thresh)

                            # Sort and renumber PFs, and remove small PFs
                            if area_method == "latlon":
                                pf_number, pf_npix = sort_renumber(
                                    pf_number, pf_link_area_thresh, grid_area=pixel_area,
                                )
                            else:
                                # Convert PF area threshold to number of pixels
                                min_npix = np.ceil(
                                    pf_link_area_thresh / (pixel_radius ** 2)
                                ).astype(int)
                                pf_number, pf_npix = sort_renumber(pf_number, min_npix)

                            # Call function to link clouds with PFs
                            pf_convcold_cloudnumber, pf_cloudnumber = link_pf_tb(
                                np.squeeze(final_convcold_cloudnumber),
                                np.squeeze(final_cloudnumber),
                                pf_number,
                                out_ir,
                                thresh_cloud,
                            )

                            # Sort and renumber the linkpf clouds
                            # (removes small clouds after renumbering)
                            if area_method == "latlon":
                                (
                                    pf_convcold_cloudnumber_sorted,
                                    pf_cloudnumber_sorted,
                                    npix_convcold_linkpf,
                                ) = sort_renumber2vars(
                                    pf_convcold_cloudnumber,
                                    pf_cloudnumber,
                                    area_thresh,
                                    grid_area=pixel_area,
                                )
                            else:
                                (
                                    pf_convcold_cloudnumber_sorted,
                                    pf_cloudnumber_sorted,
                                    npix_convcold_linkpf,
                                ) = sort_renumber2vars(
                                    pf_convcold_cloudnumber,
                                    pf_cloudnumber,
                                    area_thresh / pixel_radius ** 2,
                                )
                            # Get number of clouds from the sorted linkpf clouds
                            nclouds_linkpf = np.nanmax(
                                pf_convcold_cloudnumber_sorted
                            )

                            # Make a copy of the original arrays
                            final_cloudnumber_orig = final_cloudnumber
                            final_convcold_cloudnumber_orig = (
                                final_convcold_cloudnumber
                            )

                            # Update output arrays
                            final_cloudnumber = np.expand_dims(
                                pf_cloudnumber_sorted, axis=0
                            )
                            final_convcold_cloudnumber = np.expand_dims(
                                pf_convcold_cloudnumber_sorted, axis=0
                            )
                            final_nclouds = int(np.squeeze(nclouds_linkpf))
                            final_pf_number = np.expand_dims(pf_number, axis=0)
                            final_ncorecoldpix = npix_convcold_linkpf
                            if pcp.ndim == 2:
                                final_pcp = np.expand_dims(pcp, axis=0)
                            else:
                                final_pcp = pcp

                        else:
                            # Create default arrays
                            final_pcp = np.full(
                                final_convcold_cloudnumber.shape,
                                np.nan,
                                dtype=float,
                            )
                            final_pf_number = np.full(
                                final_convcold_cloudnumber.shape, 0, dtype=int
                            )
                            # Make a copy of the original arrays
                            final_cloudnumber_orig = final_cloudnumber
                            final_convcold_cloudnumber_orig = (
                                final_convcold_cloudnumber
                            )
                    else:
                        # Create default arrays
                        final_pcp = np.full(
                            final_convcold_cloudnumber.shape, np.nan, dtype=float
                        )
                        final_pf_number = np.full(
                            final_convcold_cloudnumber.shape, 0, dtype=int
                        )
                        # Make a copy of the original arrays
                        final_cloudnumber_orig = final_cloudnumber
                        final_convcold_cloudnumber_orig = final_convcold_cloudnumber

                    #######################################################
                    # output data to netcdf file, only if clouds present
                    if final_nclouds > 0:
                        # Output filename
                        cloudid_outfile = (
                            tracking_outpath +
                            cloudid_filebase +
                            file_datestring +
                            "_" +
                            file_timestring +
                            ".nc"
                        )

                        # Delete file if it already exists
                        if os.path.isfile(cloudid_outfile):
                            os.remove(cloudid_outfile)

                        # Write output to netCDF file
                        net.write_cloudid_tb(
                            cloudid_outfile,
                            file_basetime,
                            file_datestring,
                            file_timestring,
                            in_lat,
                            in_lon,
                            out_ir,
                            final_cloudtype,
                            final_convcold_cloudnumber,
                            final_cloudnumber,
                            final_nclouds,
                            final_ncorecoldpix,
                            cloudtb_threshs,
                            config,
                            precipitation=final_pcp,
                            pf_number=final_pf_number,
                            convcold_cloudnumber_orig=final_convcold_cloudnumber_orig,
                            cloudnumber_orig=final_cloudnumber_orig,
                            linkpf=linkpf,
                            pf_smooth_window=pf_smooth_window,
                            pf_dbz_thresh=pf_dbz_thresh,
                            pf_link_area_thresh=pf_link_area_thresh,
                            sl3d_dict=sl3d_dict,
                            sl3d_attrs=sl3d_attrs,
                            pbc_direction=pbc_direction,
                            ds_pass=select_pass_variables(rawdata, config, tt),
                            missing_sources=rawdata.attrs.get("missing_sources", None),
                        )
                        logger.info(f"{cloudid_outfile}")

                    else:
                        logger.info(filename)
                        logger.info("No clouds")

                else:
                    logger.info(filename)
                    logger.info("Too much missing data")
            else:
                logger.info(filename)
                logger.info(
                    "No data within specified geolimit range."
                )
    return cloudid_outfile

def get_length(var):
    """
    Length of a variable; 1 for a scalar.

    Args:
        var: any
            List, array or scalar.

    Returns:
        length: int
    """
    try:
        return len(var)
    except TypeError:
        return 1