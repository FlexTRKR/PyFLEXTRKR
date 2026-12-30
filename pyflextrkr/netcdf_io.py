"""
Write the feature identification files of the feature types to netCDF.
"""
import time
import numpy as np
import xarray as xr
from netCDF4 import stringtochar

# ----------------------------------------------------------------------------------
def write_cloudid_tb(
        cloudid_outfile,
        file_basetime,
        file_datestring,
        file_timestring,
        out_lat,
        out_lon,
        out_ir,
        cloudtype,
        convcold_cloudnumber,
        cloudnumber,
        nclouds,
        ncorecoldpix,
        cloudtb_threshs,
        config,
        **kwargs
):

    """
    Writes Tb cloudid variables to netCDF file.

    **kwargs:
    Expects these optional arguments:
            precipitation: np.ndarray(float)
            reflectivity: np.ndarray(float)
            pf_number: np.ndarray(int)
            convcold_cloudnumber_orig: np.ndarray(int)
            cloudnumber_orig: np.ndarray(int)
            linkpf: int
            pf_smooth_window: int
            pf_dbz_thresh: float
            pf_link_area_thresh: float
            sl3d_dict: dictionary
            sl3d_attrs: dictionary
            ds_pass: Xarray Dataset [y, x] (additional input variables copied to the output)
            missing_sources: string (names of the input_sources without a file at this time)

    Args:
        cloudid_outfile: string
            File to write.
        file_basetime: np.ndarray
            Epoch time of the file [s].
        file_datestring: string
            Date of the file.
        file_timestring: string
            Time of the file.
        out_lat: np.ndarray
            Latitude (2D).
        out_lon: np.ndarray
            Longitude (2D).
        out_ir: np.ndarray
            Brightness temperature [K].
        cloudtype: np.ndarray
            Cloud type number of each pixel.
        convcold_cloudnumber: np.ndarray
            Number of the cloud (core and cold anvil) of each pixel.
        cloudnumber: np.ndarray
            Number of the cloud (core, cold and warm anvil) of each pixel.
        nclouds: int
            Number of clouds.
        ncorecoldpix: np.ndarray
            Number of core and cold anvil pixels of each cloud.
        cloudtb_threshs: list
            Brightness temperature thresholds [K].
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        None
    """
    feature_varname = config.get("feature_varname", "feature_number")
    nfeature_varname = config.get("nfeature_varname", "nfeatures")
    featuresize_varname = config.get("featuresize_varname", "npix_feature")

    # Define variables
    dim3d = ["time", "lat", "lon"]
    var_dict = {
        "base_time": (["time"], file_basetime),
        "latitude": (["lat", "lon"], out_lat),
        "longitude": (["lat", "lon"], out_lon),
        "tb": (dim3d, np.expand_dims(out_ir, axis=0)),
        "cloudtype": (dim3d, cloudtype),
        "cloudnumber": (dim3d, cloudnumber),
        feature_varname: (dim3d, convcold_cloudnumber),
        nfeature_varname: (["time"], np.atleast_1d(int(nclouds))),
        featuresize_varname: (["features"], ncorecoldpix),
    }
    # Now check for optional arguments, add them to var_dict if provided
    if "precipitation" in kwargs:
        var_dict["precipitation"] = (dim3d, kwargs["precipitation"])
    if "reflectivity" in kwargs:
        var_dict["reflectivity"] = (dim3d, kwargs["reflectivity"])
    if "pf_number" in kwargs:
        var_dict["pf_number"] = (dim3d, kwargs["pf_number"])
    if "convcold_cloudnumber_orig" in kwargs:
        var_dict["convcold_cloudnumber_orig"] = (
            dim3d,
            kwargs["convcold_cloudnumber_orig"],
        )
    if "cloudnumber_orig" in kwargs:
        var_dict["cloudnumber_orig"] = (
            dim3d,
            kwargs["cloudnumber_orig"],
        )
    if kwargs["sl3d_dict"] is not None:
        # Loop over each SL3D dictionary item and add them to the output dictionary
        for ivar in kwargs['sl3d_dict'].keys():
            var_dict[ivar] = (
                dim3d,
                np.expand_dims(kwargs['sl3d_dict'][ivar], axis=0),
                kwargs['sl3d_attrs'][ivar]
            )
    if kwargs.get("ds_pass", None) is not None:
        # Loop over the additional input variables; a name that the tracking uses itself cannot be used
        for ivar, values in kwargs["ds_pass"].data_vars.items():
            if ivar in var_dict:
                raise ValueError(f"pass_varname: the output already has a variable {ivar}, give it another name "
                                 f"(pass_varname as a dictionary {{input name: output name}})")
            var_dict[ivar] = (dim3d, np.expand_dims(values.data, axis=0), values.attrs)

    # Define coordinates
    coord_dict = {
        "time": (["time"], file_basetime),
        "lat": (["lat"], np.squeeze(out_lat[:, 0])),
        "lon": (["lon"], np.squeeze(out_lon[0, :])),
        "features": (["features"], np.arange(1, int(np.squeeze(nclouds)) + 1),),
    }

    # Define global attributes
    gattr_dict = {
        "Title": "Cloudid file from "
        + file_datestring[0:4]
        + "/"
        + file_datestring[4:6]
        + "/"
        + file_datestring[6:8]
        + " "
        + file_timestring[0:2]
        + ":"
        + file_timestring[2:4]
        + " UTC",
        'Institution': 'Pacific Northwest National Laboratory',
        'Contact': 'Zhe Feng: zhe.feng@pnnl.gov',
        "Created_on": time.ctime(time.time()),
        "tb_threshold_core": cloudtb_threshs[0],
        "tb_threshold_coldanvil": cloudtb_threshs[1],
        "tb_threshold_warmanvil": cloudtb_threshs[2],
        "tb_threshold_environment": cloudtb_threshs[3],
        "minimum_cloud_area": config['area_thresh'],
    }
    # Now check for optional arguments, add them to gattr_dict if provided
    if "linkpf" in kwargs:
        gattr_dict["linkpf"] = kwargs["linkpf"]
    if "pf_smooth_window" in kwargs:
        gattr_dict["pf_smooth_window"] = kwargs["pf_smooth_window"]
    if "pf_dbz_thresh" in kwargs:
        gattr_dict["pf_dbz_thresh"] = kwargs["pf_dbz_thresh"]
    if "pf_link_area_thresh" in kwargs:
        gattr_dict["pf_link_area_thresh"] = kwargs["pf_link_area_thresh"]
    if "pbc_direction" in kwargs:
        gattr_dict["pbc_direction"] = kwargs["pbc_direction"]
    if kwargs.get("missing_sources", None) is not None:
        gattr_dict["missing_sources"] = kwargs["missing_sources"]

    # Define xarray dataset
    ds_out = xr.Dataset(var_dict, coords=coord_dict, attrs=gattr_dict)

    # Specify variable attributes
    ds_out["time"].attrs["long_name"] = "Base time in Epoch"
    ds_out["time"].attrs["units"] = "Seconds since 1970-1-1"
    ds_out["base_time"].attrs["long_name"] = "Base time in Epoch"
    ds_out["base_time"].attrs["units"] = "Seconds since 1970-1-1"
    ds_out["lat"].attrs["long_name"] = "Latitudes, y-coordinate in Cartesian system"
    ds_out["lat"].attrs["standard_name"] = "latitude"
    ds_out["lat"].attrs["units"] = "degrees_north"
    ds_out["lon"].attrs["long_name"] = "Longitudes, x-coordinate in Cartesian system"
    ds_out["lon"].attrs["standard_name"] = "longitude"
    ds_out["lon"].attrs["units"] = "degrees_east"
    ds_out["latitude"].attrs["long_name"] = "cartesian grid of latitude"
    ds_out["latitude"].attrs["units"] = "degrees_north"
    ds_out["longitude"].attrs["long_name"] = "cartesian grid of longitude"
    ds_out["longitude"].attrs["units"] = "degrees_east"
    ds_out["tb"].attrs["long_name"] = "brightness temperature"
    ds_out["tb"].attrs["units"] = "K"
    ds_out["cloudtype"].attrs["long_name"] = "grid of cloud classifications"
    ds_out["cloudtype"].attrs["values"] = "1=core, 2=cold anvil, 3=warm anvil, 4=other"
    ds_out["cloudtype"].attrs["units"] = "unitless"
    ds_out["cloudtype"].attrs["_FillValue"] = 5
    ds_out["cloudnumber"].attrs["long_name"] = "grid with each classified cloud given a number"
    ds_out["cloudnumber"].attrs["units"] = "unitless"
    ds_out["cloudnumber"].attrs["comment"] = "extend of each cloud defined using warm anvil threshold"
    ds_out["cloudnumber"].attrs["_FillValue"] = 0
    ds_out[feature_varname].attrs["long_name"] = "Labeled feature number for tracking"
    ds_out[feature_varname].attrs["units"] = "unitless"
    ds_out[feature_varname].attrs["_FillValue"] = 0
    ds_out[nfeature_varname].attrs["long_name"] = "Number of features labeled"
    ds_out[nfeature_varname].attrs["units"] = "unitless"
    ds_out[featuresize_varname].attrs["long_name"] = "Number of pixels for each feature"
    ds_out[featuresize_varname].attrs["units"] = "unitless"

    # Now check for optional arguments, define attributes if provided
    if "precipitation" in kwargs:
        ds_out["precipitation"].attrs["long_name"] = "Precipitation"
        ds_out["precipitation"].attrs["units"] = "mm/h"
        ds_out["precipitation"].attrs["_FillValue"] = np.nan
    if "reflectivity" in kwargs:
        ds_out["reflectivity"].attrs["long_name"] = "Radar reflectivity"
        ds_out["reflectivity"].attrs["units"] = "dBZ"
        ds_out["reflectivity"].attrs["_FillValue"] = np.nan
    if "pf_number" in kwargs:
        ds_out["pf_number"].attrs["long_name"] = "Precipitation Feature number"
        ds_out["pf_number"].attrs["units"] = "unitless"
        ds_out["pf_number"].attrs["_FillValue"] = 0
    if "convcold_cloudnumber_orig" in kwargs:
        ds_out["convcold_cloudnumber_orig"].attrs[
            "long_name"
        ] = "Number of cloud system in this file that given pixel belongs to (before linked by pf_number)"
        ds_out["convcold_cloudnumber_orig"].attrs["units"] = "unitless"
        ds_out["convcold_cloudnumber_orig"].attrs["_FillValue"] = 0
    if "cloudnumber_orig" in kwargs:
        ds_out["cloudnumber_orig"].attrs[
            "long_name"
        ] = "Number of cloud system in this file that given pixel belongs to (before linked by pf_number)"
        ds_out["cloudnumber_orig"].attrs["units"] = "unitless"
        ds_out["cloudnumber_orig"].attrs["_FillValue"] = 0

    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in ds_out.data_vars}

    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(cloudid_outfile, 'ab').close()
    # Write netCDF file
    ds_out.to_netcdf(
        path=cloudid_outfile, mode="w", format="NETCDF4", encoding=encoding,
    )
    return cloudid_outfile

# ----------------------------------------------------------------------------------
def write_radar_cellid(
        cloudid_outfile,
        file_basetime,
        file_datestring,
        file_timestring,
        radar_lon,
        radar_lat,
        out_lon,
        out_lat,
        x_coords,
        y_coords,
        dbz_comp,
        dbz_lowlevel,
        reflectivity_file,
        sfc_dz_min,
        convsf_steiner,
        core_steiner,
        core_sorted,
        core_expand,
        echotop10,
        echotop20,
        echotop30,
        echotop40,
        echotop50,
        feature_mask,
        npix_feature,
        nfeatures,
        config,
        **kwargs,
):
    """
    Writes radar cellid variables to netCDF file.

    Args:
        cloudid_outfile: str
            Output cloudid netCDF file name.
        file_basetime: np.array(float)
            Base time in epoch seconds.
        file_datestring: str
            Date string in 'YYYYMMDD' format.
        file_timestring: str
            Time string in 'HHMM' format.
        radar_lon: np.DataArray(float)
            Radar longitude.
        radar_lat: np.DataArray(float)
            Radar latitude.
        out_lon: np.DataArray(float)
            Output longitude 2D array.
        out_lat: np.DataArray(float)
            Output latitude 2D array.
        x_coords: np.array(float)
            X coordinates array.
        y_coords: np.array(float)
            Y coordinates array.
        dbz_comp: np.DataArray(float)
            Composite reflectivity 2D array.
        dbz_lowlevel: np.DataArray(float)
            Low-level composite reflectivity 2D array.
        reflectivity_file: str or Xarray DataSet
            Input reflectivity file name or Xarray DataSet.
        sfc_dz_min: float
            Minimum height above surface for low-level reflectivity calculation.
        convsf_steiner: np.DataArray(int)
            Steiner convective/stratiform classification 2D array.
        core_steiner: np.DataArray(int)
            Steiner convective core mask 2D array.
        core_sorted: np.DataArray(int)
            Sorted convective core mask 2D array.
        core_expand: np.DataArray(int)
            Expanded convective core mask 2D array.
        echotop10: np.ndarray(float)
            10dBZ echo-top height 2D array.
        echotop20: np.ndarray(float)
            20dBZ echo-top height 2D array.
        echotop30: np.ndarray(float)
            30dBZ echo-top height 2D array.
        echotop40: np.ndarray(float)
            40dBZ echo-top height 2D array.
        echotop50: np.ndarray(float)
            50dBZ echo-top height 2D array.
        feature_mask: np.ndarray(int)
            Labeled feature number 2D array.
        npix_feature: np.ndarray(int)
            Number of pixels for each feature array.
        nfeatures: int
            Number of features.
        config: dict
            Configuration dictionary.
        **kwargs: optional arguments
            Expects these optional arguments:
            refl_bkg: np.ndarray(float)
                Steiner background reflectivity 3D array.
            peakedness: np.ndarray(float)
                Steiner peakedness 3D array.
            core_steiner_orig: np.ndarray(int)
                Original Steiner convective core mask 3D array.
            ds_pass: xarray.Dataset
                Additional dataset to pass through to output.
    
    Returns:
        cloudid_outfile: str
            Output cloudid netCDF file name.
    """
    feature_varname = config.get("feature_varname", "feature_number")
    nfeature_varname = config.get("nfeature_varname", "nfeatures")
    featuresize_varname = config.get("featuresize_varname", "npix_feature")

    # Define output variables
    dim3d = ["time", "lat", "lon"]
    var_dict = {
        'radar_longitude': (radar_lon.data),
        'radar_latitude': (radar_lat.data),
        'base_time': (["time"], file_basetime),
        'longitude': (['lat', 'lon'], out_lon.data),
        'latitude': (['lat', 'lon'], out_lat.data),
        'x': (['lon'], x_coords),
        'y': (['lat'], y_coords),
        'dbz_comp': (dim3d, np.expand_dims(dbz_comp.data, axis=0)),
        'dbz_lowlevel': (dim3d, np.expand_dims(dbz_lowlevel.data, axis=0)),
        'convsf': (dim3d, np.expand_dims(convsf_steiner, axis=0)),
        'conv_core': (dim3d, np.expand_dims(core_steiner, axis=0)),
        'conv_mask': (dim3d, np.expand_dims(core_sorted, axis=0)),
        'conv_mask_inflated': (dim3d, np.expand_dims(core_expand, axis=0)),
        'echotop10': (dim3d, np.expand_dims(echotop10, axis=0)),
        'echotop20': (dim3d, np.expand_dims(echotop20, axis=0)),
        'echotop30': (dim3d, np.expand_dims(echotop30, axis=0)),
        'echotop40': (dim3d, np.expand_dims(echotop40, axis=0)),
        'echotop50': (dim3d, np.expand_dims(echotop50, axis=0)),
        feature_varname: (dim3d, np.expand_dims(feature_mask, axis=0)),
        nfeature_varname: (["time"], np.atleast_1d(nfeatures)),
        featuresize_varname: (["features"], npix_feature),
    }
    # Output coordinates
    coord_dict = {
        'time': (['time'], file_basetime),
        'lon': (['lon'], np.squeeze(out_lon.data[0, :])),
        'lat': (['lat'], np.squeeze(out_lat.data[:, 0])),
        'features': (['features'], np.arange(1, int(np.squeeze(nfeatures)) + 1),),
    }
    # Handle input file attribute for both netCDF string and Zarr Dataset
    if isinstance(reflectivity_file, str):
        input_file_attr = reflectivity_file
    else:
        # For Zarr/HEALPix input (xarray Dataset), create a descriptive string
        input_file_attr = f"HEALPix Zarr Dataset (time: {reflectivity_file.time.values})"
    
    # Output global attributes
    gattr_dict = {
        "Title": "Cloudid file from "
        + file_datestring[0:4]
        + "-"
        + file_datestring[4:6]
        + "-"
        + file_datestring[6:8]
        + " "
        + file_timestring[0:2]
        + ":"
        + file_timestring[2:4]
        + " UTC",
        'Contact': 'Zhe Feng, zhe.feng@pnnl.gov',
        'Institution': 'Pacific Northwest National Laboratory',
        'Created_on': time.ctime(time.time()),
        'Input_File': input_file_attr,
    }
    # Check for optional keyword steiner_params
    if 'steiner_params' in kwargs:
        # Add all parameters from the dictionary to the global attribute list
        for key, value in kwargs['steiner_params'].items():
            gattr_dict[key] = value

    # Check for optional keyword ds_pass
    if 'ds_pass' in kwargs:
        ds_pass = kwargs['ds_pass']
        if ds_pass is not None:
            # Get variable list from the DataSet
            pass_varname = list(ds_pass.data_vars)
            # Loop over each pass out variable and add to the output dictionary
            for ivar in pass_varname:
                pass_data = np.asarray(ds_pass[ivar].data)
                if pass_data.ndim == 2:
                    pass_data = np.expand_dims(pass_data, axis=0)
                var_dict[ivar] = (dim3d, pass_data, ds_pass[ivar].attrs)

    # Define xarray dataset
    ds_out = xr.Dataset(var_dict, coords=coord_dict, attrs=gattr_dict)
    # Define variable attributes
    ds_out['x'].attrs['long_name'] = 'X distance on the projection plane from the origin'
    ds_out['x'].attrs['units'] = 'm'
    ds_out['y'].attrs['long_name'] = 'Y distance on the projection plane from the origin'
    ds_out['y'].attrs['units'] = 'm'
    ds_out['lat'].attrs['long_name'] = 'Latitudes, y-coordinate in Cartesian system'
    ds_out['lat'].attrs['standard_name'] = 'latitude'
    ds_out['lat'].attrs['units'] = 'degrees_north'
    ds_out['lon'].attrs['long_name'] = 'Longitudes, x-coordinate in Cartesian system'
    ds_out['lon'].attrs['standard_name'] = 'longitude'
    ds_out['lon'].attrs['units'] = 'degrees_east'
    ds_out['time'].attrs['long_name'] = 'Base time in Epoch'
    ds_out['time'].attrs['units'] = 'Seconds since 1970-1-1'
    ds_out['base_time'].attrs['long_name'] = 'Base time in Epoch'
    ds_out['base_time'].attrs['units'] = 'Seconds since 1970-1-1'
    ds_out['radar_longitude'].attrs = radar_lon.attrs
    ds_out['radar_latitude'].attrs = radar_lat.attrs
    ds_out['longitude'].attrs = out_lon.attrs
    ds_out['latitude'].attrs = out_lat.attrs
    ds_out['dbz_comp'].attrs['long_name'] = \
        f'Composite Reflectivity ({sfc_dz_min}+ m above surface in each column)'
    ds_out['dbz_comp'].attrs['units'] = 'dBZ'
    ds_out['dbz_lowlevel'].attrs['long_name'] = \
        f'Composite Low-level Reflectivity ({sfc_dz_min}+ m above surface in each column)'
    ds_out['dbz_lowlevel'].attrs['units'] = 'dBZ'
    ds_out['conv_core'].attrs['long_name'] = \
        'Convective Core Mask After Reflectivity Threshold and Peakedness Steps '+\
        '(1 = convective, 0 = not convective)'
    ds_out['conv_core'].attrs['units'] = 'unitless'
    ds_out['conv_mask'].attrs['long_name'] = \
        'Convective Region Mask After Reflectivity Threshold, Peakedness, and Expansion Steps '+\
        '(1 = convective, 0 = not convective)'
    ds_out['conv_mask'].attrs['units'] = 'unitless'
    ds_out['conv_mask_inflated'].attrs['long_name'] = \
        f'Convective Region Mask Inflated by 5 km (each region is a separate number > 0)'
    ds_out['conv_mask_inflated'].attrs['units'] = 'unitless'
    ds_out['convsf'].attrs['long_name'] = f'Steiner Convective/Stratiform classification'
    ds_out['convsf'].attrs['units'] = 'unitless'
    ds_out['convsf'].attrs['comment'] = 'NAN:0, NO_SURF_ECHO:1, WEAK_ECHO:2, STRATIFORM:3, CONVECTIVE:4'
    ds_out['echotop10'].attrs['long_name'] = '10dBZ echo-top height'
    ds_out['echotop10'].attrs['units'] = 'm'
    ds_out['echotop10'].attrs['_FillValue'] = np.nan
    ds_out['echotop20'].attrs['long_name'] = '20dBZ echo-top height'
    ds_out['echotop20'].attrs['units'] = 'm'
    ds_out['echotop20'].attrs['_FillValue'] = np.nan
    ds_out['echotop30'].attrs['long_name'] = '30dBZ echo-top height'
    ds_out['echotop30'].attrs['units'] = 'm'
    ds_out['echotop30'].attrs['_FillValue'] = np.nan
    ds_out['echotop40'].attrs['long_name'] = '40dBZ echo-top height'
    ds_out['echotop40'].attrs['units'] = 'm'
    ds_out['echotop40'].attrs['_FillValue'] = np.nan
    ds_out['echotop50'].attrs['long_name'] = '50dBZ echo-top height'
    ds_out['echotop50'].attrs['units'] = 'm'
    ds_out['echotop50'].attrs['_FillValue'] = np.nan
    ds_out[feature_varname].attrs['long_name'] = 'Labeled feature number for tracking'
    ds_out[feature_varname].attrs['units'] = 'unitless'
    ds_out[feature_varname].attrs['_FillValue'] = 0
    ds_out[nfeature_varname].attrs['long_name'] = 'Number of features labeled'
    ds_out[nfeature_varname].attrs['units'] = 'unitless'
    ds_out[featuresize_varname].attrs['long_name'] = 'Number of pixels for each feature'
    ds_out[featuresize_varname].attrs['units'] = 'unitless'

    # Now check for optional arguments, add them to output dataset if provided
    if 'refl_bkg' in kwargs:
        ds_out['refl_bkg'] = (dim3d, np.expand_dims(kwargs['refl_bkg'], axis=0))
        ds_out['refl_bkg'].attrs['long_name'] = 'Steiner background reflectivity'
        ds_out['refl_bkg'].attrs['unit'] = 'dBZ'
    if 'peakedness' in kwargs:
        ds_out['peakedness'] = (dim3d, np.expand_dims(kwargs['peakedness'], axis=0))
        ds_out['peakedness'].attrs['long_name'] = 'Peakedness above background reflectivity'
        ds_out['peakedness'].attrs['unit'] = 'dB'
    if 'core_steiner_orig' in kwargs:
        ds_out['core_steiner_orig'] = (dim3d, np.expand_dims(kwargs['core_steiner_orig'], axis=0))
        ds_out['core_steiner_orig'].attrs['long_name'] = 'Steiner convective core before core area filter'
        ds_out['core_steiner_orig'].attrs['unit'] = 'unitless'

    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in ds_out.data_vars}

    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(cloudid_outfile, 'ab').close()
    # Write to netcdf file
    ds_out.to_netcdf(
        path=cloudid_outfile, mode='w', format='NETCDF4', unlimited_dims='time', encoding=encoding
    )
    return cloudid_outfile

# ----------------------------------------------------------------------------------
def write_radar_featureid(
        cloudid_outfile,
        file_basetime,
        file_datestring,
        file_timestring,
        out_lon,
        out_lat,
        x_coords,
        y_coords,
        dbz_comp,
        dbz_lowlevel,
        convsf,
        conv_core,
        cell_number,
        feature_pixel_type,
        echotop10,
        echotop20,
        echotop30,
        echotop40,
        echotop50,
        feature_number,
        npix_feature,
        nfeatures,
        reflectivity_file,
        config,
        **kwargs,
):
    """
    Writes radar reflectivity-based MCS candidate feature (cloudid) variables
    to netCDF file.

    Unlike write_radar_cellid (which labels individual convective cells for
    cell tracking), this writes contiguous convective-system "features"
    identified by the Tb-style detect-and-grow approach (label_and_grow_features)
    applied to column-maximum reflectivity, plus the Steiner convective/
    stratiform classification and a labeled convective cell-count map
    (cell_number) used downstream to classify each feature as MCS, multi-cell,
    single-cell, or stratiform.

    Args:
        cloudid_outfile: str
            Output cloudid netCDF file name.
        file_basetime: np.array(float)
            Base time in epoch seconds.
        file_datestring: str
            Date string in 'YYYYMMDD' format.
        file_timestring: str
            Time string in 'HHMMSS' format.
        out_lon: xr.DataArray(float)
            Output longitude 2D array.
        out_lat: xr.DataArray(float)
            Output latitude 2D array.
        x_coords: np.array(float)
            X coordinates array [m].
        y_coords: np.array(float)
            Y coordinates array [m].
        dbz_comp: xr.DataArray(float)
            Composite (column-maximum) reflectivity 2D array.
        dbz_lowlevel: xr.DataArray(float)
            Low-level composite reflectivity 2D array.
        convsf: np.ndarray(int)
            Steiner convective/stratiform classification 2D array.
        conv_core: np.ndarray(int)
            Steiner convective core mask 2D array (score, after small-core
            removal).
        cell_number: np.ndarray(int)
            Labeled, size-sorted convective cell ID 2D array (derived from the
            Steiner score_orig/score_dilate diagnostic mask; 0 = not a cell).
        feature_pixel_type: np.ndarray(int)
            Per-pixel feature classification from label_and_grow_features
            (1=core, 2=secondary, 3=tertiary, 4=other, 5=clear) 2D array.
        echotop10, echotop20, echotop30, echotop40, echotop50: np.ndarray(float)
            Echo-top height 2D arrays for 10/20/30/40/50 dBZ thresholds [m].
        feature_number: np.ndarray(int)
            Labeled, size-sorted convective-system feature number 2D array
            (largest = 1; 0 = not part of any feature).
        npix_feature: np.ndarray(int)
            Number of pixels for each labeled feature, 1D array.
        nfeatures: int
            Number of labeled features.
        reflectivity_file: str or xr.Dataset
            Input reflectivity file name, or Xarray Dataset for in-memory
            (e.g. combined multi-file batched) input.
        config: dict
            Configuration dictionary.
        **kwargs: optional arguments
            feature_params: dict
                label_and_grow_features parameters, written as global attrs.
            steiner_params: dict
                Steiner classification parameters, written as global attrs.
            refl_bkg: np.ndarray(float)
                Steiner background reflectivity 2D array.
            peakedness: np.ndarray(float)
                Steiner peakedness 2D array.
            conv_feature_number: np.ndarray(int)
                Labeled convective feature number 2D array: the Steiner convective pixels dilated
                by config['conv_dilate_radius_km'] and grouped into 8-connected regions, sorted by
                size (largest = 1; 0 = not part of any region).
            cell_number_inflated: np.ndarray(int)
                Inflated convective cell mask 2D array: the Steiner dilated cells (score_dilate) grown outward
                by the radii config['radii_expand'] (idcells_reflectivity.py), numbered by size (largest = 1; 0 = no cell).
            cell_cluster_number: np.ndarray(int)
                Cell cluster number 2D array: the 8-connected grid points of the binary cell_number_inflated (> 0),
                labeled and sorted by size (largest = 1; 0 = not in a cluster).
            ds_pass: xarray.Dataset
                Additional dataset to pass through to output.

    Returns:
        cloudid_outfile: str
            Output cloudid netCDF file name.
    """
    feature_varname = config.get("feature_varname", "feature_number")
    nfeature_varname = config.get("nfeature_varname", "nfeatures")
    featuresize_varname = config.get("featuresize_varname", "npix_feature")

    def _values(da):
        """
        The data of a DataArray (lazy or not), or the value itself.

        Args:
            da: xarray DataArray or array-like

        Returns:
            values: array-like
        """
        return da.data if isinstance(da, xr.DataArray) else da

    # Define output variables
    dim3d = ["time", "lat", "lon"]
    var_dict = {
        'base_time': (["time"], file_basetime),
        'longitude': (['lat', 'lon'], _values(out_lon)),
        'latitude': (['lat', 'lon'], _values(out_lat)),
        'x': (['lon'], x_coords),
        'y': (['lat'], y_coords),
        'dbz_comp': (dim3d, np.expand_dims(_values(dbz_comp), axis=0)),
        'dbz_lowlevel': (dim3d, np.expand_dims(_values(dbz_lowlevel), axis=0)),
        'convsf': (dim3d, np.expand_dims(convsf, axis=0)),
        'conv_core': (dim3d, np.expand_dims(conv_core, axis=0)),
        'cell_number': (dim3d, np.expand_dims(cell_number, axis=0)),
        'feature_pixel_type': (dim3d, np.expand_dims(feature_pixel_type, axis=0)),
        'echotop10': (dim3d, np.expand_dims(echotop10, axis=0)),
        'echotop20': (dim3d, np.expand_dims(echotop20, axis=0)),
        'echotop30': (dim3d, np.expand_dims(echotop30, axis=0)),
        'echotop40': (dim3d, np.expand_dims(echotop40, axis=0)),
        'echotop50': (dim3d, np.expand_dims(echotop50, axis=0)),
        feature_varname: (dim3d, np.expand_dims(feature_number, axis=0)),
        nfeature_varname: (["time"], np.atleast_1d(nfeatures)),
        featuresize_varname: (["features"], npix_feature),
    }
    # Optional convective feature labels (dilated convective mask)
    if kwargs.get('conv_feature_number') is not None:
        var_dict['conv_feature_number'] = (dim3d, np.expand_dims(kwargs['conv_feature_number'], axis=0))
    # Optional inflated cells and their clusters (config radii_expand)
    for inflated_name in ('cell_number_inflated', 'cell_cluster_number'):
        if kwargs.get(inflated_name) is not None:
            var_dict[inflated_name] = (dim3d, np.expand_dims(kwargs[inflated_name], axis=0))

    # Output coordinates
    coord_dict = {
        'time': (['time'], file_basetime),
        'lon': (['lon'], np.squeeze(_values(out_lon)[0, :])),
        'lat': (['lat'], np.squeeze(_values(out_lat)[:, 0])),
        'features': (['features'], np.arange(1, int(np.squeeze(nfeatures)) + 1),),
    }

    # Handle input file attribute for both netCDF string and in-memory Dataset
    if isinstance(reflectivity_file, str):
        input_file_attr = reflectivity_file
    else:
        # For a combined/in-memory Dataset (e.g. combine_files batching), note
        # the time this frame came from instead of a source filename.
        input_file_attr = f"In-memory Dataset (time: {file_datestring}_{file_timestring})"

    # Output global attributes
    gattr_dict = {
        "Title": "Cloudid file from "
        + file_datestring[0:4]
        + "-"
        + file_datestring[4:6]
        + "-"
        + file_datestring[6:8]
        + " "
        + file_timestring[0:2]
        + ":"
        + file_timestring[2:4]
        + " UTC",
        'Contact': 'Zhe Feng, zhe.feng@pnnl.gov',
        'Institution': 'Pacific Northwest National Laboratory',
        'Created_on': time.ctime(time.time()),
        'Input_File': input_file_attr,
    }
    # Check for optional keyword feature_params
    if 'feature_params' in kwargs:
        for key, value in kwargs['feature_params'].items():
            gattr_dict[key] = value
    # Check for optional keyword steiner_params
    if 'steiner_params' in kwargs:
        for key, value in kwargs['steiner_params'].items():
            gattr_dict[key] = value

    # Check for optional keyword ds_pass
    if 'ds_pass' in kwargs:
        ds_pass = kwargs['ds_pass']
        if ds_pass is not None:
            pass_varname = list(ds_pass.data_vars)
            for ivar in pass_varname:
                pass_data = np.asarray(ds_pass[ivar].data)
                if pass_data.ndim == 2:
                    pass_data = np.expand_dims(pass_data, axis=0)
                var_dict[ivar] = (dim3d, pass_data, ds_pass[ivar].attrs)

    # Define xarray dataset
    ds_out = xr.Dataset(var_dict, coords=coord_dict, attrs=gattr_dict)

    # Define variable attributes
    ds_out['x'].attrs['long_name'] = 'X distance on the projection plane from the origin'
    ds_out['x'].attrs['units'] = 'm'
    ds_out['y'].attrs['long_name'] = 'Y distance on the projection plane from the origin'
    ds_out['y'].attrs['units'] = 'm'
    ds_out['lat'].attrs['long_name'] = 'Latitudes, y-coordinate in Cartesian system'
    ds_out['lat'].attrs['standard_name'] = 'latitude'
    ds_out['lat'].attrs['units'] = 'degrees_north'
    ds_out['lon'].attrs['long_name'] = 'Longitudes, x-coordinate in Cartesian system'
    ds_out['lon'].attrs['standard_name'] = 'longitude'
    ds_out['lon'].attrs['units'] = 'degrees_east'
    ds_out['time'].attrs['long_name'] = 'Base time in Epoch'
    ds_out['time'].attrs['units'] = 'Seconds since 1970-1-1'
    ds_out['base_time'].attrs['long_name'] = 'Base time in Epoch'
    ds_out['base_time'].attrs['units'] = 'Seconds since 1970-1-1'
    if hasattr(out_lon, 'attrs'):
        ds_out['longitude'].attrs = out_lon.attrs
    if hasattr(out_lat, 'attrs'):
        ds_out['latitude'].attrs = out_lat.attrs
    ds_out['dbz_comp'].attrs['long_name'] = 'Composite (column-maximum) reflectivity'
    ds_out['dbz_comp'].attrs['units'] = 'dBZ'
    ds_out['dbz_comp'].attrs['_FillValue'] = np.nan
    ds_out['dbz_lowlevel'].attrs['long_name'] = 'Low-level composite reflectivity'
    ds_out['dbz_lowlevel'].attrs['units'] = 'dBZ'
    ds_out['dbz_lowlevel'].attrs['_FillValue'] = np.nan
    ds_out['convsf'].attrs['long_name'] = 'Steiner Convective/Stratiform classification'
    ds_out['convsf'].attrs['units'] = 'unitless'
    ds_out['convsf'].attrs['comment'] = 'NAN:0, NO_SURF_ECHO:1, WEAK_ECHO:2, STRATIFORM:3, CONVECTIVE:4'
    ds_out['convsf'].attrs['_FillValue'] = 0
    ds_out['conv_core'].attrs['long_name'] = \
        'Convective core mask after reflectivity threshold and peakedness steps ' + \
        '(1 = convective, 0 = not convective)'
    ds_out['conv_core'].attrs['units'] = 'unitless'
    ds_out['conv_core'].attrs['_FillValue'] = 0
    ds_out['cell_number'].attrs['long_name'] = \
        'Labeled convective cell number, sorted by size (largest=1; derived from Steiner score)'
    ds_out['cell_number'].attrs['units'] = 'unitless'
    ds_out['cell_number'].attrs['_FillValue'] = 0
    if 'conv_feature_number' in ds_out:
        ds_out['conv_feature_number'].attrs['long_name'] = \
            'Labeled convective feature number: Steiner convective pixels dilated by a disc and grouped ' + \
            'into 8-connected regions, sorted by size (largest=1)'
        ds_out['conv_feature_number'].attrs['units'] = 'unitless'
        ds_out['conv_feature_number'].attrs['_FillValue'] = 0
        ds_out['conv_feature_number'].attrs['dilation_radius_km'] = float(config.get("conv_dilate_radius_km", 0))
    if 'cell_number_inflated' in ds_out:
        ds_out['cell_number_inflated'].attrs['long_name'] = \
            'Inflated convective cell number: the Steiner dilated cells grown outward by radii_expand, sorted by size (largest=1)'
        ds_out['cell_number_inflated'].attrs['comment'] = \
            'The mask of the cell tracking (expand_conv_core of score_dilate); cell numbers are those of the cells before the expansion'
        ds_out['cell_number_inflated'].attrs['units'] = 'unitless'
        ds_out['cell_number_inflated'].attrs['_FillValue'] = 0
        ds_out['cell_number_inflated'].attrs['radii_expand_km'] = np.asarray(config.get("radii_expand"), dtype=float)
        ds_out['cell_number_inflated'].attrs['expand_method'] = str(config.get("expand_method", "fast"))
    if 'cell_cluster_number' in ds_out:
        ds_out['cell_cluster_number'].attrs['long_name'] = \
            'Cell cluster number: the 8-connected grid points of the binary cell_number_inflated (> 0), labeled and sorted by size (largest=1)'
        ds_out['cell_cluster_number'].attrs['comment'] = \
            'Connected groups of the inflated convective cells, labeled with 8-connectivity and sorted by size (ftfunctions.sort_renumber); 0 = not in a cluster'
        ds_out['cell_cluster_number'].attrs['units'] = 'unitless'
        ds_out['cell_cluster_number'].attrs['_FillValue'] = 0
    ds_out['feature_pixel_type'].attrs['long_name'] = \
        'Per-pixel feature classification: 1=core, 2=secondary, 3=tertiary, 4=other, 5=clear'
    ds_out['feature_pixel_type'].attrs['units'] = 'unitless'
    ds_out['echotop10'].attrs['long_name'] = '10dBZ echo-top height'
    ds_out['echotop10'].attrs['units'] = 'm'
    ds_out['echotop10'].attrs['_FillValue'] = np.nan
    ds_out['echotop20'].attrs['long_name'] = '20dBZ echo-top height'
    ds_out['echotop20'].attrs['units'] = 'm'
    ds_out['echotop20'].attrs['_FillValue'] = np.nan
    ds_out['echotop30'].attrs['long_name'] = '30dBZ echo-top height'
    ds_out['echotop30'].attrs['units'] = 'm'
    ds_out['echotop30'].attrs['_FillValue'] = np.nan
    ds_out['echotop40'].attrs['long_name'] = '40dBZ echo-top height'
    ds_out['echotop40'].attrs['units'] = 'm'
    ds_out['echotop40'].attrs['_FillValue'] = np.nan
    ds_out['echotop50'].attrs['long_name'] = '50dBZ echo-top height'
    ds_out['echotop50'].attrs['units'] = 'm'
    ds_out['echotop50'].attrs['_FillValue'] = np.nan
    ds_out[feature_varname].attrs['long_name'] = \
        'Labeled convective-system feature number for tracking (detect-and-grow on column-max reflectivity)'
    ds_out[feature_varname].attrs['units'] = 'unitless'
    ds_out[feature_varname].attrs['_FillValue'] = 0
    ds_out[nfeature_varname].attrs['long_name'] = 'Number of features labeled'
    ds_out[nfeature_varname].attrs['units'] = 'unitless'
    ds_out[featuresize_varname].attrs['long_name'] = 'Number of pixels for each feature'
    ds_out[featuresize_varname].attrs['units'] = 'unitless'

    # Now check for optional diagnostic arguments
    if 'refl_bkg' in kwargs and kwargs['refl_bkg'] is not None:
        ds_out['refl_bkg'] = (dim3d, np.expand_dims(kwargs['refl_bkg'], axis=0))
        ds_out['refl_bkg'].attrs['long_name'] = 'Steiner background reflectivity'
        ds_out['refl_bkg'].attrs['units'] = 'dBZ'
    if 'peakedness' in kwargs and kwargs['peakedness'] is not None:
        ds_out['peakedness'] = (dim3d, np.expand_dims(kwargs['peakedness'], axis=0))
        ds_out['peakedness'].attrs['long_name'] = 'Peakedness above background reflectivity'
        ds_out['peakedness'].attrs['units'] = 'dB'

    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in ds_out.data_vars}

    # Touch output file so HDF5 1.14.x H5Fis_accessible() probe does not
    # fail with ENOENT and emit spurious diagnostics to stderr
    open(cloudid_outfile, 'ab').close()
    # Write to netcdf file
    ds_out.to_netcdf(
        path=cloudid_outfile, mode='w', format='NETCDF4', unlimited_dims='time', encoding=encoding
    )
    return cloudid_outfile