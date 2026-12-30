"""
SL3D classification of 3D radar echo: convective, stratiform and anvil.
"""
import logging
import numpy as np
import math
from scipy import ndimage
import warnings
from pyflextrkr.echotop_func import echotop_height_fast as echotop_height

def run_sl3d(ds, config):
    """
    Process 3D radar dataset to get SL3D variables

    Args:
        ds: Xarray Dataset
            Dataset object
        config: dictionary
            Dictionary containing config parameters

    Returns:
        data_dict: dictionary
            (also the bool masks observed_comp and observed_lowlevel, which have no attributes and are not output variables)
            Dictionary containing output variables
    """

    x_dimname = config['x_dimname']
    y_dimname = config['y_dimname']
    z_dimname = config['z_dimname']
    x_coordname = config['x_coordname']
    y_coordname = config['y_coordname']
    z_coordname = config['z_coordname']
    reflectivity_varname = config['reflectivity_varname']
    meltlevel_varname = config['meltlevel_varname']
    echotop_gap = config.get('echotop_gap', 0)
    dbz_lowlevel_asl = config.get('dbz_lowlevel_asl', 2.0)
    fillval = config.get('fillval', -9999)
    # Heights [km] of the levels to use (None: all levels of the input)
    sl3d_heights = config.get('sl3d_heights', None)
    # Values of the reflectivity variable that mean no echo (float32, as the data), and whether the classification keeps them
    noecho_values = np.asarray(config.get('reflectivity_noecho_values', None) or [], dtype=np.float32)
    noecho_as_value = config.get('sl3d_noecho_as_value', False)

    # Get data dimensions
    nx = ds.sizes[x_dimname]
    ny = ds.sizes[y_dimname]
    nz = ds.sizes[z_dimname]
    # Get data coordinates
    # lon2d = ds[x_coordname].data
    # lat2d = ds[y_coordname].data
    x_coord = ds[x_coordname].squeeze().data
    y_coord = ds[y_coordname].squeeze().data
    height = ds[z_coordname].squeeze().data
    # Check coordinate dimensions
    if (y_coord.ndim == 1) | (x_coord.ndim == 1):
        # Mesh 1D coordinate into 2D
        lon2d, lat2d = np.meshgrid(x_coord, y_coord)
    elif (y_coord.ndim == 2) | (x_coord.ndim == 2):
        lon2d = x_coord
        lat2d = y_coord
    # Get data time
    Analysis_time = ds['time'].dt.strftime('%Y-%m-%dT%H:%M:%S').item()
    Analysis_month = ds['time'].dt.strftime('%m').item()
    # Get data variables
    # (copies: the values are changed below and must not change the input Dataset)
    refl3d = ds[reflectivity_varname].squeeze().copy(deep=True)
    meltinglevelheight = np.array(ds[meltlevel_varname].squeeze().data, dtype=float, copy=True)
    # Replace fillval with NaN, unless it is the flag of no echo in the input (e.g., -9999 in the regridded GridRad files): that is an
    # observed pixel, not missing data
    if np.float32(fillval) not in noecho_values:
        refl3d = refl3d.where(refl3d != fillval)

    # Use only some of the vertical levels (default: all)
    if sl3d_heights is not None:
        klev = [int(np.argmin(np.abs(height - h))) for h in sl3d_heights]
        # Stop if a height is not a level of the input
        if np.max(np.abs(height[klev] - np.asarray(sl3d_heights, dtype=float))) > 0.01:
            raise ValueError(f"sl3d_heights {sl3d_heights} are not all levels of the input {height.tolist()}")
        refl3d = refl3d.isel({z_dimname: klev})
        height = height[klev]
        nz = len(klev)

    # Flag values that mean the radar sees no echo (e.g., -99 in MRMS). They are no reflectivity, so they are set to missing,
    # except in the classification with sl3d_noecho_as_value (it reproduces the IDL MRMS MCS-IDC data, for comparison only)
    refl3d_class = refl3d
    # (pixels that the radar observes, with or without echo)
    observed = np.isfinite(refl3d.data)
    if len(noecho_values) > 0:
        refl3d_noflag = refl3d.where(~np.isin(refl3d.data, noecho_values))
        if not noecho_as_value:
            refl3d_class = refl3d_noflag
        refl3d = refl3d_noflag
    # Optional: reflectivity below this value is no echo in the classification (default None: every value is used). Radars that
    # report very weak echo (e.g., MRMS, down to -30 dBZ) otherwise get many weak "convective" pixels from the peakedness test
    min_dbz = config.get('sl3d_min_reflectivity', None)
    if min_dbz is not None:
        keep = refl3d_class >= min_dbz
        if noecho_as_value and len(noecho_values) > 0:
            keep = keep | np.isin(refl3d_class.data, noecho_values)
        refl3d_class = refl3d_class.where(keep)
    reflArray = refl3d_class.data
    # Optional: the value [dBZ] of observed pixels without echo in the background of the peakedness test (default None: they are left
    # out of the background). Only the background: they are no echo in all the other tests, and unobserved pixels stay missing
    noecho_fill = config.get('sl3d_noecho_fill', None)
    if noecho_fill is not None and noecho_as_value:
        raise ValueError("sl3d_noecho_fill and sl3d_noecho_as_value: True exclude each other")
    noecho = observed & ~np.isfinite(reflArray) if noecho_fill is not None else None

    # Replace missing melting level height (default -2., consistent with IDL version)
    if np.isfinite(meltinglevelheight).any() or 'sl3d_meltlevel_fill' in config:
        # Missing at some pixels (e.g., in winter): the whole column is below freezing, so the melting level is below the ground
        meltinglevelheight[np.isnan(meltinglevelheight)] = sl3d_params(config)['sl3d_meltlevel_fill']
    else:
        # Missing everywhere: there are no data for this time, use the climatology by month and latitude (gridrad_sl3d)
        logging.getLogger(__name__).warning(f"{Analysis_time}: no {meltlevel_varname} data, SL3D uses the climatology of the melting level")
        meltinglevelheight = None

    # Get low-level reflectivity
    idx_low = np.argmin(np.abs(height - dbz_lowlevel_asl))
    dbz_lowlevel = np.array(refl3d.data[idx_low,:,:])
    # Optional: where the radar does not observe this level (e.g., it is below high terrain), take the next observed level above it, up
    # to this height [km] (default None: no filling). No echo at an observed level stays no echo
    fill_height = config.get('dbz_lowlevel_fill_height', None)
    gap = ~observed[idx_low]
    if fill_height is not None:
        for k in range(idx_low + 1, nz):
            if height[k] > fill_height + 1e-6:
                break
            dbz_lowlevel = np.where(gap, refl3d.data[k], dbz_lowlevel)
            gap &= ~observed[k]
    # Get column-maximum reflectivity (composite)
    dbz_comp = refl3d.max(dim=z_dimname).data

    x = {
        'values': lon2d,
        'n': nx,
    }
    y = {
        'values': lat2d,
        'n': ny,
    }
    z = {
        'values': height,
        'n': nz,
    }
    Z_H = {
        'values': reflArray,
        'missing': np.nan,
    }
    data = {
        'x': x,
        'y': y,
        'z': z,
        # 'nobs': Nradobs,
        # 'necho': Nradecho,
        'Z_H': Z_H,
        'Analysis_month': Analysis_month,
        'noecho': noecho,
    }

    # Perform SL3D classification
    sl3d = gridrad_sl3d(data, config, zmelt=meltinglevelheight)

    # Calculate echo-top heights for various reflectivity thresholds
    shape_2d = sl3d.shape
    echotop10 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=10, gap=echotop_gap, min_thick=0)
    echotop20 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=20, gap=echotop_gap, min_thick=0)
    echotop30 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=30, gap=echotop_gap, min_thick=0)
    echotop40 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=40, gap=echotop_gap, min_thick=0)
    echotop45 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=45, gap=echotop_gap, min_thick=0)
    echotop50 = echotop_height(refl3d, height, z_dimname, shape_2d,
                                dbz_thresh=50, gap=echotop_gap, min_thick=0)

    # Put variables in dictionary
    data_dict= {
        'reflectivity_lowlevel': dbz_lowlevel,
        'reflectivity_comp': dbz_comp,
        'sl3d': sl3d,
        'echotop10': echotop10,
        'echotop20': echotop20,
        'echotop30': echotop30,
        'echotop40': echotop40,
        'echotop45': echotop45,
        'echotop50': echotop50,
        # Pixels that the radar observes, with or without echo: the two reflectivity fields are missing both without echo and without
        # radar data. Used by the PF step (idclouds_tbpf.linkpf_field), not written to the files
        'observed_lowlevel': ~gap,
        'observed_comp': observed.any(axis=0),
    }
    # Variable attributes
    attrs_dict = {
        'reflectivity_lowlevel': {
            'long_name': f'Low-level reflectivity ({dbz_lowlevel_asl:.1f} km)',
            'units': 'dBZ',
            '_FillValue': np.nan,
        },
        'reflectivity_comp': {
            'long_name': 'Composite (column maximum) reflectivity',
            'units': 'dBZ',
            '_FillValue': np.nan,
        },
        'sl3d': {
            'long_name': 'SL3D classification category',
            'units': 'unitless',
            'comments': '0:NoEcho, 1:ConvectiveUpdraft, 2:Convection, ' + \
                        '3:PrecipitatingStratiform, 4:Non-PrecipitatingStratiform, 5:Anvil',
            '_FillValue': 0,
        },
        'echotop10': {
            'long_name': '10 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
        'echotop20': {
            'long_name': '20 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
        'echotop30': {
            'long_name': '30 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
        'echotop40': {
            'long_name': '40 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
        'echotop45': {
            'long_name': '45 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
        'echotop50': {
            'long_name': '50 dBZ echo top height',
            'units': 'km',
            '_FillValue': np.nan,
        },
    }
    return data_dict, attrs_dict

#-----------------------------------------------------------------------------------------
def sl3d_params(config):
    """
    The SL3D thresholds and options, from the config or their defaults.

    The default thresholds are those of the original SL3D code (Starzec et al. 2017 MWR; IDL code by Cameron R. Homeyer,
    chomeyer@ou.edu), which was written for GridRad (about 2 km, 1 km levels). Lengths are in km, so that they work on any grid.

    Args:
        config: dictionary
            Dictionary containing config parameters (every key below is optional).

    Returns:
        params: dictionary
            All the keys below with their values.
    """
    defaults = {
        # --- Horizontal windows ---
        'background_Box': 12.,                # [km] half width of the background box to calculate peakedness
        'sl3d_window': 'local',               # 'local': box in pixels from the local grid spacing; 'uniform': one box for the domain
        'sl3d_background_method': 'nanmedian',  # 'nanmedian': missing data are ignored; 'scipy': the old filter (not defined for NaN)
        'sl3d_neighbor_size': 3,              # [pixels, odd] width of the neighborhood tests (3: the adjacent pixels)
        # --- Heights [km] ---
        'sl3d_lowlevel_height': 3.0,          # level of the stratiform rain test
        'sl3d_gapfill_height': 4.0,           # level that fills missing echo at sl3d_lowlevel_height
        'sl3d_anvil_height': 5.0,             # no echo from sl3d_lowlevel_height to this height: anvil
        'sl3d_peakedness_maxheight': 9.0,     # top of the layer for peakedness
        'sl3d_aml_offset': 1.0,               # distance above the melting level where "above melting level" starts
        'sl3d_meltlevel_fill': -2.0,          # melting level where it is missing (as in the IDL version); without any data: see run_sl3d
        # --- Reflectivity thresholds ---
        'ReflThresh_lowlevel_gap': 20.,       # [dBZ] minimum reflectivity to fill low-level coverage gaps
        'strat_EchoThresh_3km': 20.,          # [dBZ] stratiform rain at sl3d_lowlevel_height
        'strat_EchoThresh_lt3km': 10.0,       # [dBZ] stratiform rain below sl3d_lowlevel_height
        'sl3d_echo_thresh': 0.0,              # [dBZ] minimum reflectivity that counts as echo aloft
        'col_peakedness_frac': 0.3,           # fraction of the column exceeding the peakedness threshold to be convective
        'sl3d_peakedness_max': 10.0,          # [dB] peakedness threshold at 0 dBZ
        'sl3d_peakedness_min': 4.0,           # [dB] lowest peakedness threshold
        'sl3d_peakedness_coef': 337.5,        # [dBZ^2/dB] decrease of the threshold: max - Z^2 / coef
        'abs_ConvThres_aml': 45.,             # [dBZ] above the melting level to be convective
        'sl3d_etop_dbz': 25.0,                # [dBZ] echo-top reflectivity of the echo-top test
        'etop25dBZ_Thresh': 10.0,             # [km] echo-top height to be convective
        'neighbor_CompReflThresh': 25.,       # [dBZ] composite reflectivity for neighbor points to be convective
        'updraft_ReflGradiant_Thresh': 8.0,   # [dB/km] increase of reflectivity with height to be updraft
        'updraft_ReflGradiant_MaxHeight': 7.0,  # [km] highest level of the gradient test
        'updraft_CompRefl_Thresh': 40.0,      # [dBZ] composite reflectivity to be updraft
        # --- Neighborhood fractions ---
        'sl3d_min_neighbor_frac': 0.15,       # convection / updraft with a smaller neighborhood fraction is removed (single pixels)
        'sl3d_updraft_echo_frac': 0.7,        # neighborhood fraction with echo needed by the gradient test
    }
    params = {k: config.get(k, v) for k, v in defaults.items()}
    # Stop on a wrong option rather than silently using another one
    if params['sl3d_window'] not in ('local', 'uniform'):
        raise ValueError(f"sl3d_window must be 'local' or 'uniform', not {params['sl3d_window']!r}")
    if params['sl3d_background_method'] not in ('nanmedian', 'scipy'):
        raise ValueError(f"sl3d_background_method must be 'nanmedian' or 'scipy', not {params['sl3d_background_method']!r}")
    if int(params['sl3d_neighbor_size']) % 2 != 1:
        raise ValueError("sl3d_neighbor_size must be an odd number of pixels")
    return params


def background_halfwidth(lon2d, lat2d, config, params):
    """
    Half width of the background box in pixels, in y and x, for every row of the grid.

    Args:
        lon2d, lat2d: np.array [y, x]
            Coordinates of the grid (degrees for area_method 'latlon' and for radardatasource 'gridrad').
        config: dictionary
            Config (area_method, pixel_radius, radardatasource).
        params: dictionary
            SL3D parameters (sl3d_params): background_Box, sl3d_window.

    Returns:
        hy, hx: int arrays [y]
            Half width [pixels], at least 1. The box has 2 * h + 1 pixels.
    """
    ny, nx = lat2d.shape
    box = params['background_Box']
    if params['sl3d_window'] == 'uniform':
        # One box for the whole domain, truncated to whole pixels as in the original code
        if config.get('radardatasource') == 'gridrad' or config.get('area_method', 'fixed') == 'latlon':
            # 111.11 km per degree (0.108 degree for 12 km), at the latitude of the center of the domain
            dx_deg = abs(lon2d[0, 1] - lon2d[0, 0])
            ymid = 0.5 * (lat2d[-1, 0] + lat2d[0, 0])
            h = int(box * 0.009 / (dx_deg * math.cos(math.radians(ymid))))
        else:
            h = int(box / config['pixel_radius'])
        hy = hx = np.full(ny, max(h, 1), dtype=int)
        return hy, hx
    # Local grid spacing: from the coordinates for lat/lon grids, else the constant pixel_radius
    if config.get('area_method', 'fixed') == 'latlon':
        km_per_deg = np.pi * 6371.0 / 180.0
        # Spacing of every row: mean over the row in x, between rows in y
        dx = np.abs(np.nanmean(np.gradient(lon2d, axis=1), axis=1)) * km_per_deg * np.cos(np.radians(np.nanmean(lat2d, axis=1)))
        dy = np.abs(np.nanmean(np.gradient(lat2d, axis=0), axis=1)) * km_per_deg
    else:
        dx = dy = np.full(ny, float(config['pixel_radius']))
    # Nearest whole number of pixels, at least one
    hx = np.maximum(np.rint(box / dx).astype(int), 1)
    hy = np.maximum(np.rint(box / dy).astype(int), 1)
    return hy, hx


def nanmedian_at_echo(field, hy, hx, chunk=200000, box_field=None):
    """
    Median of the valid values in a box around every valid pixel of a 2D field (missing data are ignored).

    Only valid pixels are calculated, which makes it faster than a filter of the full field. The box is cut at the domain edge.

    Args:
        field: np.array [y, x]
            2D field with NaN for missing data.
        hy, hx: int arrays [y]
            Half width of the box [pixels] for every row.
        chunk: int (default: 200000)
            Number of pixels calculated at once (limits the memory).
        box_field: np.array [y, x] (default: None)
            Field whose values in the box are used (e.g. field with a value where there is no echo); None: field itself.

    Returns:
        background: np.array [y, x]
            Median, NaN where the field is missing.
    """
    box_field = field if box_field is None else box_field
    background = np.full(field.shape, np.nan, dtype=field.dtype)
    yidx, xidx = np.nonzero(np.isfinite(field))
    # Loop over the distinct box sizes (a few latitude bands)
    for by, bx in sorted(set(zip(hy.tolist(), hx.tolist()))):
        in_band = (hy[yidx] == by) & (hx[yidx] == bx)
        yb, xb = yidx[in_band], xidx[in_band]
        if len(yb) == 0:
            continue
        # View of the box around every pixel; outside of the domain is missing
        padded = np.pad(box_field, ((by, by), (bx, bx)), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * by + 1, 2 * bx + 1))
        # Loop over chunks of pixels
        for i in range(0, len(yb), chunk):
            yc, xc = yb[i:i + chunk], xb[i:i + chunk]
            # Sort the values of each box (NaN is sorted last) and take the middle of the valid ones
            values = np.sort(windows[yc, xc].reshape(len(yc), -1), axis=1)
            nvalid = np.isfinite(values).sum(axis=1)
            row = np.arange(len(yc))
            background[yc, xc] = 0.5 * (values[row, (nvalid - 1) // 2] + values[row, nvalid // 2])
    return background


def layer_thickness(height):
    """
    Thickness of the layer that every level stands for: from half way to the level below to half way to the level above.

    Args:
        height: np.array [z]
            Heights of the levels [km], ascending.

    Returns:
        thickness: np.array [z]
            Thickness [km] (1 for a single level).
    """
    if len(height) == 1:
        return np.ones(1)
    return np.abs(np.gradient(np.asarray(height, dtype=float)))


def gridrad_sl3d(data, config, **kwargs):
    """
    Classify radar echoes using the Storm Labeling in 3-D (SL3D) algorithm

    SL3D classification types:
    0 - No echo,
    1 - Convective Updraft, 2 - Convection, 3 - Precipitating Stratiform,
    4 - Non-Precipitating Stratiform, 5 - Anvil

    The fraction of the column is weighted by the layer thickness and the vertical gradient is per km, so the levels do not have to
    be evenly spaced; for 1 km levels both are those of the original code.

    Args:
        data: dictionary
            Dictionary containing input variables. Optional: noecho, a bool array [z, y, x] of the observed pixels without echo, which
            have the value sl3d_noecho_fill in the background of the peakedness test
        config: dictionary
            Dictionary containing config parameters (see sl3d_params)
        zmelt: float, or np.array (1D or 2D), optional
            Melting level height

    Returns:
        sl3dclass: np.array
            SL3D classification types
    """
    params = sl3d_params(config)
    nbsize = int(params['sl3d_neighbor_size'])

    # Extract dimension sizes and data for ease (a copy: the gap filling must not change the input)
    nx, ny, nz = data['x']['n'], data['y']['n'], data['z']['n']
    height = np.asarray(data['z']['values'], dtype=float)
    refl = np.array(data['Z_H']['values'], copy=True)
    finite = np.isfinite(refl)
    zcol = height.reshape(nz, 1, 1)
    thickness = layer_thickness(height).reshape(nz, 1, 1)
    # Background box in pixels
    lon2d, lat2d = data['x']['values'], data['y']['values']
    hy, hx = background_halfwidth(lon2d, lat2d, config, params)

    # Index of the highest level at or below a height (the lowest level if all are above it)
    level_below = lambda h: max(int(np.searchsorted(height, h + 1e-6, side='right')) - 1, 0)
    klow = level_below(params['sl3d_lowlevel_height'])
    kgap = level_below(params['sl3d_gapfill_height'])
    kanvil = level_below(params['sl3d_anvil_height'])
    kpeak = level_below(params['sl3d_peakedness_maxheight'])

    # Melting level height [y, x]
    zmelt = kwargs.get('zmelt', None)
    zmelt = None if zmelt is None else np.squeeze(np.asarray(zmelt, dtype=float))
    if zmelt is not None and (zmelt.ndim == 2 or (zmelt.ndim == 0 and zmelt > 0.0)):
        zml = np.broadcast_to(zmelt, (ny, nx))
    else:
        # No melting level provided: 50th percentile melting level climatology in the U.S. (by month and latitude)
        a = [7.072, 7.896, 8.558, 7.988, 7.464, 6.728, 6.080, 6.270, 6.786, 8.670, 8.892, 7.936]
        b = [-0.124, -0.152, -0.160, -0.128, -0.100, -0.065, -0.039, -0.044, -0.067, -0.137, -0.160, -0.147]
        month = int(data['Analysis_month'])
        zml = a[month-1] + b[month-1] * lat2d

    # Fill points with high reflectivity at 4 km and no echo at 3 km (potential gaps in coverage)
    ifix = (~finite[klow]) & finite[kgap] & (refl[kgap] >= params['ReflThresh_lowlevel_gap'])
    refl[klow][ifix] = refl[kgap][ifix]
    finite[klow] |= ifix

    # Is there any echo at and above 3 km
    echo_aloft = np.any(finite[klow:] & (refl[klow:] >= params['sl3d_echo_thresh']), axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # Echo top of the echo-top test [km] (0 for no echo)
        etop = np.max((refl >= params['sl3d_etop_dbz']) * zcol, axis=0)
        # Column-maximum reflectivity, and that above the melting level
        dbz_comp = np.nanmax(refl, axis=0)
        dbz_aml = np.nanmax(np.where(zcol > (zml[np.newaxis] + params['sl3d_aml_offset']), refl, np.nan), axis=0)

    # Thickness of the column (lowest 9 km) that has echo, and that exceeds the peakedness threshold
    depth_echo = np.zeros((ny, nx))
    depth_peak = np.zeros((ny, nx))
    # Loop over the levels of the peakedness layer
    for k in range(0, kpeak + 1):
        # Values in the box: the echo, and optionally a low reflectivity where the radar observes no echo
        noecho = data.get('noecho', None)
        box_field = refl[k] if noecho is None else np.where(noecho[k] & ~finite[k], refl.dtype.type(config['sl3d_noecho_fill']), refl[k])
        # Background reflectivity: median in the box
        if params['sl3d_background_method'] == 'nanmedian':
            background = nanmedian_at_echo(refl[k], hy, hx, box_field=box_field)
        else:
            background = ndimage.median_filter(box_field, size=2 * int(hx[0]) + 1)
        # Peakedness threshold decreases with reflectivity
        thresh = np.maximum(params['sl3d_peakedness_max'] - refl[k]**2 / params['sl3d_peakedness_coef'], params['sl3d_peakedness_min'])
        with np.errstate(invalid='ignore'):
            depth_peak += thickness[k, 0, 0] * ((refl[k] - background) > thresh)
        depth_echo += thickness[k, 0, 0] * finite[k]
    peak_frac = np.divide(depth_peak, depth_echo, out=np.zeros((ny, nx)), where=depth_echo > 0)

    # Find convective points: those with at least x% of column exceeding peakedness or
    # > x dBZ above melting level or echo top > x km
    sl3dclass = np.zeros((ny, nx), dtype=np.short)
    with np.errstate(invalid='ignore'):
        iconv = ((depth_echo > 0) & (peak_frac >= params['col_peakedness_frac'])) | \
            (dbz_aml >= params['abs_ConvThres_aml']) | (etop >= params['etop25dBZ_Thresh'])
    sl3dclass[iconv] = 2

    # Remove single grid point convection
    neighbor_frac = lambda mask: ndimage.uniform_filter(1.0 * mask, size=nbsize, mode='nearest')
    sl3dclass[(sl3dclass == 2) & (neighbor_frac(sl3dclass == 2) <= params['sl3d_min_neighbor_frac'])] = 0

    # Points next to convection that have similarly intense reflectivity are convection
    # (i.e., after convective radius of Steiner et al, but strictly for adjacent grid points)
    with np.errstate(invalid='ignore'):
        iconv2 = (neighbor_frac(sl3dclass == 2) > 0.001) & (dbz_comp >= params['neighbor_CompReflThresh'])
    sl3dclass[iconv2] = 2

    with np.errstate(invalid='ignore'):
        # Find precipitating stratiform points
        istrat = ((refl[klow] >= params['strat_EchoThresh_3km']) |
                  np.any(refl[0:klow] >= params['strat_EchoThresh_lt3km'], axis=0)) & (sl3dclass == 0)
        sl3dclass[istrat] = 3
        # Find non-precipitating stratiform points
        itranv = ((~finite[klow]) | (refl[klow] < params['strat_EchoThresh_3km'])) & echo_aloft & (sl3dclass == 0)
        sl3dclass[itranv] = 4
    # Find anvil: no echo between 3 and 5 km
    ianvil = (~np.any(finite[klow:kanvil + 1], axis=0)) & echo_aloft & ((sl3dclass == 0) | (sl3dclass == 4))
    sl3dclass[ianvil] = 5

    # Weak echo regions: reflectivity increases with height in a neighborhood with echo
    iupdraft = np.zeros((ny, nx), dtype=bool)
    # Loop over the levels of the gradient test (the top level has no level above it)
    for k in range(0, nz - 1):
        if height[k] > params['updraft_ReflGradiant_MaxHeight']:
            break
        with np.errstate(invalid='ignore'):
            gradient = (refl[k + 1] - refl[k]) / (height[k + 1] - height[k])
            iupdraft |= (gradient >= params['updraft_ReflGradiant_Thresh']) & \
                (ndimage.uniform_filter(1.0 * finite[k], size=nbsize) >= params['sl3d_updraft_echo_frac'])
    with np.errstate(invalid='ignore'):
        iupdraft &= (dbz_comp >= params['updraft_CompRefl_Thresh']) & (sl3dclass == 2)
    sl3dclass[iupdraft] = 1

    # Replace single grid point updraft classifications with median local neighborhood classification
    updraft_frac = ndimage.uniform_filter(1.0 * (sl3dclass == 1), size=nbsize)
    iremove = (sl3dclass == 1) & (updraft_frac <= params['sl3d_min_neighbor_frac'])
    if np.any(iremove):
        sl3dclass[iremove] = ndimage.median_filter(sl3dclass, size=nbsize)[iremove]

    # Set boundary grids to 0: the background box is not complete near the boundary
    sl3dclass[0:hy[0], :] = 0
    sl3dclass[ny - hy[-1]:, :] = 0
    # Loop over the rows: the box in x depends on the row
    for j in range(ny):
        sl3dclass[j, 0:hx[j]] = 0
        sl3dclass[j, nx - hx[j]:] = 0

    return sl3dclass
