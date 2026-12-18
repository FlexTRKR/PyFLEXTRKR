"""
Command line of the track maps of the IDL FLEXTRKR US MCS-IDC tracking (visualization/idl/plot_idl_mcsidc_tracks.py): arguments,
the look of the maps, the tracks and files of the period, and the loop over the pixel-level files.

Plots Tb and radar reflectivity (2 panels, or the reflectivity on 1 panel) with the tracked MCS and IDC of the IDL FLEXTRKR tracking
(Li et al. 2021, doi:10.5194/essd-13-827-2021). The MCS look is that of the Tb + precipitation maps of PyFLEXTRKR: magenta outline on
the Tb panel, the cloud-shield mask shaded by track number on the reflectivity panel, purple track paths and the track numbers; the IDC
are thin lines (black by default, --idc_perim_color and --idc_track_color change them). There is no PyFLEXTRKR config file: the
pixel-level folder and the statistics file are arguments.

Usage:
    python plot_idl_mcsidc_tracks.py -s STARTDATE -e ENDDATE --pixel_path DIR --trackstats_file FILE.nc --output DIR

Called by: visualization/idl/plot_idl_mcsidc_tracks.py and idl_mcsidc_animation.py (main(argv=[...])).
Calls: pyflextrkr.visualization.cli_common (the arguments that all families share), idl_mcsidc_stats, runner.run_frames
(idl_mcsidc_map.work_for_time_loop).
"""
import argparse
import datetime
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import warnings
from pyflextrkr.ft_utilities import subset_files_timerange
from pyflextrkr.visualization import cli_common
from pyflextrkr.visualization.colors import truncate_colormap, concat_cmaps
from pyflextrkr.visualization.mapcore import (
    projection_key, check_lat_range, auto_map_domain, figure_margins, map_feature_styles, MCS_MAP_FEATURE_COLOR,
    panel_fractions, figsize_for_aspect, extent_aspect,
)
from pyflextrkr.visualization.mcs_map import figure_layout
from pyflextrkr.visualization.runner import run_frames
import idl_mcsidc_map
from idl_mcsidc_stats import get_idl_mcsidc_track_stats

#-----------------------------------------------------------------------
def parse_cmd_args(argv=None):
    """
    Parse the command-line arguments.

    Args:
        argv: list of string, optional
            Arguments (default: sys.argv[1:]).

    Returns:
        args_dict: dictionary
            The arguments by name (cli_common.args_to_dict: start_datetime, end_datetime, run_parallel, out_dir, pixeltracking_path, ...).
    """
    parser = argparse.ArgumentParser(
        description="Plot the MCS (magenta outline on Tb, shaded mask on reflectivity, purple path) and IDC (thin lines, black by "
                    "default) of the IDL FLEXTRKR US MCS-IDC tracking on Tb and radar reflectivity snapshots."
    )
    # The arguments that all families share (period, files, parallel, map, track style), then the layout of 2 panels
    cli_common.add_common_arguments(parser)
    cli_common.add_layout_argument(parser)
    # The IDL files have no PyFLEXTRKR config file: --config is not needed (hidden), the folder and the statistics file are required;
    # a lookback period is not needed either, the tracks that overlap the period are drawn (hidden)
    for action in parser._actions:
        if action.dest in ('config', 'track_lookback_days'):
            action.required = False
            action.help = argparse.SUPPRESS

    # Files
    parser.add_argument("--pixel_filebase", default='mcstrack_',
                        help="base name of the pixel-level files (default: mcstrack_, as in mcstrack_20250518_1200.nc)")
    # Fields
    parser.add_argument("--panels", type=int, default=2, choices=[1, 2],
                        help="2 panels: Tb (a) and reflectivity (b) (default); 1 panel: reflectivity only")
    parser.add_argument("--tb_varname", default='tb', help="Tb variable name in the pixel-level files (default: tb)")
    parser.add_argument("--var2_varname", default='reflectivity',
                        help="reflectivity variable name in the pixel-level files (default: reflectivity)")
    # MCS style: the track path, symbol, number and halo are the common --track_* options (default: purple, line width 1.5)
    parser.add_argument("--mcs_perim_width", type=int, default=6,
                        help="width of the MCS outline on the Tb panel in pixels, as --perim_width of plot_mcs_tracks.py: 1 is the thinnest, "
                             "4 a line of 1 pixel, 6 of 2 pixels (default: 6, thick)")
    parser.add_argument("--mcs_perim_color", default='magenta', help="color of the MCS outline on the Tb panel (default: magenta)")
    # IDC style
    parser.add_argument("--show_idc", type=int, default=1, help="draw the IDC (0:no, 1:yes; default 1)")
    parser.add_argument("--idc_perim_width", type=int, default=1, help="IDC outline width in pixels (default: 1, the thinnest)")
    parser.add_argument("--idc_perim_color", default='k', help="color of the IDC outlines (default: k)")
    parser.add_argument("--idc_perim_alpha", type=float, default=1.0, help="transparency of the IDC outlines (default: 1, opaque)")
    parser.add_argument("--idc_track_color", default='k', help="color of the IDC track paths (default: k)")
    parser.add_argument("--idc_track_lw", type=float, default=0.4, help="line width of the IDC track paths [points] (default: 0.4, thin)")
    parser.add_argument("--idc_track_ls", default='-', help="line style of the IDC track paths (default: solid)")
    # Colorbars
    parser.add_argument("--cbar_thickness", type=float, default=None,
                        help="how thin the colorbars are: their thickness as a fraction of the map width (colorbars at the right of the "
                             "map) or of the map height (colorbars below it) (default 0.02 for 2 panels, 0.03 for 1 panel)")
    args = parser.parse_args(argv)

    # What is required without a config file
    for name in ('pixel_path', 'trackstats_file', 'output'):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required (the IDL FLEXTRKR files have no PyFLEXTRKR config file, and the data folder is read-only)")
    if args.track_lookback_days is not None:
        print("Warning: --track_lookback_days is not used, the tracks that overlap the period are drawn")
    return cli_common.args_to_dict(args)

#-----------------------------------------------------------------------
def look_of_the_maps(panels, var2_varname):
    """
    The levels, colormaps, titles and colorbar labels of the maps (Tb with a custom colormap, reflectivity in gist_ncar, the MCS masks
    shaded with cet_g_bw_minc_minl at 70 % opacity, as the Tb + precipitation maps of mcs_cli.py) and the size of the fonts and the
    figure resolution. Edit here to change the look of the maps.

    Args:
        panels: int
            1 (reflectivity only) or 2 (Tb and reflectivity).
        var2_varname: string
            Name of the reflectivity variable (for the title).

    Returns:
        plot_info: dictionary
            levels (without tn_levels: main sets it from the tracks), cmaps, titles, cbticks, cblabels, tn_alpha, dpi, fontsize,
            tracknumber_fontsize.
    """
    import colormaps
    # Reflectivity color levels and colormap (the lowest level and below is not drawn)
    var2_levels = np.arange(0, 70.1, 5)
    var2_cmap = truncate_colormap(plt.get_cmap('gist_ncar'), minval=0.0, maxval=1.0)
    # Tb color levels and the custom colormap (color and gray, as the tbze maps of plot_mcs_tracks.py)
    tb_levels = np.arange(180, 315.1, 1)
    tb_ticks = np.arange(180, 310.1, 10)
    c1 = colormaps.GMT_wysiwygcont.reversed()
    c2 = colormaps.gray.reversed()
    tb_cmap = concat_cmaps([c1, c2], [0.45, 0.55], trim_left=0.1, trim_right=0.1)
    # Colormap of the shaded MCS masks (one color per MCS track, a categorical colormap)
    tn_cmap = colormaps.cet_g_bw_minc_minl
    return {
        'levels': {'tb_levels': tb_levels, 'var2_levels': var2_levels},
        'cmaps': {'tb_cmap': tb_cmap, 'var2_cmap': var2_cmap, 'tn_cmap': tn_cmap},
        'titles': {'tb_title': '(a) IR Brightness Temperature',
                   'var2_title': ('(b) Radar Reflectivity (Tracked MCSs Shaded)' if panels == 2
                                  else 'Radar Reflectivity (Tracked MCSs Shaded)')},
        'cbticks': {'tb_ticks': tb_ticks, 'var2_ticks': var2_levels},
        'cblabels': {'tb_label': 'Tb (K)', 'var2_label': 'Reflectivity (dBZ)'},
        'tn_alpha': 0.7,
        'dpi': 200, 'fontsize': 10, 'tracknumber_fontsize': 10,
    }

#-----------------------------------------------------------------------
def main(argv=None):
    """
    Make the track maps of the IDL FLEXTRKR MCS-IDC tracking.

    Args:
        argv: list of string, optional
            Command-line arguments (default: sys.argv[1:]).
    """
    # Non-interactive matplotlib backend
    plt.switch_backend('agg')
    warnings.filterwarnings("ignore")

    # Get the command-line arguments
    args_dict = parse_cmd_args(argv)
    start_datetime = args_dict['start_datetime']
    end_datetime = args_dict['end_datetime']
    panels = args_dict['panels']
    panel_layout = args_dict['layout']
    map_extent = args_dict['extent']
    projection = args_dict['projection']
    lat_range = args_dict['lat_range']
    figsize = args_dict['figsize']
    figsize_x = args_dict['figsize_x']
    map_aspect = args_dict.get('map_aspect') or 'equal'
    check_lat_range(projection, lat_range)
    time_format = args_dict['time_format'] or 'yyyymodd_hhmm'
    # The pixel-level folder needs the trailing slash (file names are made as folder + name)
    pixel_path = args_dict['pixeltracking_path'].rstrip('/') + '/'
    figdir = args_dict['out_dir'].rstrip('/') + '/'
    os.makedirs(figdir, exist_ok=True)

    # The look of the maps, then the options of the command line replace the defaults
    plot_info = look_of_the_maps(panels, args_dict['var2_varname'])
    if args_dict.get('dpi') is not None:
        plot_info['dpi'] = args_dict['dpi']
    if args_dict.get('fontsize') is not None:
        plot_info['fontsize'] = args_dict['fontsize']
    plot_info.update({
        'panels': panels,
        'panel_layout': panel_layout,
        'tb_varname': args_dict['tb_varname'],
        'var2_varname': args_dict['var2_varname'],
        'figdir': figdir,
        'figbasename': args_dict['figbasename'] or 'idl_mcsidc_',
        'figname_type': args_dict['figname_type'],
        'title_prefix': args_dict['title_prefix'],
        'skip_empty': bool(args_dict.get('skip_empty') or 0),
        'map_aspect': map_aspect,
        'map_resolution': args_dict['map_resolution'],
        'cbar_thickness': args_dict.get('cbar_thickness'),
        'show_legend': bool(args_dict['show_legend']),
        'legend_loc': args_dict['legend_loc'],
        'show_idc': bool(args_dict['show_idc']),
        # MCS: purple path, filled circle at the initiation location, number with a white halo (as the Tb + precipitation maps)
        'trackpath_color': 'purple',
        'trackpath_linewidth': 1.5,
        'marker_size': 8,
        'tracknumber_color': 'k',
        'track_halo_color': 'w',
        'track_halo_alpha': 0.8,
        'mcs_perim_width': args_dict['mcs_perim_width'],
        'mcs_perim_color': args_dict['mcs_perim_color'],
        # IDC: thin outline and path (black by default)
        'idc_perim_width': args_dict['idc_perim_width'],
        'idc_perim_color': args_dict['idc_perim_color'],
        'idc_perim_alpha': args_dict['idc_perim_alpha'],
        'idc_track_color': args_dict['idc_track_color'],
        'idc_track_linewidth': args_dict['idc_track_lw'],
        'idc_track_linestyle': args_dict['idc_track_ls'],
    })
    # The common track style options (color, line width, symbol, number, halo) that were given replace the MCS defaults
    cli_common.apply_track_style_args(plot_info, args_dict, npanels=panels)

    # Map information: extent, projection, background features, gridlines
    box = args_dict.get('box')
    map_info = {
        'map_extent': map_extent,
        'subset': args_dict['subset'],
        'lonv': args_dict.get('lon_ticks'),
        'latv': args_dict.get('lat_ticks'),
        'draw_land': bool(args_dict['draw_land'] if args_dict.get('draw_land') is not None else 1),
        'draw_border': bool(args_dict['draw_border'] if args_dict.get('draw_border') is not None else 0),
        'draw_state': bool(args_dict['draw_state'] if args_dict.get('draw_state') is not None else 0),
        'draw_river': bool(args_dict.get('draw_river', 0)),
        'map_feature_styles': map_feature_styles(args_dict, color=MCS_MAP_FEATURE_COLOR),
        'projection': projection,
        'central_longitude': args_dict.get('central_longitude'),
        'central_latitude': args_dict.get('central_latitude'),
        'standard_parallels': args_dict.get('standard_parallels'),
        'lat_range': lat_range,
    }
    if args_dict.get('grid_linewidth') is not None:
        map_info['grid_linewidth'] = args_dict['grid_linewidth']
    if args_dict.get('grid_alpha') is not None:
        map_info['grid_alpha'] = args_dict['grid_alpha']

    # Find all pixel-level files within the period (times from the file names: mcstrack_YYYYMMDD_HHMM.nc)
    start_basetime = pd.to_datetime(start_datetime).timestamp()
    end_basetime = pd.to_datetime(end_datetime).timestamp()
    datafiles, _, _, _ = subset_files_timerange(
        pixel_path, args_dict['pixel_filebase'], start_basetime, end_basetime, time_format=time_format,
    )
    print(f'Number of pixel files: {len(datafiles)}')
    if len(datafiles) == 0:
        sys.exit(f"No pixel-level files {args_dict['pixel_filebase']}* found in {pixel_path} for the period")

    # The shape of the map decides the figure size when it was not given: from the domain of the data (first file) or --extent
    if figsize is None or (map_extent is None and projection_key(projection) != 'platecarree'):
        with xr.open_dataset(datafiles[0]) as ds0:
            data_lon, data_lat = ds0['longitude'].values, ds0['latitude'].values
        extent_xy, aspect_yx = auto_map_domain(map_extent, projection, map_info['central_longitude'], map_info['central_latitude'],
                                               map_info['standard_parallels'], lat_range, data_lon, data_lat)
        if extent_xy is not None:
            map_info['map_extent_xy'] = extent_xy
    if figsize is None:
        if projection_key(projection) == 'platecarree' and map_aspect == 'auto' and map_extent is not None:
            # The old way: the aspect of the lon / lat box, stretched to the panel
            figsize = [figsize_x, round(figsize_x * extent_aspect(map_extent) * (2.1 if panels == 2 else 1), 2)]
        else:
            layout = figure_layout(panels, False, panel_layout, plot_info['cbar_thickness'], None, None)
            panel_w, panel_h = panel_fractions(**layout['gridspec'], **layout['update'])
            figsize = figsize_for_aspect(figsize_x, aspect_yx, panel_w, panel_h)
            # A short figure (a map much wider than high) gets margins in inches for the titles and labels
            figsize, margins_in = figure_margins(figsize, layout['update'], plot_info['fontsize'])
            plot_info['margins_in'] = margins_in
    plot_info['figsize'] = figsize
    print(f'Figure size (width, height) in inches: {figsize}')

    # Tracks of the period: all MCS (and IDC) that are alive at some time of it
    dt_thres = datetime.timedelta(hours=1)
    classes = ('mcs', 'idc') if plot_info['show_idc'] else ('mcs',)
    track_dict = get_idl_mcsidc_track_stats(args_dict['trackstats_file'], start_datetime, end_datetime, dt_thres, classes=classes)
    # One color level per MCS track of the period, for the shaded masks of the reflectivity panel
    plot_info['levels']['tn_levels'] = idl_mcsidc_map.mask_levels(track_dict['mcs']['tracknumbers'])

    # Serial option (run_parallel=0) or parallel option (run_parallel=1); the Dask temporary files go to $SCRATCH if there is one
    config = {'dask_tmp_dir': os.environ.get('SCRATCH', './')}
    run_frames(idl_mcsidc_map.work_for_time_loop, datafiles, track_dict, map_info, plot_info, config,
               run_parallel=args_dict['run_parallel'], n_workers=args_dict['workers'])
