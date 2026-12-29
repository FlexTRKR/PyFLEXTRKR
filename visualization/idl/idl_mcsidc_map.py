"""
Track maps of the IDL FLEXTRKR US MCS-IDC tracking (Li et al. 2021, ESSD 13, 827): Tb and radar reflectivity with the two classes
of the tracking drawn on them. The MCS look is that of the Tb + precipitation maps of PyFLEXTRKR (mcs_map.plot_map_2panels):
    Tb panel (a)            the MCS outlined in magenta
    reflectivity panel (b)  the MCS cloud-shield mask shaded by track number (one color per MCS, colormap cet_g_bw_minc_minl), under the
                            reflectivity
    both panels             the MCS track paths in purple with a filled circle at the initiation location, and the track numbers
The IDC (isolated deep convection) are thin lines (outline and path, black by default) on both panels, under the MCS.

    plot_map             2 panels (Tb (a), reflectivity (b)) or 1 panel (reflectivity, drawn as panel (b)), masks, outlines, paths, numbers, legend
    mask_levels          the color levels of the shaded MCS masks: one level per MCS track of the period
    work_for_time_loop   reads one pixel-level file (one hour), makes the dictionaries and calls plot_map

The pixel-level files hold both classes in one mask: cloudtracknumber is the track number and cloudtracknumber_type says if it is
an MCS (1) or IDC (2). The track number is the row of the track in the statistics file + 1 (see idl_mcsidc_stats).

Called by: pyflextrkr.visualization.runner.run_frames (from idl_mcsidc_cli.main), serial or on Dask workers.
Calls: pyflextrkr.visualization building blocks (mapcore, masks, trackdraw, pixelio) and mcs_map.figure_layout (the grid of the
figure). Importing this module does not select a matplotlib backend; idl_mcsidc_cli.main and the Dask workers select 'agg'.
"""
import numpy as np
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import warnings
warnings.filterwarnings("ignore")
from pyflextrkr.visualization.mapcore import (
    get_projections, set_map_domain, add_map_features, projection_key, norm_lon, in_map_extent, fit_colorbars_to_maps,
    keep_colorbar_text_inside, lat_labels_on_boundary,
)
from pyflextrkr.visualization.masks import make_perimeter_structure, label_perimeter, calc_track_center
from pyflextrkr.visualization.pixelio import get_data_extent, find_subset_window, make_figure_name
from pyflextrkr.visualization.trackdraw import halo_effects, draw_perimeter
from pyflextrkr.visualization.mcs_map import figure_layout, opaque_cmap

# Drawing order (zorder): shaded MCS mask < data < IDC outline < MCS outline < IDC paths < MCS paths < initiation circles < numbers
Z_MASK = 2.0
Z_DATA = 2.1
Z_IDC_OUTLINE = 3
Z_MCS_OUTLINE = 4
Z_IDC_PATH = 5
Z_MCS_PATH = 6
Z_MCS_MARKER = 7
Z_MCS_NUMBER = 8

#-----------------------------------------------------------------------
def mask_levels(tracknumbers):
    """
    Color levels for the MCS masks shaded by track number: one level per MCS track of the period, so that every MCS has its own
    color and keeps it from frame to frame (the MCS numbers are far apart among the IDC numbers, so a linear scale of the track
    number would give neighbors almost the same color).

    Args:
        tracknumbers: 1D array
            Track numbers of the MCS of the period (idl_mcsidc_stats: track_dict['mcs']['tracknumbers']).

    Returns:
        levels: 1D float array
            Boundaries for matplotlib.colors.BoundaryNorm: len(tracknumbers) + 1 values, each track number inside its own interval
            (half way to its neighbors, 0.5 beyond the first and the last). Two values for no track, so the norm is valid.
    """
    numbers = np.unique(np.asarray(tracknumbers, dtype=float))
    if len(numbers) == 0:
        return np.array([0.5, 1.5])
    # Boundaries half way between neighboring track numbers, 0.5 outside the first and the last
    middle = (numbers[:-1] + numbers[1:]) / 2.0
    return np.concatenate([[numbers[0] - 0.5], middle, [numbers[-1] + 0.5]])

#-----------------------------------------------------------------------
def active_tracks(cls, pixel_bt):
    """
    Index of the tracks of a class that are drawn in the frame at pixel_bt: they started at or before the frame and did not end
    longer than dt_thres before it.

    Args:
        cls: dictionary
            One class of idl_mcsidc_stats.get_idl_mcsidc_track_stats ('bt_first', 'bt_last', 'dt_thres').
        pixel_bt: numpy.datetime64
            Time of the frame.

    Returns:
        idx: 1D integer array of the rows of cls that are drawn.
    """
    if cls['ntracks'] == 0:
        return np.array([], dtype=int)
    dt = np.timedelta64(int(cls['dt_thres'].total_seconds()), 's')
    return np.where((cls['bt_first'] <= pixel_bt) & ((pixel_bt - cls['bt_last']) <= dt))[0]

#-----------------------------------------------------------------------
def track_positions(cls, itrack, pixel_bt):
    """
    Longitudes and latitudes of the steps of one track up to the frame time.

    Args:
        cls: dictionary
            One class of get_idl_mcsidc_track_stats.
        itrack: int
            Row of the track in cls.
        pixel_bt: numpy.datetime64
            Time of the frame.

    Returns:
        lon, lat: 1D arrays of the positions of the steps at or before pixel_bt (empty if there is none).
    """
    ibt = cls['bt'][itrack, :]
    # Steps that exist (not NaT) and are not later than the frame
    idx = np.where(~np.isnat(ibt) & (ibt <= pixel_bt))[0]
    return cls['lon'][itrack, idx], cls['lat'][itrack, idx]

#-----------------------------------------------------------------------
def draw_idc_paths(ax, cls, pixel_bt, data_proj, color, linewidth, linestyle, zorder):
    """
    Draw the paths of the IDC tracks up to the frame time, all in one LineCollection (a few hundred thin lines are much faster
    than one plot call each). No initiation symbol and no number: the IDC are thin lines only.

    Args:
        ax: cartopy GeoAxes
        cls: dictionary, the 'idc' entry of get_idl_mcsidc_track_stats
        pixel_bt: numpy.datetime64, time of the frame
        data_proj: cartopy CRS of the longitudes / latitudes
        color: line color
        linewidth: line width [points]
        linestyle: line style
        zorder: drawing order
    """
    # One segment list per active track; a track with a single step has no line
    segments = []
    for itrack in active_tracks(cls, pixel_bt):
        lon, lat = track_positions(cls, itrack, pixel_bt)
        if len(lon) > 1:
            segments.append(np.column_stack([lon, lat]))
    if len(segments) > 0:
        ax.add_collection(LineCollection(segments, colors=color, linewidths=linewidth, linestyles=linestyle,
                                         transform=data_proj, zorder=zorder))

#-----------------------------------------------------------------------
def draw_mcs_paths(ax, cls, pixel_bt, data_proj, color, linewidth, linestyle, alpha, marker, marker_color, marker_size):
    """
    Draw the paths of the MCS tracks up to the frame time, with a filled symbol at the initiation location (the first step
    of the track at or before the frame).

    Args:
        ax: cartopy GeoAxes
        cls: dictionary, the 'mcs' entry of get_idl_mcsidc_track_stats
        pixel_bt: numpy.datetime64, time of the frame
        data_proj: cartopy CRS of the longitudes / latitudes
        color: color of the path
        linewidth, linestyle, alpha: line width [points], line style and transparency of the path
        marker: matplotlib marker of the initiation location
        marker_color: color of the symbol
        marker_size: scatter size of the symbol [points^2]
    """
    for itrack in active_tracks(cls, pixel_bt):
        lon, lat = track_positions(cls, itrack, pixel_bt)
        if len(lon) == 0:
            continue
        # Track path
        ax.plot(lon, lat, lw=linewidth, ls=linestyle, color=color, alpha=alpha, transform=data_proj, zorder=Z_MCS_PATH)
        # Initiation location
        ax.scatter(lon[0], lat[0], s=marker_size, color=marker_color, alpha=alpha, marker=marker, edgecolor='none',
                   transform=data_proj, zorder=Z_MCS_MARKER)

#-----------------------------------------------------------------------
def setup_map_axes(ax, proj, data_proj, map_info, plot_info, extent_lon0, extent_lon1, title):
    """
    Set up one map axes: domain, background features (coastline, borders, states), aspect, title and gridlines with labels.

    Args:
        ax: cartopy GeoAxes
        proj, data_proj: projection of the axes and CRS of the data (mapcore.get_projections)
        map_info: dictionary of the map: map_extent, lonv, latv, draw_land / draw_border / draw_state / draw_river,
            map_feature_styles, projection, lat_range, grid_linewidth (default 0.5), grid_alpha (default None), map_extent_xy
        plot_info: dictionary of the plot: map_resolution, map_aspect ('equal' default for this module, or 'auto')
        extent_lon0, extent_lon1: longitudes for set_extent in the proj frame (mapcore.get_projections; None except PlateCarree)
        title: title of the map (left aligned)
    """
    map_extent = map_info['map_extent']
    lonv = map_info.get('lonv')
    latv = map_info.get('latv')
    lat_range = map_info.get('lat_range')
    is_platecarree = projection_key(map_info.get('projection', 'PlateCarree')) == 'platecarree'
    draw_features = dict(land=map_info.get('draw_land', True), border=map_info.get('draw_border', False),
                         state=map_info.get('draw_state', False), river=map_info.get('draw_river', False))

    # Domain of the map and the background features
    set_map_domain(ax, proj, map_extent, extent_lon0, extent_lon1, lat_range, map_info.get('map_extent_xy'))
    add_map_features(ax, draw_features, map_info.get('map_feature_styles'), plot_info['map_resolution'])

    # Aspect: the map keeps its true shape (the colorbars follow it), or fills its cell of the figure
    if is_platecarree and plot_info.get('map_aspect', 'equal') == 'auto':
        ax.set_aspect('auto', adjustable=None)
    else:
        ax.set_aspect('equal', adjustable='box')
    ax.set_title(title, loc='left')

    # Gridlines with labels, below the data (zorder 1)
    gl = ax.gridlines(crs=data_proj, draw_labels=True, linestyle='--', linewidth=map_info.get('grid_linewidth', 0.5),
                      alpha=map_info.get('grid_alpha'), zorder=1)
    gl.right_labels = False
    gl.top_labels = False
    if not is_platecarree:
        # Labels outside the map, not inline and not rotated
        gl.x_inline = False
        gl.y_inline = False
        gl.rotate_labels = False
        gl.geo_labels = False
    if (lonv is not None) & (latv is not None):
        gl.xlocator = mpl.ticker.FixedLocator(lonv)
        gl.ylocator = mpl.ticker.FixedLocator(latv)
    lat_labels_on_boundary(ax, proj, gl, map_extent, lat_range, latv if (lonv is not None) & (latv is not None) else None)
    if is_platecarree:
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
        ax.yaxis.set_major_formatter(LatitudeFormatter())

#-----------------------------------------------------------------------
def draw_objects(ax, pixel_dict, plot_info, map_info, track_dict, data_proj, show_numbers, show_mcs_outline):
    """
    Draw the tracked objects of the frame on a map: the MCS outline (only on the Tb panel), the IDC outline (thin, black by default), the track
    paths, the numbers of the MCS and the legend. The IDC are drawn under the MCS. The shaded MCS masks of the reflectivity panel
    are not drawn here (plot_map).

    Args:
        ax: cartopy GeoAxes with the background (setup_map_axes)
        pixel_dict: dictionary with lon, lat (2D), mcs_perim, idc_perim (outlines, 0 elsewhere), mcs_numbers (dictionary lon, lat,
            ids of the MCS in the frame), pixel_bt
        plot_info: dictionary of the plot, the keys that are read here (default in brackets):
            mcs_perim_color ('magenta'), idc_perim_color ('k'), idc_perim_alpha (1.0), trackpath_color ('purple'),
            trackpath_linewidth (1.5), trackpath_linestyle ('-'), trackpath_alpha (1.0), track_marker ('o'), track_marker_color
            (the path color), marker_size (10; the scatter size is twice it), idc_track_color ('k'), idc_track_linewidth (0.4),
            idc_track_linestyle ('-'), tracknumber_fontsize (10), tracknumber_color ('k'), tracknumber_weight ('bold'),
            tracknumber_alpha (1.0), track_halo_color / track_halo_width / track_halo_alpha (halo of the numbers; None = no halo),
            show_idc (True), show_legend (True), legend_loc ('lower right'), fontsize
        map_info: dictionary of the map (map_extent)
        track_dict: dictionary of get_idl_mcsidc_track_stats
        data_proj: cartopy CRS of the longitudes / latitudes
        show_numbers: bool, write the MCS track numbers on this map
        show_mcs_outline: bool, outline the MCS masks on this map (the Tb panel; the reflectivity panel shades them instead)
    """
    lon, lat = pixel_dict['lon'], pixel_dict['lat']
    pixel_bt = np.asarray(pixel_dict['pixel_bt']).ravel()[0]
    is_platecarree = projection_key(map_info.get('projection', 'PlateCarree')) == 'platecarree'
    show_idc = plot_info.get('show_idc', True)

    # Style of the MCS (magenta outline, purple path) and the IDC (thin lines, black by default)
    perim_color = plot_info.get('mcs_perim_color', 'magenta')
    path_color = plot_info.get('trackpath_color', 'purple')
    path_lw = plot_info.get('trackpath_linewidth', 1.5)
    path_ls = plot_info.get('trackpath_linestyle', '-')
    path_alpha = plot_info.get('trackpath_alpha', 1.0)
    marker = plot_info.get('track_marker', 'o')
    marker_color = plot_info.get('track_marker_color') or path_color
    marker_size = plot_info.get('marker_size', 10) * 2
    idc_color = plot_info.get('idc_track_color', 'k')
    idc_lw = plot_info.get('idc_track_linewidth', 0.4)
    idc_ls = plot_info.get('idc_track_linestyle', '-')
    # Halo of the track numbers (a contrasting outline)
    _, _, halo_text = halo_effects(plot_info.get('track_halo_color'), plot_info.get('track_halo_width', 2.0),
                                   plot_info.get('track_halo_alpha', 1.0), path_lw)

    # Outlines: IDC first (thin, under), then the MCS on the Tb panel
    if show_idc:
        draw_perimeter(ax, lon, lat, pixel_dict['idc_perim'], plot_info.get('idc_perim_color', 'k'),
                       plot_info.get('idc_perim_alpha', 1.0), Z_IDC_OUTLINE, data_proj)
    if show_mcs_outline:
        draw_perimeter(ax, lon, lat, pixel_dict['mcs_perim'], perim_color, 1.0, Z_MCS_OUTLINE, data_proj)

    # Track paths: IDC thin lines, MCS lines with the initiation symbol
    if show_idc:
        draw_idc_paths(ax, track_dict['idc'], pixel_bt, data_proj, idc_color, idc_lw, idc_ls, Z_IDC_PATH)
    draw_mcs_paths(ax, track_dict['mcs'], pixel_bt, data_proj, path_color, path_lw, path_ls, path_alpha, marker, marker_color,
                   marker_size)

    # Track number of every MCS in the frame, at the center of its mask
    if show_numbers:
        numbers = pixel_dict['mcs_numbers']
        for ii in range(len(numbers['ids'])):
            if in_map_extent(numbers['lon'][ii], numbers['lat'][ii], map_info['map_extent']):
                ax.text(numbers['lon'][ii] + 0.05, numbers['lat'][ii] + 0.05, f"{numbers['ids'][ii]:.0f}",
                        color=plot_info.get('tracknumber_color', 'k'), size=plot_info.get('tracknumber_fontsize', 10),
                        weight=plot_info.get('tracknumber_weight', 'bold'), alpha=plot_info.get('tracknumber_alpha', 1.0),
                        ha='left', va='center', path_effects=halo_text, clip_on=not is_platecarree, transform=data_proj,
                        zorder=Z_MCS_NUMBER)

    # Legend: the MCS track as it is drawn (color, line width and the filled symbol), the MCS outline on the Tb panel (an open circle
    # in the outline color, as in the maps of PyFLEXTRKR), and the IDC (a thin line)
    if plot_info.get('show_legend', True):
        handles = [Line2D([0], [0], color=path_color, lw=path_lw, ls=path_ls, marker=marker, markersize=np.sqrt(marker_size),
                          markerfacecolor=marker_color, markeredgecolor='none', label='MCS Tracks')]
        if show_mcs_outline:
            handles.append(Line2D([0], [0], marker='o', lw=0, markerfacecolor='None', markeredgecolor=perim_color, markersize=12,
                                  label='MCS Mask'))
        if show_idc:
            handles.append(Line2D([0], [0], color=idc_color, lw=idc_lw, ls=idc_ls, label='IDC'))
        leg = ax.legend(handles=handles, loc=plot_info.get('legend_loc', 'lower right'), fontsize=plot_info.get('fontsize', 10),
                        framealpha=0.9, facecolor='w', edgecolor='k')
        leg.set_zorder(10)

#-----------------------------------------------------------------------
def plot_map(pixel_dict, plot_info, map_info, track_dict):
    """
    Plot one frame: Tb (a) and radar reflectivity (b) on 2 panels, or the reflectivity on 1 panel, with the MCS and IDC.

    Args:
        pixel_dict: dictionary
            lon, lat: 2D longitude / latitude
            tb: 2D brightness temperature (None for 1 panel)
            var2: 2D radar reflectivity
            mcs_mask: 2D track number of the MCS pixels (NaN elsewhere), shaded on the reflectivity panel
            mcs_perim, idc_perim: 2D outlines of the MCS / IDC masks (track number on the outline, 0 elsewhere)
            mcs_numbers: dictionary lon, lat, ids (center and track number of each MCS in the frame)
            pixel_bt: time of the frame (numpy.datetime64)
        plot_info: dictionary
            panels (1 or 2), panel_layout ('top_bottom' or 'left_right'), levels {'tb_levels', 'var2_levels', 'tn_levels' (mask_levels)},
            cmaps {'tb_cmap', 'var2_cmap', 'tn_cmap' (the colormap of the shaded MCS masks)}, titles {'tb_title', 'var2_title'},
            cblabels {'tb_label', 'var2_label'}, cbticks {'tb_ticks', 'var2_ticks'}, fontsize, dpi, figsize, suptitle, figname,
            map_resolution,
            optional: tn_alpha (0.7, lightness of the shaded masks, as a transparency on white), map_aspect ('equal'), cbar_thickness, margins_in,
            show_tracknumbers / show_tracknumbers2 (True) and the track style keys listed in draw_objects
        map_info: dictionary
            map_extent, lonv, latv, draw_land, draw_border, draw_state, draw_river, map_feature_styles, projection,
            central_longitude, central_latitude, standard_parallels, lat_range, grid_linewidth, grid_alpha, map_extent_xy
        track_dict: dictionary
            get_idl_mcsidc_track_stats

    Returns:
        fig: matplotlib figure (already saved to plot_info['figname'])
    """
    panels = plot_info['panels']
    levels = plot_info['levels']
    cmaps = plot_info['cmaps']
    titles = plot_info['titles']
    cblabels = plot_info['cblabels']
    cbticks = plot_info['cbticks']
    fontsize = plot_info['fontsize']
    figsize = plot_info['figsize']
    panel_layout = plot_info.get('panel_layout', 'top_bottom')
    show_numbers = plot_info.get('show_tracknumbers', True)
    show_numbers2 = plot_info.get('show_tracknumbers2', show_numbers)
    map_extent = map_info['map_extent']
    projection = map_info.get('projection', 'PlateCarree')
    is_platecarree = projection_key(projection) == 'platecarree'
    lon, lat = pixel_dict['lon'], pixel_dict['lat']

    # Projection of the axes (the data are always in lon / lat)
    proj, data_proj, ext_lon0, ext_lon1 = get_projections(
        map_extent, projection, map_info.get('central_longitude'), map_info.get('central_latitude'),
        map_info.get('standard_parallels'),
    )

    # Figure and the grid of the axes: the map(s) and the colorbar(s)
    mpl.rcParams['font.size'] = fontsize
    fig = plt.figure(figsize=figsize, dpi=plot_info['dpi'], facecolor='w')
    if panels == 2:
        layout = figure_layout(2, True, panel_layout, plot_info.get('cbar_thickness'), margins_in=plot_info.get('margins_in'),
                               height=figsize[1])
    else:
        layout = figure_layout(1, False, None, plot_info.get('cbar_thickness'), None, plot_info.get('grid_top'),
                               plot_info.get('margins_in'), figsize[1])
    gs = gridspec.GridSpec(**layout['gridspec'])
    gs.update(**layout['update'])
    if panels == 2 and panel_layout == 'left_right':
        # Left + right panel, colorbars below
        ax1, ax2 = plt.subplot(gs[0, 0], projection=proj), plt.subplot(gs[0, 1], projection=proj)
        cax1, cax2 = plt.subplot(gs[1, 0]), plt.subplot(gs[1, 1])
        cb_orientation = 'horizontal'
    elif panels == 2:
        # Top + bottom panel, colorbars to the right
        ax1, ax2 = plt.subplot(gs[0, 0], projection=proj), plt.subplot(gs[1, 0], projection=proj)
        cax1, cax2 = plt.subplot(gs[0, 1]), plt.subplot(gs[1, 1])
        cb_orientation = 'vertical'
    else:
        # One map and one colorbar (reflectivity)
        ax2, cax2 = plt.subplot(gs[0], projection=proj), plt.subplot(gs[1])
        ax1 = cax1 = None
        cb_orientation = 'vertical'
    # Figure title: time
    fig.suptitle(plot_info['suptitle'], fontsize=fontsize * 1.5, fontweight='bold', y=0.99)

    # Panel (a): Tb with the outlines and tracks
    if panels == 2:
        setup_map_axes(ax1, proj, data_proj, map_info, plot_info, ext_lon0, ext_lon1, titles['tb_title'])
        cmap = plt.get_cmap(cmaps['tb_cmap'])
        norm = mpl.colors.BoundaryNorm(levels['tb_levels'], ncolors=cmap.N, clip=True)
        cf1 = ax1.pcolormesh(lon, lat, np.ma.masked_invalid(pixel_dict['tb']), norm=norm, cmap=cmap, transform=data_proj,
                             zorder=Z_DATA)
        cb1 = plt.colorbar(cf1, cax=cax1, label=cblabels['tb_label'], ticks=cbticks['tb_ticks'], extend='both',
                           orientation=cb_orientation)
        cb1.ax.minorticks_off()
        # The MCS are outlined on the Tb panel
        draw_objects(ax1, pixel_dict, plot_info, map_info, track_dict, data_proj, show_numbers, show_mcs_outline=True)

    # Panel (b), or the only panel: the MCS cloud-shield masks shaded by track number (one color per MCS), and over them the
    # reflectivity (no echo, <= the lowest level, is not drawn), with the tracks
    setup_map_axes(ax2, proj, data_proj, map_info, plot_info, ext_lon0, ext_lon1, titles['var2_title'])
    tn_cmap = plt.get_cmap(cmaps['tn_cmap'])
    # (a long period can have more MCS than the colormap has colors: use as many colors as there are levels)
    tn_cmap = tn_cmap.resampled(len(levels['tn_levels'])) if len(levels['tn_levels']) > tn_cmap.N else tn_cmap
    tn_norm = mpl.colors.BoundaryNorm(levels['tn_levels'], ncolors=tn_cmap.N, clip=True)
    # The light colors of tn_alpha as opaque colors: real transparency gives curved lines in the shading
    tn_cmap = opaque_cmap(tn_cmap, plot_info.get('tn_alpha', 0.7))
    ax2.pcolormesh(lon, lat, np.ma.masked_invalid(pixel_dict['mcs_mask']), norm=tn_norm, cmap=tn_cmap, transform=data_proj, zorder=Z_MASK)
    cmap = plt.get_cmap(cmaps['var2_cmap'])
    norm = mpl.colors.BoundaryNorm(levels['var2_levels'], ncolors=cmap.N, clip=True)
    var2_masked = np.ma.masked_where(~np.isfinite(pixel_dict['var2']) | (pixel_dict['var2'] <= min(levels['var2_levels'])),
                                     pixel_dict['var2'])
    cf2 = ax2.pcolormesh(lon, lat, var2_masked, norm=norm, cmap=cmap, transform=data_proj, zorder=Z_DATA)
    cb2 = plt.colorbar(cf2, cax=cax2, label=cblabels['var2_label'], ticks=cbticks['var2_ticks'], extend='both',
                       orientation=cb_orientation)
    cb2.ax.minorticks_off()
    draw_objects(ax2, pixel_dict, plot_info, map_info, track_dict, data_proj, show_numbers2 if panels == 2 else show_numbers,
                 show_mcs_outline=False)

    # Thread-safe figure output. The maps keep their shape: the colorbars have the extent of their map and their text stays
    # inside the figure
    FigureCanvas(fig)
    if not (is_platecarree and plot_info.get('map_aspect', 'equal') == 'auto'):
        pairs = [(ax1, [cax1]), (ax2, [cax2])] if panels == 2 else [(ax2, [cax2])]
        fit_colorbars_to_maps(pairs, cb_orientation)
        keep_colorbar_text_inside(fig, pairs, cb_orientation)
    fig.savefig(plot_info['figname'])
    return fig

#-----------------------------------------------------------------------
def work_for_time_loop(datafile, track_dict, map_info, plot_info, config, ifile):
    """
    Make the figure of one pixel-level file of the IDL FLEXTRKR MCS-IDC tracking (the function that runner.run_frames calls).

    Args:
        datafile: string
            Pixel-level file (mcstrack_YYYYMMDD_HHMM.nc).
        track_dict: dictionary
            get_idl_mcsidc_track_stats.
        map_info: dictionary
            Map: map_extent (None: the domain of the data), subset (0 or 1: read only the window of map_extent) and the keys of plot_map.
        plot_info: dictionary
            The keys of plot_map, and figdir, figbasename, figname_type, title_prefix, tb_varname ('tb'), var2_varname
            ('reflectivity'), mcs_perim_width, idc_perim_width (pixels, masks.make_perimeter_structure), skip_empty (False: no
            figure for a time without any track).
        config: dictionary
            Not used (the run_frames signature).
        ifile: int
            Index of the file in the series (the figure name for figname_type='sequence').

    Returns:
        1: success.
    """
    map_extent = map_info.get('map_extent')
    tb_varname = plot_info.get('tb_varname', 'tb')
    var2_varname = plot_info.get('var2_varname', 'reflectivity')
    panels = plot_info['panels']

    # Read the pixel-level file
    ds = xr.open_dataset(datafile)
    pixel_bt = ds['time'].data

    # The map extent is the domain of the data unless it was given
    if map_extent is None:
        map_extent = get_data_extent(ds)
        map_info['map_extent'] = map_extent

    # Track number mask and its class (1: MCS, 2: IDC), NaN where there is no object
    tn = ds['cloudtracknumber'].squeeze()
    if plot_info.get('skip_empty', False) and not (np.nanmax(tn) > 0):
        ds.close()
        return 1

    # Index window of the map extent (a smaller domain reads less data), or the whole domain
    subset_var = tb_varname if panels == 2 else var2_varname
    window = find_subset_window(ds, subset_var, map_extent) if map_info.get('subset', 0) == 1 else None
    if window is not None:
        sel = lambda name: ds[name].isel(window).squeeze()
    else:
        sel = lambda name: ds[name].squeeze()
    tn = sel('cloudtracknumber').data
    tn_type = sel('cloudtracknumber_type').data
    lon = sel('longitude')
    lat = sel('latitude')
    tb = sel(tb_varname).data if panels == 2 else None
    var2 = sel(var2_varname).data

    # Longitudes of a 0-360 grid in -180~+180 for the map projections other than PlateCarree
    if projection_key(map_info.get('projection', 'PlateCarree')) != 'platecarree' and float(lon.max()) > 180:
        lon = norm_lon(lon)
    lon, lat = np.asarray(lon), np.asarray(lat)

    # Split the mask into the two classes
    tn_mcs = np.where(tn_type == 1, tn, np.nan)
    tn_idc = np.where(tn_type == 2, tn, np.nan)

    # Outlines of the objects: thick for the MCS, thin for the IDC
    mcs_perim = label_perimeter(tn_mcs, make_perimeter_structure(plot_info['mcs_perim_width']))
    idc_perim = label_perimeter(tn_idc, make_perimeter_structure(plot_info['idc_perim_width']))

    # Center of every MCS in the frame, where its track number is written
    lon_c, lat_c, ids = calc_track_center(tn_mcs, lon, lat)

    # Figure name, time string and title
    figname, timestr, suptitle = make_figure_name(ds, plot_info['figdir'], plot_info['figbasename'],
                                                  plot_info.get('figname_type', 'date_time'), ifile,
                                                  plot_info.get('title_prefix', ''))
    pixel_dict = {
        'lon': lon, 'lat': lat, 'tb': tb, 'var2': var2,
        'mcs_mask': tn_mcs, 'mcs_perim': mcs_perim, 'idc_perim': idc_perim,
        'mcs_numbers': {'lon': lon_c, 'lat': lat_c, 'ids': ids},
        'pixel_bt': pixel_bt,
    }
    plot_info['timestr'] = timestr
    plot_info['figname'] = figname
    plot_info['suptitle'] = suptitle

    # Plot and save
    fig = plot_map(pixel_dict, plot_info, map_info, track_dict)
    plt.close(fig)
    print(figname)

    ds.close()
    return 1
