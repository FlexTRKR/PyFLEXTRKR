"""
Style of the track drawing: the halo (a contrasting outline) around track paths, initiation symbols and track numbers,
made with matplotlib path effects. The halo can have its own transparency.

The plot functions read the track style from plot_info (trackpath_color, trackpath_linewidth, trackpath_linestyle,
trackpath_alpha, track_marker, marker_size, track_marker_color, tracknumber_fontsize, tracknumber_color,
tracknumber_weight, tracknumber_alpha, track_halo_color, track_halo_width, track_halo_alpha), draw the artists
themselves (ax.plot, ax.scatter, ax.text as in the original scripts) and pass the path effects from here as path_effects=.

draw_perimeter draws the outlines of the tracked objects (masks.label_perimeter) in one color, or one color for each track.
draw_idc draws the isolated deep convection (IDC) of an MCS-IDC run (thin outlines and paths).

Called by: mcs_map, cell_map, generic_map, cartesian_map (plot functions). Calls: matplotlib.patheffects.
"""
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

#-----------------------------------------------------------------------
def track_number_levels(track_dict):
    """
    Color levels of the track numbers for the MCS masks (limited to 256 levels to fit in a colormap). The track number is
    the track index + 1.

    In an MCS-IDC run (track_dict has 'idc') the MCS numbers are far apart among the IDC numbers, so the levels are half way between
    neighboring MCS numbers instead: one level for each MCS of the period (for BoundaryNorm; not limited to 256).
    """
    tracknumbers = track_dict['lifetime'].tracks.values
    if len(tracknumbers) == 0:
        return np.array([1., 2.])
    if 'idc' in track_dict:
        numbers = tracknumbers + 1.
        return np.concatenate([[numbers[0] - 0.5], (numbers[:-1] + numbers[1:]) / 2, [numbers[-1] + 0.5]])
    tn_nlev = np.min([len(tracknumbers), 256])
    if tn_nlev > 1:
        tn_levels = np.linspace(np.min(tracknumbers)+1, np.max(tracknumbers)+1, tn_nlev)
    else:
        # If only 1 track, add another level for color fill
        tn_levels = np.linspace(np.min(tracknumbers)+1, np.max(tracknumbers)+2, tn_nlev+1)
    return tn_levels

#-----------------------------------------------------------------------
def halo_effects(halo_color=None, halo_width=2.0, halo_alpha=1.0, path_linewidth=1.5):
    """
    Path effects for a halo around the tracks.

    Args:
        halo_color: color of the halo; None = no halo (all path effects are None, the artists are drawn as before)
        halo_width: width of the halo outside the edge of the line / symbol / character [points]
        halo_alpha: transparency of the halo (1 = opaque)
        path_linewidth: line width of the track path [points] (the halo line is this plus twice halo_width)

    Returns:
        halo_path, halo_marker, halo_text: lists of path effects for ax.plot (track path), ax.scatter (initiation
        symbol) and ax.text (track number), or None.
    """
    if not halo_color:
        return None, None, None
    # Stroke widths are centered on the outline: twice the width outside the edge
    halo_path = [pe.Stroke(linewidth=path_linewidth + 2 * halo_width, foreground=halo_color, alpha=halo_alpha),
                 pe.Normal()]
    halo_marker = [pe.withStroke(linewidth=2 * halo_width, foreground=halo_color, alpha=halo_alpha)]
    halo_text = [pe.withStroke(linewidth=2 * halo_width, foreground=halo_color, alpha=halo_alpha)]
    return halo_path, halo_marker, halo_text

#-----------------------------------------------------------------------
def draw_perimeter(ax, xx, yy, perim, color='k', alpha=1.0, zorder=3, transform=None, cmap_colors=None, rank_tracknumbers=None):
    """
    Draw the perimeter pixels of tracked objects (masks.label_perimeter: the track number on the perimeter, 0 elsewhere) in one
    color, or, with cmap_colors, in one color for each track: the color of a track is its rank among rank_tracknumbers modulo
    the number of colors, so a track keeps its color from frame to frame and neighboring tracks have different colors.

    Args:
        ax: map axes
        xx, yy: coordinates of the pixels (as for pcolormesh)
        perim: 2D array, track number on the perimeter, 0 elsewhere (None: nothing is drawn)
        color: color of the perimeter
        alpha, zorder, transform: of the drawing (the transform is that of the data)
        cmap_colors: (N, 4) RGBA array (colors.cmap_colors), optional; the colors of the tracks instead of color
        rank_tracknumbers: sorted 1D array of the track numbers of all tracks that are drawn, optional (None: the track number
            minus 1 is the index of the color)

    Returns:
        The drawing (QuadMesh), or None.
    """
    if perim is None:
        return None
    if cmap_colors is None:
        return ax.pcolormesh(xx, yy, np.ma.masked_where(perim == 0, np.ones(perim.shape)), cmap=ListedColormap([color]),
                             vmin=0, vmax=1, transform=transform, zorder=zorder, alpha=alpha)
    ncolors = len(cmap_colors)
    if rank_tracknumbers is None:
        index = (perim - 1) % ncolors
    else:
        index = np.searchsorted(rank_tracknumbers, perim) % ncolors
    # index k is the k-th color of the ListedColormap (vmin = -0.5, vmax = N - 0.5)
    return ax.pcolormesh(xx, yy, np.ma.masked_where(perim == 0, index), cmap=ListedColormap(cmap_colors),
                         vmin=-0.5, vmax=ncolors - 0.5, transform=transform, zorder=zorder, alpha=alpha)

#-----------------------------------------------------------------------
def draw_idc(ax, xx, yy, idc_perim, idc_tracks, pixel_bt, dt_thres, plot_info, transform=None, perim_zorder=2.9):
    """
    Draw the isolated deep convection (IDC) of an MCS-IDC run as thin lines under the MCS: the outlines, and the track paths up to the
    time of the frame (no symbol, no number).

    Args:
        ax: map axes
        xx, yy: coordinates of the pixels (as for pcolormesh)
        idc_perim: 2D array, track number on the outline of the IDC, 0 elsewhere (masks.label_perimeter)
        idc_tracks: dictionary bt, lon, lat (tracks, times), bt_last (tracks,): trackstats.get_mcs_track_stats, 'idc'
        pixel_bt: time of the frame (numpy.datetime64)
        dt_thres: timedelta, a track that ended longer than this before the frame is not drawn
        plot_info: dictionary with idc_perim_color, idc_perim_alpha, idc_track_color, idc_track_linewidth [points], idc_track_linestyle
        transform: of the coordinates
        perim_zorder: zorder of the outlines (default 2.9: below the MCS outlines of the 2-panel maps, which have 3)

    Returns:
        legend handle of the IDC (Line2D)
    """
    draw_perimeter(ax, xx, yy, idc_perim, plot_info['idc_perim_color'], plot_info['idc_perim_alpha'], perim_zorder, transform)
    style = dict(color=plot_info['idc_track_color'], linestyle=plot_info['idc_track_linestyle'])
    pixel_bt = np.asarray(pixel_bt).ravel()[0]
    # Tracks that have started and did not end longer than dt_thres ago
    active = np.flatnonzero((idc_tracks['bt'][:, 0] <= pixel_bt) & (pixel_bt - idc_tracks['bt_last'] <= np.timedelta64(dt_thres)))
    # One segment for each track with 2 or more steps until now, all in one collection (much faster than a plot call for each track)
    segments = []
    for itrack in active:
        past = idc_tracks['bt'][itrack] <= pixel_bt
        if past.sum() > 1:
            segments.append(np.column_stack([idc_tracks['lon'][itrack, past], idc_tracks['lat'][itrack, past]]))
    if segments:
        ax.add_collection(LineCollection(segments, linewidths=plot_info['idc_track_linewidth'], transform=transform, zorder=3,
                                         colors=style['color'], linestyles=style['linestyle']))
    return Line2D([0], [0], lw=plot_info['idc_track_linewidth'], label='IDC', **style)
