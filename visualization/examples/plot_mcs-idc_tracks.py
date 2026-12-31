#!/usr/bin/env python
r"""
Maps and animation of the PyFLEXTRKR MCS-IDC tracking (Tb + 3D radar, track_idc: True in the config file; docs/tbradar_mcs_idc.md): Tb (a)
and radar reflectivity (b) over the contiguous US on a Lambert conformal map, one PNG per hour and an mp4.

MCS: magenta outline on the Tb panel, cloud shield shaded in one color per MCS on the reflectivity panel, purple track path with a circle at
the initiation, and the number of the MCS (mcs_number of the statistics: 1, 2, 3, ... in the run). IDC (isolated deep convection): thin
lines, gold outlines and dark orange paths. The classes are told apart by track_type of the pixel-level files and the statistics.

Run it from any folder (n_workers Dask workers: use a compute node) with the config file of the tracking run:
    python plot_mcs-idc_tracks.py --set config_file=/path/to/config.yml --set start_date=2024-05-01T00 --set end_date=2024-05-31T23
and with fig_root for the figures of a run whose folder you do not want to write to (e.g. shared data). If the outputs were moved after the
run (root_path of the config is not their folder any more), give their folders too:
        --set pixel_path=/path/to/run/mcstracking/PERIOD/ --set trackstats_file=/path/to/run/stats/mcs_tracks_final_PERIOD.nc \
        --set fig_root=/path/to/figures

The PNG files and the mp4 go to {root_path}/quicklooks_trackpaths/ of the config file, or with fig_root to
{fig_root}/quicklooks_2panel_tbze/{year}/ (PNG) and {fig_root}/animations_2panel_tbze/ (mp4). The work is done in
pyflextrkr/visualization/mcs_animation.py: its DEFAULTS list all parameters (each one can be set with --set NAME=VALUE), and the
`Options:` line that this script prints gives the same frames with plot_mcs_tracks.py.
"""
from pyflextrkr.visualization.mcs_animation import main

# Period and tracking run (pixel_path, trackstats_file: None = from the config file)
start_date = "2024-06-01T00"
end_date = "2024-06-03T23"
config_file = "/path/to/config_mcs_idc.yml"
pixel_path = None
trackstats_file = None
# Tb (a) and the 2-km reflectivity (b), side by side
plot_type = "2panel"
data_type = "tbze"
dbz_varname = "reflectivity_lowlevel"
layout = "left_right"
title_prefix = "US MCS-IDC (PyFLEXTRKR)"
# Map: Lambert conformal; the domain [xmin, xmax, ymin, ymax] in km on that map reaches from California to Maine and from the southern
# tips of Florida and Texas to Washington (None: the whole domain of the data)
projection = "LambertConformal"
central_longitude = -97.5
central_latitude = 38.5
standard_parallels = [38.5]
extent_xy = [-2270, 2395, -1435, 1468]
# Figure: 16 inches wide (3200 pixels), the height follows the shape of the map
figsize_x = 16
# Coastlines and country borders black, state borders thin gray
draw_border = True
draw_state = True
state_color = "gray"
state_linewidth = 0.5
# MCS: outline of 2 pixels, smooth trajectories (without them in the file: the mean centers), numbers with a white halo, no PF circles
perim_width = 6
track_smooth = False
track_marker_size = 8
track_text_size = 10
track_halo_color = "w"
track_halo_alpha = 0.8
track_halo_text_only = True
show_pfdiam = False
# IDC: colors of the outlines and of the track paths (show_idc = False: only the MCS)
show_idc = True
idc_perim_color = "gold"
idc_track_color = "darkorange"
legend_loc = "lower left"
# Execution: Dask workers (a compute node)
parallel_mode = 1
n_workers = 64
# mp4: 4 hourly PNG files per second, high quality (CRF 20), the full width of the PNG files (explained in make_mcs_animation.py)
playback_fps = 4
video_quality = 20
output_width = 3200
# Where the PNG files and the mp4 go (None: {root_path}/quicklooks_trackpaths/ of the config file)
fig_basename = "mcsidc_"
fig_root = None

# The Dask workers import this file: the work is under __main__
if __name__ == "__main__":
    main(globals(), description=__doc__)
