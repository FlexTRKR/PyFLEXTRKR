#!/usr/bin/env python
r"""
Animation of the IDL FLEXTRKR US MCS-IDC tracking (Li et al. 2021, doi:10.5194/essd-13-827-2021) with the MRMS radar, 2025: Tb (a) and
radar reflectivity (b) over the contiguous US on a Lambert conformal map, as an mp4 (and a GIF with --set gif_width=...). The MCS look
is that of the Tb + precipitation maps of PyFLEXTRKR: magenta outline on the Tb panel, the cloud-shield mask shaded by track number on
the reflectivity panel, purple track paths with the track numbers. The IDC (isolated deep convection) are thin lines, gold outlines and
dark orange paths here (the defaults of the command are black).

For the files of the OLD IDL FLEXTRKR (mcstrack_YYYYMMDD_HHMM.nc, robust_mcs_tracks_*.nc). The maps of PyFLEXTRKR outputs are made by
visualization/examples/make_mcs_animation*.py. The files are on CFS (read-only), so the PNG files and the mp4 go to fig_root.

Run it from any folder (the PNG frames are made on n_workers Dask workers: use a compute node), with MCS_IDC_ROOT set to the folder of the
IDL FLEXTRKR run (the folder with 20250101_20251231/ and stats_linkpf/):
    MCS_IDC_ROOT=/path/to/MCS_IDC_MRMS python make_idl_mcsidc_animation_mrms.py
or with another period, more workers or one panel, without editing the file:
    python make_idl_mcsidc_animation_mrms.py --set start_date=2025-06-01T00 --set end_date=2025-06-03T23 --set n_workers=64
    python make_idl_mcsidc_animation_mrms.py --set plot_type=1panel

The PNG files are in {fig_root}/quicklooks_idl_mcsidc_2panel/{year}/, the animation in {fig_root}/animations_idl_mcsidc_2panel/. The
parameters that are not set here have the values of DEFAULTS in idl_mcsidc_animation.py (next to this file), where the work is done.

The same frames with plot_idl_mcsidc_tracks.py alone (these are the options of the `Options:` line that this script prints):
    python plot_idl_mcsidc_tracks.py -s 2025-05-18T00 -e 2025-05-21T23 --pixel_path $ROOT/20250101_20251231 \
        --trackstats_file $ROOT/stats_linkpf/robust_mcs_tracks_20250101_20251231.nc --output $SCRATCH/mcs_idc_mrms/frames \
        --projection LambertConformal --central_longitude -97.5 --central_latitude 38.5 --standard_parallels 38.5 \
        --draw_border 1 --draw_state 1 --state_color gray --idc_perim_color gold --idc_track_color darkorange --figsize_x 12 -p 1 --workers 32
"""
import os
from idl_mcsidc_animation import main

# The test period: 4 days of hourly files
start_date = "2025-05-18T00"
end_date = "2025-05-21T23"
# The IDL FLEXTRKR files: the folder of the pixel-level files and the track statistics file (the robust MCS / IDC tracks of 2025).
# The root folder of the IDL FLEXTRKR run comes from the environment variable MCS_IDC_ROOT (or --set pixel_path=... --set trackstats_file=...)
_root = os.environ.get("MCS_IDC_ROOT", "/path/to/MCS_IDC_MRMS")
pixel_path = f"{_root}/20250101_20251231"
trackstats_file = f"{_root}/stats_linkpf/robust_mcs_tracks_20250101_20251231.nc"
# Tb (a) above reflectivity (b); plot_type = "1panel" for the reflectivity only
plot_type = "2panel"
layout = "top_bottom"
# Map: HRRR's Lambert conformal projection over the contiguous US, the whole domain of the data (no extent), 12 inches wide
projection = "LambertConformal"
central_longitude = -97.5
central_latitude = 38.5
standard_parallels = [38.5]
figsize_x = 12
# IDC track and perimeter colors
idc_track_color = "darkorange"
idc_perim_color = "gold"
# Coastlines and country borders black, state borders thin gray (so that the IDC lines, gold and dark orange above, stand out)
draw_border = 1
draw_state = 1
state_color = "gray"
state_linewidth = 0.5
title_prefix = "US MCS-IDC (IDL FLEXTRKR, MRMS)"
legend_loc = "lower left"
# Execution: Dask workers (a compute node)
parallel_mode = 1
n_workers = 64
# FFmpeg animation parameters (explained in visualization/examples/make_mcs_animation.py, tested in docs/visualization/animations.md)
playback_fps = 2       # PNG files shown per second = the playback speed: hourly files, so 2 hours of data per second
frame_stride = 1       # use every Nth PNG file (2 = every second file)
video_quality = 24     # CRF of libx264 (lower = better quality and larger file)
output_width = 1920    # video width in pixels, never enlarged
# GIF: off by default; --set gif_width=480 --set gif_duration=8 for a README
gif_width = None
gif_duration = None
# Where the PNG frames and the animation go (required: the data folders are read-only)
fig_root = os.path.join(os.environ.get("SCRATCH", "."), "mcs_idc_mrms")

# The Dask workers import this file: the work is under __main__
if __name__ == "__main__":
    main(globals(), description=__doc__)
