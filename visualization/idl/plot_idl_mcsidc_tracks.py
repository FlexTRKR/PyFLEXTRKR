#!/usr/bin/env python
"""
Plot the tracks of the IDL FLEXTRKR US MCS-IDC tracking (Li et al. 2021, doi:10.5194/essd-13-827-2021) on Tb and radar reflectivity
snapshots, with the look of the Tb + precipitation maps of PyFLEXTRKR for the MCS: outlined in magenta on the Tb panel, the cloud-shield
mask shaded by track number (colormap cet_g_bw_minc_minl) on the reflectivity panel, purple track paths with a circle at the initiation
location, and the track numbers. The IDC (isolated deep convection) are thin lines (outline and path), black by default. One PNG per pixel-level
file (one per hour).

This is for the files of the old IDL FLEXTRKR (mcstrack_YYYYMMDD_HHMM.nc and robust_mcs_tracks_*.nc), which have no PyFLEXTRKR config
file. The maps of PyFLEXTRKR outputs are made by visualization/plot_mcs_tracks.py. docs/visualization/idl_flextrkr_mcsidc_maps.md
describes the files and the options.

Usage (from any folder; use a compute node for -p 1):
    python plot_idl_mcsidc_tracks.py -s 2025-05-18T00 -e 2025-05-21T23 \
        --pixel_path $MCS_IDC_ROOT/20250101_20251231 \
        --trackstats_file $MCS_IDC_ROOT/stats_linkpf/robust_mcs_tracks_20250101_20251231.nc \
        --output $SCRATCH/mcs_idc_mrms/frames -p 1 --workers 32

Required: -s -e (first and last time) --pixel_path --trackstats_file --output
--panels            2 (default: Tb (a) and reflectivity (b); --layout top_bottom or left_right) or 1 (reflectivity only)
--mcs_perim_width   MCS outline width in pixels on the Tb panel (default 6, thick); --mcs_perim_color (default magenta)
--track_lw --track_color --track_marker --track_marker_size   the MCS path and its initiation symbol (default: purple, 1.5, o)
--show_track_numbers --track_text_size --track_text_color --track_halo_color --track_halo_width --track_halo_alpha   the MCS numbers
--show_idc 0|1      draw the IDC (default 1); --idc_perim_width (1) --idc_perim_color --idc_perim_alpha --idc_track_lw (0.4)
                    --idc_track_color --idc_track_ls
Map: --projection --central_longitude --central_latitude --standard_parallels --extent --subset --lon_ticks --lat_ticks
     --grid_linewidth --draw_land --draw_border --draw_state --draw_river (and the style of each) --map_aspect --map_resolution
Figure: --figbasename --figname_type --title_prefix --figsize W H --figsize_x --dpi --fontsize --skip_empty --show_legend --legend_loc
        --cbar_thickness
(python plot_idl_mcsidc_tracks.py --help lists them all)

The code is in this folder: idl_mcsidc_cli.py (arguments, main), idl_mcsidc_map.py (the plot function and the loop body),
idl_mcsidc_stats.py (the statistics file); the building blocks (projections, outlines, colorbars, the loop over the files) are those of
pyflextrkr/visualization.

Zhe Feng, PNNL
contact: Zhe.Feng@pnnl.gov
"""
__author__ = "Zhe.Feng@pnnl.gov"

from idl_mcsidc_cli import main

if __name__ == "__main__":
    main()
