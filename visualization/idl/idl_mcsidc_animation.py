"""
Animation of the IDL FLEXTRKR US MCS-IDC tracking from a set of parameters: the PNG frames (idl_mcsidc_cli.main, the options of
plot_idl_mcsidc_tracks.py), the mp4 and optionally a GIF (pyflextrkr.visualization.animation).

The wrapper script keeps the parameters as variables at the top of the file, so you can edit them or set them on the command line
(--set NAME=VALUE), and calls main(globals()):
    visualization/idl/make_idl_mcsidc_animation_mrms.py      MRMS MCS-IDC tracking over the US, 2025
A wrapper sets the parameters it needs; DEFAULTS below lists all of them (a parameter left out has the value listed there).
There is no PyFLEXTRKR config file, so the folders of the PNG files and of the animation have to be given (fig_root, or figdir and
animation_dir): the data folders are read-only.

Called by: the wrapper script above. Calls: idl_mcsidc_cli.main (the PNG frames), pyflextrkr.visualization.animation.make_animation
(mp4 and GIF with ffmpeg).
"""
import os
import sys
from pyflextrkr.visualization.cli_common import options_to_argv
from pyflextrkr.visualization.animation import frames_in_range, make_animation
from pyflextrkr.visualization import wrapper_common
from pyflextrkr.visualization.wrapper_common import to_plain
from idl_mcsidc_cli import main as plot_idl_mcsidc_tracks

# All parameters and their values when a wrapper does not set them (None: the default of plot_idl_mcsidc_tracks.py)
DEFAULTS = dict(
    # What to plot: plot_type '2panel' (Tb (a), reflectivity (b)) or '1panel' (reflectivity only)
    plot_type='2panel',
    start_date=None, end_date=None,                       # 'YYYY-MM-DDTHH' (or with :MM)
    # The files of the IDL FLEXTRKR tracking: the folder of the pixel-level files (mcstrack_*.nc), the statistics file
    # (robust_mcs_tracks_*.nc), the base name and the time format of the pixel-level file names
    pixel_path=None, trackstats_file=None, pixel_filebase='mcstrack_', time_format='yyyymodd_hhmm',
    # Map extent: lon_min, lon_max, lat_min, lat_max (None: the whole domain of the data); subset 1 reads only the pixels of the extent
    lon_min=None, lon_max=None, lat_min=None, lat_max=None, subset=0,
    # 2 panels: 'top_bottom' (panel (a) above panel (b)) or 'left_right'
    layout='top_bottom',
    parallel_mode=1, n_workers=32,
    figsize=None, figsize_x=12, dpi=None,                 # figsize [width, height] in inches, or figsize_x (the height follows the map)
    title_prefix='',
    fontsize=None, show_track_numbers=None,               # show_track_numbers: [panel (a), panel (b)], e.g. [True, False]
    # Map projection (None: PlateCarree) and its parameters
    projection=None, central_longitude=None, central_latitude=None, standard_parallels=None, lat_range=None,
    map_aspect=None,                                      # 'equal' (default) or 'auto'
    draw_border=None, draw_state=None, draw_river=None, map_resolution=None,       # None: the default of plot_idl_mcsidc_tracks.py (no)
    # Style of each map feature (None: black coastlines, 0.8 points, opaque): color, line width [points], transparency
    land_color=None, land_linewidth=None, land_alpha=None, border_color=None, border_linewidth=None, border_alpha=None,
    state_color=None, state_linewidth=None, state_alpha=None, river_color=None, river_linewidth=None, river_alpha=None,
    # MCS: outline width [pixels] and color, path, initiation symbol and number (None: the default look: thick black)
    mcs_perim_width=None, mcs_perim_color=None,
    track_color=None, track_lw=None, track_ls=None, track_alpha=None, track_marker=None, track_marker_size=None,
    track_text_size=None, track_text_color=None, track_text_alpha=None,
    track_halo_color=None, track_halo_width=None, track_halo_alpha=None,
    # IDC: drawn or not, outline width [pixels], color, transparency, path color, line width [points] and style (None: the defaults of the command, thin and black)
    show_idc=None, idc_perim_width=None, idc_perim_color=None, idc_perim_alpha=None,
    idc_track_color=None, idc_track_lw=None, idc_track_ls=None,
    show_legend=None, legend_loc=None,
    skip_empty=None,                                      # True: no frame for times without a tracked object
    cbar_thickness=None,                                  # how thin the colorbars are
    # What to run
    run_plotting=True,                                    # False: use the PNG files that exist
    run_ffmpeg=True,                                      # False: only the PNG files
    # mp4 (ffmpeg), see pyflextrkr/visualization/animation.py: PNG files per second (the speed), use every Nth PNG file, frame rate of the
    # video file (None: playback_fps repeated to at least 10 per second), quality (CRF, lower = better and larger), width in pixels, x264 preset
    playback_fps=2, frame_stride=1, video_fps=None, video_quality=24, output_width=1920, video_preset=None,
    # GIF from the mp4 (for READMEs): width in pixels (None: no GIF), frames per second (None: playback_fps), the part of the mp4
    # (start and duration in seconds, None: to the end), colors, dither
    gif_width=None, gif_fps=None, gif_start=0.0, gif_duration=None, gif_colors=256, gif_dither='none',
    # Output (required, the data folders are read-only): the PNG files are in figdir, the animation in animation_dir. fig_root: the PNG files in
    # {fig_root}/quicklooks_idl_mcsidc_{plot_type}/{year}/, the animation in {fig_root}/animations_idl_mcsidc_{plot_type}/
    fig_root=None, figdir=None, animation_dir=None, fig_basename='idl_mcsidc_',
)

#-----------------------------------------------------------------------
def apply_overrides(params, argv=None, description=None):
    """
    Set parameters from the command line, --set NAME=VALUE (wrapper_common.apply_overrides).

    Args:
        params: dictionary of the parameters (changed in place).
        argv: list of string, optional. Command line (default: sys.argv[1:]).
        description: string, optional. Text of --help.

    Returns:
        params: the same dictionary.
    """
    return wrapper_common.apply_overrides(params, DEFAULTS, 'idl_mcsidc_animation.DEFAULTS', argv, description)

#-----------------------------------------------------------------------
def complete_parameters(params):
    """
    The parameters of a wrapper with the defaults filled in, checked, and the names that depend on them.

    Args:
        params: dictionary. The parameters of a wrapper (the names of DEFAULTS; others are ignored with a warning).

    Returns:
        p: dictionary. All parameters of DEFAULTS, plus panels (1 or 2), start_year, and figdir / animation_dir made from fig_root.
    """
    unknown = [k for k in params if k not in DEFAULTS]
    if unknown:
        print(f"WARNING: not a parameter of the animation (ignored): {', '.join(unknown)}")
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    if p['plot_type'] not in ("1panel", "2panel"):
        raise ValueError(f"Invalid plot_type: {p['plot_type']}. Must be one of ['1panel', '2panel']")
    for key in ('start_date', 'end_date', 'pixel_path', 'trackstats_file'):
        if p[key] is None:
            raise ValueError(f"The parameter {key} is not set")
    p['start_date'], p['end_date'] = str(to_plain(p['start_date'])), str(to_plain(p['end_date']))
    p['panels'] = 1 if p['plot_type'] == "1panel" else 2
    p['start_year'] = p['start_date'].split('-')[0]
    # The folders of the PNG files and the animation: from fig_root unless they are given
    if p['figdir'] is None or p['animation_dir'] is None:
        if p['fig_root'] is None:
            raise ValueError("Set fig_root (or figdir and animation_dir): the folders of the IDL FLEXTRKR data are read-only")
        root = p['fig_root'].rstrip('/') + '/'
        if p['figdir'] is None:
            p['figdir'] = f"{root}quicklooks_idl_mcsidc_{p['plot_type']}/{p['start_year']}/"
        if p['animation_dir'] is None:
            p['animation_dir'] = f"{root}animations_idl_mcsidc_{p['plot_type']}/"
    # The folders end with a slash: the file names are made as folder + name (the mp4, the search of the PNG files), so a folder that was
    # given without one (--set animation_dir=/path/to/mp4) would put the files next to the folder with the folder name as a prefix
    p['figdir'] = p['figdir'].rstrip('/') + '/'
    p['animation_dir'] = p['animation_dir'].rstrip('/') + '/'
    return p

#-----------------------------------------------------------------------
def plot_options(p):
    """
    The options of plot_idl_mcsidc_tracks.py for these parameters.

    Args:
        p: dictionary. complete_parameters().

    Returns:
        options: dictionary. The long option names without the dashes (None: the default of the option), for
            cli_common.options_to_argv.
    """
    extent = [p['lon_min'], p['lon_max'], p['lat_min'], p['lat_max']]
    two_panels = p['panels'] == 2
    show_numbers = p['show_track_numbers']
    return dict(
        start=p['start_date'], end=p['end_date'],
        pixel_path=p['pixel_path'], trackstats_file=p['trackstats_file'], pixel_filebase=p['pixel_filebase'],
        time_format=p['time_format'],
        panels=p['panels'],
        extent=extent if all(v is not None for v in extent) else None,
        subset=p['subset'],
        parallel=p['parallel_mode'], workers=p['n_workers'],
        output=p['figdir'], title_prefix=p['title_prefix'],
        figsize=p['figsize'], figsize_x=p['figsize_x'], dpi=p['dpi'],
        figbasename=p['fig_basename'], fontsize=p['fontsize'],
        show_track_numbers=None if show_numbers is None else list(show_numbers)[:2 if two_panels else 1],
        projection=p['projection'], central_longitude=p['central_longitude'], central_latitude=p['central_latitude'],
        standard_parallels=p['standard_parallels'], lat_range=p['lat_range'],
        map_aspect=p['map_aspect'], map_resolution=p['map_resolution'],
        draw_border=p['draw_border'], draw_state=p['draw_state'], draw_river=p['draw_river'],
        land_color=p['land_color'], land_linewidth=p['land_linewidth'], land_alpha=p['land_alpha'],
        border_color=p['border_color'], border_linewidth=p['border_linewidth'], border_alpha=p['border_alpha'],
        state_color=p['state_color'], state_linewidth=p['state_linewidth'], state_alpha=p['state_alpha'],
        river_color=p['river_color'], river_linewidth=p['river_linewidth'], river_alpha=p['river_alpha'],
        mcs_perim_width=p['mcs_perim_width'], mcs_perim_color=p['mcs_perim_color'],
        track_color=p['track_color'], track_lw=p['track_lw'], track_ls=p['track_ls'], track_alpha=p['track_alpha'],
        track_marker=p['track_marker'], track_marker_size=p['track_marker_size'],
        track_text_size=p['track_text_size'], track_text_color=p['track_text_color'], track_text_alpha=p['track_text_alpha'],
        track_halo_color=p['track_halo_color'], track_halo_width=p['track_halo_width'], track_halo_alpha=p['track_halo_alpha'],
        show_idc=p['show_idc'], idc_perim_width=p['idc_perim_width'], idc_perim_color=p['idc_perim_color'],
        idc_perim_alpha=p['idc_perim_alpha'], idc_track_color=p['idc_track_color'], idc_track_lw=p['idc_track_lw'],
        idc_track_ls=p['idc_track_ls'],
        show_legend=p['show_legend'], legend_loc=p['legend_loc'],
        skip_empty=p['skip_empty'], cbar_thickness=p['cbar_thickness'],
        # The layout of 2 panels (a 1-panel map does not use it)
        layout=p['layout'] if two_panels else None,
    )

#-----------------------------------------------------------------------
def main(params, argv=None, description=None):
    """
    Make the PNG frames, the mp4 and the GIF of the parameters of a wrapper script.

    Args:
        params: dictionary
            The parameters of the wrapper, i.e. its globals() (only the names of DEFAULTS are used).
        argv: list of string, optional
            Command line (default: sys.argv[1:]); --set NAME=VALUE changes a parameter.
        description: string, optional
            Text of --help (the docstring of the wrapper).
    """
    values = wrapper_common.parameters_of(params)
    apply_overrides(values, argv, description)
    p = complete_parameters(values)

    start_date_str = p['start_date'].split('T')[0]  # YYYY-MM-DD
    end_date_str = p['end_date'].split('T')[0]
    animation_name = f"{p['animation_dir']}{p['fig_basename']}{start_date_str}_{end_date_str}"

    print("Make IDL FLEXTRKR MCS-IDC tracking animation")
    print(f"Plot type: {p['plot_type']}")
    print(f"Plotting: idl_mcsidc_cli.main (visualization/idl/plot_idl_mcsidc_tracks.py)")
    print(f"Date range: {p['start_date']} to {p['end_date']}")
    print(f"Execution mode: Plotting={'yes' if p['run_plotting'] else 'no'}, FFmpeg={'yes' if p['run_ffmpeg'] else 'no'}")

    # Create directories if they don't exist
    if p['run_ffmpeg']:
        os.makedirs(p['animation_dir'], exist_ok=True)
    if p['run_plotting']:
        os.makedirs(p['figdir'], exist_ok=True)

    #########################################################
    # Plot the PNG frames
    #########################################################
    if p['run_plotting']:
        print(f"Running the plotting with {p['n_workers']} workers...")
        argv_plot = options_to_argv(plot_options(p))
        print(f"Options: {' '.join(argv_plot)}")
        try:
            plot_idl_mcsidc_tracks(argv_plot)
        except SystemExit as err:
            if err.code not in (None, 0):
                print(f"Error: Plotting failed: {err.code}")
                sys.exit(1)
        print("Plotting completed successfully")
    else:
        print("Skipping plotting - using existing PNG files")

    #########################################################
    # mp4 (and GIF) with ffmpeg
    #########################################################
    if not p['run_ffmpeg']:
        print("Skipping animation creation - PNG files ready for manual processing")
        return

    print("Creating animation from PNG files...")
    # All PNG files of the figure name within the date range
    expected_files = frames_in_range(p['figdir'], p['fig_basename'], p['start_date'], p['end_date'])
    print(f"Found {len(expected_files)} PNG files within date range")
    if len(expected_files) == 0:
        print("No PNG files found within the specified date range!")
        print(f"   Check directory: {p['figdir']}")
        print(f"   Expected pattern: {p['fig_basename']}YYYYMMDD_HHMMSS.png")
        sys.exit(1)

    mp4_file = f"{animation_name}.mp4"
    returncode = make_animation(expected_files, mp4_file, playback_fps=p['playback_fps'], frame_stride=p['frame_stride'],
                                video_fps=p['video_fps'], video_quality=p['video_quality'], output_width=p['output_width'],
                                video_preset=p['video_preset'], gif_width=p['gif_width'], gif_fps=p['gif_fps'],
                                gif_start=p['gif_start'], gif_duration=p['gif_duration'], gif_colors=p['gif_colors'],
                                gif_dither=p['gif_dither'])
    if returncode != 0:
        sys.exit(1)
    print(f"View animation here: {mp4_file}")
