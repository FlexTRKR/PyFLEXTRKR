# IDL FLEXTRKR MCS-IDC maps: `visualization/idl/`

Track maps and animations for the **old IDL FLEXTRKR** US MCS-IDC tracking (Li et al. 2021, ESSD 13, 827, [doi:10.5194/essd-13-827-2021](https://doi.org/10.5194/essd-13-827-2021)):
Tb and radar reflectivity with the tracked **MCS** in the look of the Tb + precipitation maps of PyFLEXTRKR (magenta outline on the Tb panel, the cloud-shield mask
shaded by track number on the reflectivity panel, purple track paths, track numbers) and the **IDC** (isolated deep convection) as **thin lines** (black by default in the command,
gold outlines and dark orange paths in the MRMS wrapper).

![IDL FLEXTRKR MCS-IDC maps, MRMS, 2025-05-21 00 UTC](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/idl_mcsidc_mrms.png)

The frame of 2025-05-21 00 UTC from the MRMS wrapper (the test period): Tb (a) and radar reflectivity (b) over the US. MCS 19815 is outlined in magenta on the Tb panel and its cloud-shield mask is shaded on
the reflectivity panel (the beige area under the echo), with its purple track and number; the IDC are the thin gold outlines and dark orange paths.

These scripts read the files of the IDL tracking, which have no PyFLEXTRKR config file and a different layout from the PyFLEXTRKR outputs. The maps of
PyFLEXTRKR outputs are made by [`visualization/plot_mcs_tracks.py`](mcs_maps.md) and are not changed by these scripts: everything here is a new file in
[`visualization/idl/`](../../visualization/idl) and uses the building blocks of `pyflextrkr/visualization` by import ([structure.md](structure.md)).

```
python visualization/idl/plot_idl_mcsidc_tracks.py -s START -e END --pixel_path DIR --trackstats_file FILE.nc --output DIR [options]
python visualization/idl/make_idl_mcsidc_animation_mrms.py [--set NAME=VALUE ...]
```

Run them from any folder with the PyFLEXTRKR environment. `-p 1 --workers N` (and the animation wrapper, which uses 32 workers) belongs on a compute node.

## The files

| | IDL FLEXTRKR (these scripts) | PyFLEXTRKR (`plot_mcs_tracks.py`) |
|---|---|---|
| pixel-level files | `mcstrack_YYYYMMDD_HHMM.nc` in `<startdate>_<enddate>/`, one hour each, time format `yyyymodd_hhmm` | the name and folder come from the config file, `yyyymodd_hhmmss` |
| masks | `cloudtracknumber` and `cloudtracknumber_type` (1: MCS, 2: IDC), both classes in one mask | one `cloudtracknumber` |
| fields | `tb`, `reflectivity` (dBZ, -9999 where there is no echo) | `tb`, `precipitation` or `reflectivity_comp` |
| statistics | `stats_linkpf/robust_mcs_tracks_<startdate>_<enddate>.nc`: `base_time`, `length`, `meanlon`, `meanlat`, `mcsconvection_index` (1: MCS, 2: IDC), attribute `time_resolution_hour` | `mcs_tracks_final_*.nc` with `track_duration`, `start_basetime`, `end_basetime`, PF variables |
| track number | the row of the track in the statistics file + 1 (the `tracks` coordinate starts at 0) | the same |
| config | none: the folder and the statistics file are arguments, `--output` too (the data folders are read-only) | `-c config.yml` |

Use `robust_mcs_tracks_*.nc`. The `mcs_tracks_*.nc` file next to it holds every tracked cloud system (1.2 million tracks in 2025, against 105 000 in the robust file) and its
rows are not the track numbers of the pixel-level files. Checked for 2025-05-18 12 UTC: the cloud number of the statistics at row N - 1 is a cloud of the mask of track N, for every
track of the frame, and `mcsconvection_index` agrees with `cloudtracknumber_type`.

## What is drawn

- **MCS, Tb panel (a)**: the outline of the mask in **magenta** (`--mcs_perim_color`; `--mcs_perim_width` pixels, default 6: a line of 2 pixels), as the Tb panel of the Tb + precipitation maps of
  [mcs_maps.md](mcs_maps.md).
- **MCS, reflectivity panel (b)**: the whole cloud-shield mask **shaded by track number** with the colormap `cet_g_bw_minc_minl` at 70 % opacity, under the reflectivity (no outline), as panel (b)
  of those maps (`mcs_cli.py` sets the same colormap). There is one color level per MCS track of the period (`mask_levels` in `idl_mcsidc_map.py`), so every MCS has its own color and keeps it
  from frame to frame; the color of a track depends on the other MCS of the period, as the track-number levels do in the PyFLEXTRKR maps. The MCS numbers are far apart among the IDC numbers,
  which is why the levels are made from the MCS of the period and not from a linear scale of the track number.
- **MCS, both panels**: the track path in **purple** (`--track_color`, `--track_lw`, default 1.5 points) with a filled circle at the initiation location, and the track number at the center of
  the mask (white halo, `--track_halo_*`).
- **IDC**: outline of 1 pixel (`--idc_perim_width`), the track path in 0.4 points (`--idc_track_lw`), no circle and no number, on both panels, drawn under the MCS. The command draws them black
  (`--idc_perim_color`, `--idc_track_color`); the MRMS wrapper sets `idc_perim_color="gold"` and `idc_track_color="darkorange"`, as in the snapshot above, and its docstring has the command with
  those two options. `--show_idc 0` leaves them out.
- The path of a track is drawn up to the time of the frame, for every step of the track (the mask exists before and after the MCS stage too), and for one more hour after its last step.
- A track is read when it is alive at some time of the period (first step before the end and last step after the start), so a long MCS that began days earlier is drawn; there is no lookback option.
- `--panels 2` (default): Tb (a) and reflectivity (b), `--layout top_bottom` (default) or `left_right`; `--panels 1`: the reflectivity panel only (shaded MCS masks, no outline). Both classes
  have their paths on both panels.
- The colormap and opacity of the shaded masks, the colormaps and levels of Tb and reflectivity, the titles and the font sizes are set in `look_of_the_maps` of
  [`idl_mcsidc_cli.py`](../../visualization/idl/idl_mcsidc_cli.py), as in the product blocks of `mcs_cli.py`.

## Options

The options that all families share (period, `--projection` and the map options, track style, `--figsize_x`, `--dpi`, `--skip_empty`, `--show_legend`) are those of [options.md](options.md). The ones of
this folder:

| option | meaning (default) |
|---|---|
| `--pixel_path`, `--trackstats_file`, `--output` | required: the folder of the pixel-level files, the statistics file, the folder of the PNG files |
| `--pixel_filebase`, `--time_format` | file base name (`mcstrack_`) and the time format of the file names (`yyyymodd_hhmm`) |
| `--panels`, `--layout` | 2 (Tb and reflectivity) or 1 (reflectivity); `top_bottom` or `left_right` |
| `--tb_varname`, `--var2_varname` | `tb`, `reflectivity` |
| `--mcs_perim_width`, `--mcs_perim_color` | MCS outline on the Tb panel: width in pixels (6; as `--perim_width` of `plot_mcs_tracks.py`: 1 is the thinnest, 4 one pixel, 6 two pixels) and color (magenta) |
| `--track_color`, `--track_lw`, `--track_marker`, `--track_marker_size`, `--track_marker_color`, `--track_text_size`, `--track_halo_color` | the MCS path, initiation symbol and number (purple, 1.5, o, 8, the path color, 10, white) |
| `--show_idc`, `--idc_perim_width`, `--idc_perim_color`, `--idc_perim_alpha` | draw the IDC (1), their outline width in pixels (1), color (k) and transparency (1) |
| `--idc_track_color`, `--idc_track_lw`, `--idc_track_ls` | the IDC path (k, 0.4, solid) |

The outlines are in pixels of the data and the paths in points, so they scale with `--figsize_x` and `--dpi` differently: after changing the size of the figure,
look at one frame and adjust `--mcs_perim_width` and `--track_lw`.

## The wrapper: `make_idl_mcsidc_animation_mrms.py`

The same as the wrappers of [animations.md](animations.md): the parameters are the variables at the top of the file, `--set NAME=VALUE` changes one, the work is done by
[`idl_mcsidc_animation.py`](../../visualization/idl/idl_mcsidc_animation.py) (the PNG frames, then the mp4, and a GIF with `--set gif_width=480`). The data are the MRMS 2025
files on CFS, the map is HRRR's Lambert conformal projection over the US, and the test period is 2025-05-18 to 2025-05-21 (96 hourly frames, `playback_fps=2`). The files go to
`{fig_root}/quicklooks_idl_mcsidc_2panel/{year}/` and `{fig_root}/animations_idl_mcsidc_2panel/` (`fig_root` is `$SCRATCH/mcs_idc_mrms` by default, a required parameter: there is no
tracking folder to write to).

```
python visualization/idl/make_idl_mcsidc_animation_mrms.py                                       # the test period, 2 panels
python visualization/idl/make_idl_mcsidc_animation_mrms.py --set plot_type=1panel                # reflectivity only
python visualization/idl/make_idl_mcsidc_animation_mrms.py --set start_date=2025-06-01T00 --set end_date=2025-06-03T23 --set n_workers=64
```

## Monthly animations on Slurm: `make_idl_mcsidc_slurm_tasks.py`

[`make_idl_mcsidc_slurm_tasks.py`](../../visualization/idl/make_idl_mcsidc_slurm_tasks.py) makes the task list and the job array script for one mp4 per month, the way
[`make_mcs_quicklook_slurm_tasks.py`](../../visualization/examples/make_mcs_quicklook_slurm_tasks.py) does for the PyFLEXTRKR track maps: one task (one line, one job of the array) per month,
each a run of the wrapper above for that month; everything about the cluster is an option. Nothing is submitted unless `--submit`.

```
python visualization/idl/make_idl_mcsidc_slurm_tasks.py $MCS_IDC_ROOT \
    --periods 2025-03 2025-09 --periods 2026-03 2026-09 --frames_root $SCRATCH/mcs_idc_mrms \
    --mp4_dir /path/to/MCS_IDC_animations --account <account> --qos regular --constraint cpu \
    --time 01:00:00 --workers 128 --output_dir slurm/idl_mcsidc_monthly
sbatch --array=1-14 slurm/idl_mcsidc_monthly/slurm.submit_idl_mcsidc_monthly.sh        # --array=1-14%4: at most 4 months at a time
```

- `--periods FIRST LAST` (months `YYYY-MM`, both included) can be given more than once: the example is the 14 months March to September of 2025 and 2026. A month runs from `YYYY-MM-01T00` to the 23 UTC of its
  last day.
- The pixel-level folder and the statistics file of a month are found in the data root: the folder `<startdate>_<enddate>` that covers the whole month (`20250101_20251231`, `20260101_20260930`) and
  `stats_linkpf/robust_mcs_tracks_<startdate>_<enddate>.nc`. The generator stops with a message if no folder or two folders cover a month, or if the statistics file is missing, and prints the number of
  pixel-level files of each month (2025-05 and 2026-09 miss 4 hourly files each: the animation skips them).
- The task of a month is the wrapper with `--set start_date= end_date= pixel_path= trackstats_file= plot_type= n_workers= fig_root= animation_dir=`, followed by `test -s` of the mp4, so a task whose mp4 was not
  written fails (the state of a Slurm job alone does not show that). The look of the maps is the wrapper's (to change it for all months, edit `make_idl_mcsidc_animation_mrms.py`).
- The script asks for one exclusive node per task (`-N 1 --exclusive`), sets `ulimit -n 32000` and `OMP_NUM_THREADS=1`, and writes the log of task *k* to `<output_dir>/logs/` (the generator makes the folder:
  a job whose log folder is missing fails without a message). It runs the python that started the generator (`--python`), so the environment needs no activation.
- The PNG frames go to `{frames_root}/quicklooks_idl_mcsidc_2panel/{year}/` (scratch: 1.9 MB per frame, about 1.4 GB per month), the mp4 to `--mp4_dir` (default `{frames_root}/animations_idl_mcsidc_2panel/`;
  about 165 MB per month of 744 frames, 2.3 GB for the 14 months): `idl_mcsidc_<first day>_<last day>.mp4`.

Measured on a Perlmutter CPU node with the first task cut to 6 days (144 frames, 128 workers; the end date and the output folders were the only changes of the task line): 154 s from start to the mp4 (31.9 MB),
and about 97 GB of memory above the node's idle use (0.75 GB per worker; a node has 512 GB). A month has 5 times as many frames, so it takes some 10-15 minutes; the 1 hour of the example is more than 4 times that.
The colors of the shaded MCS masks depend on the MCS of the plotted period, so a month has its own colors.

## Files and tests

| file | content |
|---|---|
| [`idl_mcsidc_stats.py`](../../visualization/idl/idl_mcsidc_stats.py) | `get_idl_mcsidc_track_stats`: the MCS and IDC tracks of a period from the statistics file |
| [`idl_mcsidc_map.py`](../../visualization/idl/idl_mcsidc_map.py) | `plot_map` (the figure), `work_for_time_loop` (one pixel-level file: the mask split by class, the outlines, the frame) |
| [`idl_mcsidc_cli.py`](../../visualization/idl/idl_mcsidc_cli.py) | arguments, the look of the maps (`look_of_the_maps`), the files of the period, the loop |
| [`idl_mcsidc_animation.py`](../../visualization/idl/idl_mcsidc_animation.py) | `DEFAULTS` and `main` of the wrapper: frames, mp4, GIF |
| [`plot_idl_mcsidc_tracks.py`](../../visualization/idl/plot_idl_mcsidc_tracks.py), [`make_idl_mcsidc_animation_mrms.py`](../../visualization/idl/make_idl_mcsidc_animation_mrms.py) | the command and the wrapper |
| [`make_idl_mcsidc_slurm_tasks.py`](../../visualization/idl/make_idl_mcsidc_slurm_tasks.py) | the task list and the job array script of the monthly animations (above) |

A script finds the modules next to it because Python puts the folder of the script first on the path (no `sys.path` edit), and the Dask workers get the same path, so the commands work from any
folder; `python -I` and a copy of a script in another folder do not. The tests are in `tests/test_viz_idl_mcsidc.py`: synthetic files in the IDL format (the reader, the split of the mask by class,
the command line, 1 and 2 panels, the parallel run against the serial one, the scripts' imports). They need cartopy and `colormaps`, like the other `tests/test_viz_*.py`.
`tests/test_viz_idl_mcsidc_slurm.py` tests the Slurm task generator (months, run folders, task lines, the job script, the messages); it needs only the standard library.

## Limits

- The reader and the maps were made for `MCS_IDC_MRMS` (2021-2026). The GridRad runs (`MCS_IDC_Gridradv3`, `MCS_IDC_Gridradv4`) were not readable when this was made and are not tested.
- `mcs_type` (squall line or not), `mcs_status`, the PF variables and the merge and split cloud numbers of the statistics are not used.
- A frame of the whole US takes 15-20 s to draw serially (measured: 3 frames in 54 s on a login node, including the start; the 1.2 million pixels of each field go through the
  projection), so a period of days needs `-p 1` on a compute node. The 96 frames of the test period and the mp4 (21 MB, 1920 x 2302 pixels, 48 s) took about 4 minutes with 32 workers.
