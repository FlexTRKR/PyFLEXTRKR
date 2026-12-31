# MCS-IDC maps: `examples/plot_mcs-idc_tracks.py`

Maps and animations of PyFLEXTRKR tracking of mesoscale convective systems (MCS) and isolated deep convection (IDC) from Tb and 3D radar. The tracking itself is described in [tbradar_mcs_idc.md](../tbradar_mcs_idc.md).

![MCS and IDC over the US, MRMS, 14 June 2025, 12 UTC](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_idc_mrms_20250614_12utc_trajectory.png)

*14 June 2025, 12 UTC, from MRMS data. (a) Tb; (b) low-level radar reflectivity. MCS 170 and 171 have purple tracks. The IDC have thin yellow outlines and orange tracks.*

## Make the maps

You need the config file of a tracking run with `track_idc: True`. From the repository folder:

```bash
python "visualization/examples/plot_mcs-idc_tracks.py" --set config_file=/path/to/config.yml \
    --set start_date=2025-06-13T06 --set end_date=2025-06-15T05
```

This makes one PNG file per hour and an mp4 in `{root_path}/quicklooks_trackpaths/` of the run. The script uses 64 parallel workers, so run it on a compute node, or lower the number with `--set n_workers=4`.

For the layout of the figure above, with one panel above the other:

```bash
python "visualization/examples/plot_mcs-idc_tracks.py" --set config_file=/path/to/config.yml \
    --set start_date=2025-06-14T12 --set end_date=2025-06-14T12 \
    --set layout=top_bottom --set figsize_x=10 --set tight_margins=True --set run_ffmpeg=false
```

No tracking run yet? [`demos/demo_mcs_idc_mrms.sh`](../../demos/demo_mcs_idc_mrms.sh) tracks 2 days of MRMS data and makes these maps.

## What is drawn

| | Tb panel (a) | Reflectivity panel (b) |
|---|---|---|
| **MCS cloud shield** | Magenta outline | Shaded, one color per MCS |
| **MCS track** | Purple path with a dot where the MCS started, and its number | The same |
| **IDC** | Thin yellow outline and orange path, no number | The same |

- The number is `mcs_number` in the statistics: 1, 2, 3, ... within the run.
- A path is drawn up to the time of the frame.
- The color of a shaded MCS stays the same from frame to frame, but can differ between two plots of different periods.

## Settings to change

Every setting is a variable at the top of [the script](../../visualization/examples/plot_mcs-idc_tracks.py). Change it there, or with `--set NAME=VALUE`:

| Setting | Default | Meaning |
|---|---|---|
| `start_date`, `end_date` | | Period to plot, both ends included |
| `layout` | `left_right` | `top_bottom`: one panel above the other |
| `figsize_x`, `figsize` | `16`, not set | Width of the figure [inches]; `figsize=[10,12]` sets the width and height |
| `tight_margins` | `False` | `True`: little white space around the maps (not with `figsize`) |
| `dbz_varname` | `reflectivity_lowlevel` | `reflectivity_comp`: composite reflectivity |
| `extent_xy` | the contiguous US | Map region [km] in the map projection; `None`: the whole domain of the data |
| `show_idc` | `True` | `False`: only the MCS |
| `idc_perim_color`, `idc_track_color` | `gold`, `darkorange` | Colors of the IDC |
| `n_workers` | `64` | Parallel workers |
| `playback_fps` | `4` | Hours per second in the video |
| `fig_root` | not set | Another folder for the figures, for a run in a read-only folder |

If the output files were moved after the run, also set `pixel_path` and `trackstats_file`; the script explains how. All other map options are in [options.md](options.md) and [mcs_maps.md](mcs_maps.md).

## Maps of the IDL data set

The older US MCS-IDC data made with the IDL version of FLEXTRKR has different files and its own plot scripts: [idl_flextrkr_mcsidc_maps.md](idl_flextrkr_mcsidc_maps.md).
