# MCS and isolated deep convection tracking from Tb + 3D radar

PyFLEXTRKR tracks mesoscale convective systems (MCS) and isolated deep convection (IDC) together, from infrared brightness temperature (Tb), 3D radar reflectivity and hourly precipitation. The method is that of the US MCS-IDC data set of
[Li et al. (2021, ESSD)](https://doi.org/10.5194/essd-13-827-2021), which was made with the IDL version of FLEXTRKR. The radar definition of an MCS is that of [Feng et al. (2019, J. Climate)](https://doi.org/10.1175/JCLI-D-19-0137.1).

![MCS and isolated deep convection over the US, 13-15 June 2025: Tb and radar reflectivity](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_idc_mrms_20250613_3days_trajectory.gif)

*MCS and IDC from MRMS, 13-15 June 2025, hourly. (a) Tb with the MCS outlined in magenta. (b) Low-level reflectivity with the MCS shaded. Purple: MCS tracks with their numbers. Thin yellow outlines and orange tracks: IDC. [Sharper video (mp4)](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_idc_mrms_20250613_3days_trajectory.mp4). Made with [plot_mcs-idc_tracks.py](../visualization/examples/plot_mcs-idc_tracks.py).*

```bash
python runscripts/run_mcs_tbpf_unified.py config.yml     # start from config/config_mcs_idc_mrms_example.yml
```

For a year or more, [run a campaign](#many-months-a-campaign) with `--layout single`: one job per year, on one node.

Contents: [Method](#method) - [Input data](#input-data) - [Config parameters](#config-parameters) - [Many months](#many-months-a-campaign) - [Output](#output) - [Lifecycle stages](#lifecycle-stages) - [Differences from the IDL version](#differences-from-the-idl-version) - [Test with the IDL settings](#test-with-the-idl-settings) - [Discrepancies and errors in the IDL version](#discrepancies-and-errors-in-the-idl-version) - [Performance](#performance)

## Method

1. **Radar echo classification** (SL3D, [Starzec et al. 2017](https://doi.org/10.1175/MWR-D-16-0089.1)): every column with echo is convective, convective updraft, precipitating stratiform, non-precipitating stratiform or anvil.
2. **Cold cloud shields (CCS)**: cold cores grow outward to the edge of the cold cloud. CCSs that share a coherent precipitation feature (PF) in the radar data become one.
3. **Tracking**: CCSs that overlap between two hours are linked. Every CCS gets a track, also one that lasts a single hour.
4. **MCS candidates**: tracks with a large CCS for several hours. Short tracks that merge into them or split from them are folded in, if they live completely within the MCS. The same is done for the other tracks ([rule](#merging-and-splitting-tracks)).
5. **PF statistics** under the CCS: size, rain, and the convective features and their echo tops.
6. **MCS or IDC**: a candidate that passes the radar test is an MCS. Every other track that has convection and rain at the same time is an IDC.
7. **Lifecycle stages** of every MCS, hour by hour: cloud only, unorganized convection, genesis, mature, decay and redeveloping ([rules](#lifecycle-stages)).
8. **Outputs**: the track statistics (row tables and a dense netCDF file), pixel-level maps with the track numbers, the movement, and monthly maps.

### Merging and splitting tracks

The rule is that of the radar MCS tracking (`identifymcs_radar`), with the same code:

1. **Candidate**: a track shorter than 6 hours that is not an MCS and merges into, or splits from, another track.
2. **Main track**: the track that it merges into or splits from. If that one is itself a candidate, the link is followed to the first track that is not.
3. **Folded** only if every hour of the candidate is also an hour of the main track. Its clouds then belong to the main track.
4. **A second choice**: a candidate that merges into one track and splits from another is tested with the one it merges into first, then with the one it splits from.
5. **Otherwise it stays a track of its own**, with all its hours. Nothing is cut off and no hour is lost.

In a chain (A merges into B, B into C) the track closest to the main track is decided first. If B does not live within C, B stays a track, and A is then tested with B.

Example: a track splits from a 6-hour IDC after 3 hours and lives 5 hours. The IDC ends 2 hours before it, so it stays a track of 5 hours. IDL folds the 3 hours in common and keeps the last 2 hours as a track.

> **To be revisited:** tracks that split from a main track and outlive it, and tracks that start before the main track that they merge into. Possible ways: fold the hours in common, as IDL does, or join the tracks of one system. The second is proposed for the radar MCS tracking (conus_tracking, `docs/mcs_identification_chains.md`).

**Folding comes before the radar test**, so it uses the types from the Tb. A track that is an MCS in Tb but fails the radar test (`idc_source` 2, or no output if it has no convection and rain) was treated as an MCS: it has its folded tracks (with `mcs_tb_merge_duration` and `mcs_tb_split_duration`) and is never folded into another track. In the 2021 MRMS data (before the changes of December 2026) the 607 tracks with `idc_source` 2 have 53,873 folded clouds, the 441 MCS 42,321. If the IDC durations differ from those of the MCS, or are null, `idc_source` 2 and 1 are not folded with the same rule.

Tb+PF runs, which keep only the MCS, use an older rule: every short track with a direct link to an MCS is folded, and its hours outside the life of the MCS are not used.

### Criteria

| | Li et al. (2021) | Feng et al. (2019) | PyFLEXTRKR example config |
|---|---|---|---|
| **Cloud and tracking** | | | |
| Cold core / cold cloud shield | Tb < 225 K / < 241 K | - / < 241 K | 225 K / 241 K |
| Smallest CCS | 64 km² (4 pixels) | - | 64 km² |
| CCSs joined by a shared PF | Reflectivity at 2 km, smoothed over 5 x 5 pixels, above 28 dBZ | the same idea | Composite reflectivity, 5 x 5, 28 dBZ ([why](#differences-from-the-idl-version)) |
| Overlap to link two hours | > 50 % | > 50 % | > 50 % |
| **MCS** | | | |
| CCS area | > 60,000 km² | > 60,000 km² | > 60,000 km² |
| CCS duration | **more than** 6 continuous hours | - | **at least** 6 hours |
| PF major axis | > 100 km | > 100 km | at least 100 km |
| Convective echo | At least 16 km² with 45 dBZ in the column and rain > 1 mm/h | 45 dBZ at any level | Convective area with 45 dBZ in the PF |
| PF duration | More than 5 consecutive hours | At least 6 hours | At least 6 consecutive hours |
| Merging and splitting tracks folded in | At most 5 h long | - | Shorter than 6 h and completely within the MCS |
| **IDC** | | | |
| CCS | At least 64 km² | - | At least 64 km² |
| Convection and rain | Convective feature (rain > 0) and PF (rain > 1 mm/h), major axes of at least 4 km, in the same hour for at least 1 h | - | One pixel of each in the same hour, for at least 1 h |
| **SL3D, convective if one is true** | | | |
| Echo top | 25 dBZ at 10 km or higher | | the same |
| Above the melting level | 45 dBZ more than 1 km above it | | the same |
| Peakedness | Reflectivity minus the median within 12 km exceeds max(4, 10 - Z²/337.5) dB in at least 30 % of the echo below 9 km | | the same |

"More than 5 hours" and "at least 6 hours" are the same for hourly data. The CCS durations are not: "more than 6" needs 7 hourly times.

**The two conditions of an IDC are tested separately**, as in the IDL code: the hour has a convective feature under the CCS and a PF under the same CCS, but they need not overlap. A PF with only stratiform rain and a convective pixel with weak rain (up to 1 mm/h) elsewhere under the CCS pass. In the 2021 MRMS data 4.4 % of the IDC have no convective pixel in any of their 10 largest PFs at any hour (2.4 % in GridRad v3.1, 2010). To leave them out, keep the IDC with `pf_ccarea` > 0 at some hour.

Hours without data count as a gap: 5 hours, a missing hour and 1 more hour are not 6 consecutive hours. Runs before December 2026 counted them as consecutive, and also counted 5 + 1 separate hours as "more than 5".

## Input data

All the variables must be on one common grid, one time per file. They can come in one file or in several.

| Variable | Config key | Units, dimensions | In the example (MRMS, 2021) |
|---|---|---|---|
| Brightness temperature | `tb_varname` | K, `[time, lat, lon]` | NCEP/CPC MergedIR |
| Radar reflectivity | `reflectivity_varname` | dBZ, `[time, z, lat, lon]` | MRMS 3D mosaic, 33 levels |
| Height of the levels | `z_coordname` | km above sea level (`input_convert` if it is in m) | `heightAboveSea` |
| Precipitation | `pcp_varname` | mm/h, `[time, lat, lon]` | Stage IV |
| Melting level | `meltlevel_varname` | km above sea level, `[time, lat, lon]` | ERA5; a missing pixel becomes -2 km ([why](#missing-melting-level)) |
| Longitude, latitude | `x_coordname`, `y_coordname` | degrees, 1D or 2D | 0.0364 degree MergedIR grid |

<a id="missing-melting-level"></a>**Missing melting level.** In the ERA5 files the melting level is missing where the whole column is below freezing: nowhere in summer, on 22-48 % of the domain in February 2021. These pixels get -2 km (`sl3d_meltlevel_fill`), so all their echo is above the melting level. If a time has no melting level at all (a missing file), SL3D uses a climatology by month and latitude, and the log has a warning.

**One combined file per time** (`clouddata_path`, `databasename`, `time_format`):

```text
MRMS_MergedIR_20210702_060000.nc      Tb, Reflectivity3D, StageIV, MeltingLevelERA5, time, lat, lon, heightAboveSea
```

**Separate files**: the main file holds the Tb, the time and the coordinates. Every other set of files is one entry of `input_sources`:

```yaml
input_sources:
  stageiv:
    path: '/path/StageIV/'
    subdir_format: '%Y'                        # optional sub-folder, strftime pattern
    filename_format: 'ST4.%Y%m%d%H_4km.nc'     # strftime pattern of the file name
    variables: ['PCP_acc1h']
    rename: {PCP_acc1h: StageIV}               # the name in the config (pcp_varname)
```

| Key | Use |
|---|---|
| `clouddata_subdir_format` | Sub-folder of `clouddata_path`, e.g. `'%Y'` |
| `input_convert` | Factor for a variable or coordinate, e.g. `{heightAboveSea: 0.001}` |
| `input_fill_missing` | `True`: a variable other than the Tb and the reflectivity that a file lacks is missing at that time. Every case is logged and recorded in the attribute `missing_sources`. A name that is in none of the files stops the run |
| `pass_varname` | Other 2D variables to copy to the pixel-level files: `{input name: output name}` |

**No echo is not missing coverage.** A radar file can have a flag for "observed, no echo" (-99 in the combined MRMS files, -9999 in the separate MRMS and GridRad files) and another for "not observed" (NaN). List the no-echo flags in `reflectivity_noecho_values`. The flag may be -9999, as in the regridded GridRad files. If you regrid the reflectivity yourself, do it in linear units with no echo as zero, and not in dBZ with the flag as a number ([why](#no-echo--99-dbz-in-sl3d)).

In the 5 x 5 mean that finds the PFs, no echo counts as 0 dBZ and pixels that are not observed are left out. Runs before December 2026 left out both, which made the PFs too large at their edges: by 10 % in one hour of GridRad v3.1 (2 July 2010, 06 UTC), by 0.5 % in one of MRMS (2 July 2021, 06 UTC).

## Config parameters

[config_mcs_idc_mrms_example.yml](../config/config_mcs_idc_mrms_example.yml) has them all, with comments. The ones to think about for a new data set:

### Switches

| Key | Example | Meaning |
|---|---|---|
| `feature_type` | `tb_pf_radar3d` | Tb, precipitation and 3D radar |
| `stats_format` | `rows` | Required: the steps write row tables. The dense file of the final statistics is made from them at the end (`run_dense_netcdf`) |
| `run_dense_netcdf` | `True` | The dense netCDF file of the final statistics, `mcs_tracks_final_<dates>.nc`, next to the row tables |
| `run_monthly_stats` | `True` | The [monthly maps](#monthly-maps), after the dense file |
| `track_idc` | `True` | Keep the tracks that are not an MCS as IDC |
| `robustmcs_definition` | `radar` | Radar test of the MCS |
| `area_method` | `latlon` | True area of every pixel. `fixed`: `pixel_radius`² |
| `remove_shorttracks`, `duration_range` | `0`, `[1, ...]` | Keep the short tracks; 70 % of the IDC last one hour |

### Clouds and linking

| Key | Example | Meaning |
|---|---|---|
| `cloudtb_core`, `cloudtb_cold` | 225, 241 | Tb of the cold core and of the edge of the CCS [K] |
| `area_thresh`, `mincoldcorepix` | 64, 4 | Smallest CCS [km²], smallest core [pixels] |
| `medfiltsize` | 5 | Window that fills missing Tb ([how it works](tbpf_mcs_workflow.md#missing-tb-pixels)) |
| `miss_thresh` | 0.5 | An hour with more missing Tb is skipped |
| `linkpf`, `linkpf_varname`, `pf_dbz_thresh`, `pf_link_area_thresh` | 1, `reflectivity_comp`, 28, 400 | Join CCSs that share a PF of at least 400 km². `reflectivity_lowlevel` uses the 2-km level, as Li et al. (2021) do |
| `othresh`, `timegap` | 0.5, 3.1 | Overlap fraction; longest gap between two linked times [h] |

### MCS

| Key | Example | Meaning |
|---|---|---|
| `mcs_tb_area_thresh`, `mcs_tb_duration_thresh` | 60000, 6 | CCS area [km²], and for at least this long [h] |
| `mcs_pf_majoraxis_thresh`, `mcs_pf_durationthresh` | 100, 6 | PF major axis [km] with convective 45-dBZ echo, for **at least** this long [h]. Configs from before December 2026 have 5, which meant "more than 5": change it to 6 |
| `mcs_tb_merge_duration`, `mcs_tb_split_duration` | 6, 6 | Tracks shorter than this [h] that merge into / split from an MCS are folded into it, if they live completely within it |
| `mcs_lifecycle_thresh`, `mcs_lifecycle_line_thresh` | 0, 100 | [Lifecycle stages](#lifecycle-stages): the MCS that live at least this long [h] are staged (0: all); a convective line is a convective core at least this long [km] |
| `mcs_lifecycle_gap_hour`, `mcs_lifecycle_smooth_hour`, `mcs_lifecycle_sf_stat` | 1, 0.5, median | Longer interruptions end a mature stage [h]; running median of the inputs [h] (hourly: no smoothing); the stratiform floor of the mature stage |

### IDC

| Key | Example | Meaning |
|---|---|---|
| `idc_tb_area_thresh`, `idc_tb_duration_thresh` | 0, 1 | CCS area must be larger [km²], for at least this long [h] |
| `idc_core_area_thresh`, `idc_pf_area_thresh` | 0, 0 | Area of the largest convective feature and PF must be larger [km²]; 0 means one pixel on any grid |
| `idc_pf_durationthresh` | 1 | Hours with a convective feature and a PF at the same time |
| `mcs_pf_majoraxis_for_lifetime`, `idc_pf_majoraxis_for_lifetime` | 20, 0 | Smallest PF [km] of the hours counted in `pf_lifetime`, for MCS and IDC. 0: a PF of any size |
| `idc_tb_merge_duration`, `idc_tb_split_duration` | 6, 6 | The same for tracks that merge into / split from an IDC; null: no folding |

### SL3D

The thresholds of the classification, with their defaults, are in `sl3d_params` of [sl3d_func.py](../pyflextrkr/sl3d_func.py), and every one can be set in the config.

| Key | Example | Meaning |
|---|---|---|
| `reflectivity_noecho_values` | `[-99.]` | Flags of "no echo"; they are no reflectivity in the classification (see `sl3d_noecho_fill`) |
| `sl3d_min_reflectivity` | 0 | Weaker echo [dBZ] is left out of the classification only. MRMS reports echo far below 0 dBZ, which gives many weak "convective" pixels. On 1-3 July 2021 the value 0 halves the convective pixels (63 % of them have rain > 1 mm/h instead of 32 %), lowers the convective share of the rain from 30.9 to 29.5 %, and changes no MCS |
| `sl3d_noecho_fill` | 0 | Value [dBZ] of the pixels that the radar observes without echo, in the background of the peakedness test only. They are no echo in every other test, and pixels that are not observed stay missing. null: they are left out of the background |
| `background_Box`, `sl3d_window` | 12, `local` | Half width of the background box [km]; the box in pixels follows the local grid spacing |
| `sl3d_heights` | 1-19 km | Levels to use. They can be uneven: fractions of the column are weighted by the layer thickness |
| `dbz_lowlevel_asl`, `dbz_lowlevel_fill_height` | 2, 3 | Level of `reflectivity_lowlevel` [km]; where the terrain hides it, the next level up to 3 km |

Two defaults differ from earlier PyFLEXTRKR versions and affect other configs with 3D radar: the background is the median of the valid pixels (`sl3d_background_method: nanmedian`; the earlier `scipy` filter is undefined with missing data), and the box follows the local grid spacing. `scipy` and `uniform` give the earlier behavior.

## Many months: a campaign

`config/generate_tbpf_mcstracking_scripts.py` writes and submits the jobs, as for the [Tb+PF workflow](tbpf_campaign_quickstart.md), with the template `config/config_mcs_idc_mrms_template.yml`. For this workflow we recommend `--layout single`: every year is **one job of all the steps on one node**. The generator's default is `--layout split` (below), which is much faster for the global Tb+PF tracking:

```bash
python config/generate_tbpf_mcstracking_scripts.py -s 2021-01 -e 2025-12 -c config/config_mcs_idc_mrms_template.yml \
    -o /path/campaign_2021_2025 --input-dir /path/MergedIR_MRMS_combined --root-path /path/tracking \
    --account ACCOUNT --layout single --stats-time 03:00:00 --submit
```

- **`--layout single`, one job per year** (`--chunk-months 12`, the default): all the steps from `idfeature` to the dense netCDF file and the monthly maps, in the job `all<YYYY01>_<YYYY12>`. A year of MRMS takes 69-88 minutes and 1.2-1.5 node-hours; the years are independent and run at the same time. This is the recommended layout ([performance](#performance)).
- **`--layout split`** (the default of the generator): one track job for each month (`idfeature`, `tracksingle`, `gettracks`), all at the same time, then one statistics job, which starts only after all the track jobs have finished without an error. It stitches the months, so that a storm that crosses the end of a month stays one track, and runs the other steps. It is 2.5 times faster, but costs 40 % more node-hours and has 13 jobs that wait in the queue (`--track-time 00:45:00 --stats-time 01:30:00 --stats-nodes 2` for a year).
- **The dense netCDF file and the monthly maps** are the last steps of the job (of the statistics job with `--layout split`). `run_dense_netcdf: False` or `run_monthly_stats: False` in the template leaves them out.

Without `--submit` the files are only written. The template has the same parameters as the example config.

**Where the files go.** You choose both folders:

| Option | Folder | Files |
|---|---|---|
| `-o` (`--output-dir`) | Configs and job scripts | `<template name>_all202101_202112.yml`, `slurm_all202101_202112.sh`, `jobs.json`, and the job logs in `logs/` |
| `--root-path` | Tracking output | `tracking/`, `stats/`, `mcstracking/` |

To submit a script yourself, run `sbatch` in the `-o` folder: the path of the log (`logs/`) is relative.

### One job per year, three radar data sets

[generate_mcs_idc_year_jobs.py](../workflows/mcs_idc_conus/generate_mcs_idc_year_jobs.py) writes the config and the job of every year, from the example config and the separate input files of the US MCS-IDC data set. All the steps of a year run in one job, on one node or with `--nodes 2` on two. The whole production of 2002-2026 (tracking, MRMS regridding, copies on CFS and HPSS, animations) is in [workflows/mcs_idc_conus](../workflows/mcs_idc_conus/README.md).

| `--sources` | Radar data | Months | Coverage |
|---|---|---|---|
| `gridrad_v3` | GridRad v3.1, 2002-2017 | All | East of 115° W |
| `gridrad_v4` | GridRad v4, 2008-2021 | April-August | CONUS |
| `mrms` | MRMS, from 2021 | All | CONUS, larger than GridRad |

```bash
# MRMS, 2021-2026 (add --submit to submit)
python workflows/mcs_idc_conus/generate_mcs_idc_year_jobs.py --sources mrms --years 2021-2026 --root /path/to/output --account <account>

# GridRad v3.1, 2002-2017, and GridRad v4, 2008-2021, with the folder of the input data
python workflows/mcs_idc_conus/generate_mcs_idc_year_jobs.py --sources gridrad_v3 --years 2002-2017 --root /path/to/output --account <account> \
    --input-dir /path/to/MCS_IDC_sourcedata
python workflows/mcs_idc_conus/generate_mcs_idc_year_jobs.py --sources gridrad_v4 --years 2008-2021 --root /path/to/output --account <account> \
    --input-dir /path/to/MCS_IDC_sourcedata
```

**Where the files go.** Everything is under `--root`:

```text
<root>/config/config_gridrad_v3_2010.yml      config of the year
<root>/jobs/job_gridrad_v3_2010.sh            job script (with --submit also submitted.txt, the job IDs)
<root>/log/gridrad_v3_2010_<job ID>.log       log of the job
<root>/gridrad_v3/2010/                       tracking output: tracking/, stats/, mcstracking/
```

**Input in separate folders.** The campaign example above reads one combined file per hour (Tb, radar, rain, melting level: `MRMS_MergedIR_*.nc`). There are no such files for GridRad: every variable has its own folder. This script always works with separate folders, for MRMS too. `--input-dir` is their parent folder, and `--sources` chooses the radar folder:

```text
<input-dir>/Merged_IR/2010/eus_merg_2010070100_4km-pixel.nc4                    Tb (the main file)
<input-dir>/Gridradv3.1/201007/nexrad_3d_v3_1_20100701T000000Z.nc               --sources gridrad_v3
<input-dir>/Gridradv4.2/201007/nexrad_3d_v4_2_20100701T000000Z.nc               --sources gridrad_v4
<input-dir>/MRMS_radar/202107/MRMS_3d_20210701T000000Z.nc                       --sources mrms
<input-dir>/StageIV/2010/ST4.2010070100_4km.nc                                  Precipitation
<input-dir>/Meltinglevel/201007/erai0c_20100701T000000Z.nc                      Melting level
```

The script writes these folders into the config, for GridRad v3.1:

```yaml
clouddata_path: '/path/to/MCS_IDC_sourcedata/Merged_IR/'
databasename: 'eus_merg_'
reflectivity_varname: 'Reflectivity'
z_dimname: 'height'
z_coordname: 'height'
reflectivity_noecho_values: [-9999.]
input_sources:
  radar:
    path: /path/to/MCS_IDC_sourcedata/Gridradv3.1/
    subdir_format: '%Y%m'
    filename_format: nexrad_3d_v3_1_%Y%m%dT%H%M%SZ.nc
    variables: [Reflectivity]
  stageiv:
    path: /path/to/MCS_IDC_sourcedata/StageIV/
    subdir_format: '%Y'
    filename_format: ST4.%Y%m%d%H_4km.nc
    variables: [PCP_acc1h]
    rename: {PCP_acc1h: StageIV}
  meltinglevel:
    path: /path/to/MCS_IDC_sourcedata/Meltinglevel/
    subdir_format: '%Y%m'
    filename_format: erai0c_%Y%m%dT%H%M%SZ.nc
    variables: [ERAI_0C]
    rename: {ERAI_0C: MeltingLevelERA5}
```

If a folder is somewhere else, change its `path` in the config before you submit the job. The 2021-2026 production did this for MRMS: its radar files were regridded in linear units ([why](#no-echo--99-dbz-in-sl3d)), and `<input-dir>/MRMS_radar/` has the files averaged in dBZ. For another folder or file name of a radar data set, change `SOURCES` at the top of the script.

- The output is in `<root>/<source>/<year>/`. An hour without a radar file is missing data: the clouds are tracked, but have no PF.
- A year ends at 23:00 on its last day. Tracks that cross the new year are cut there.
- Outside the radar coverage there is no MCS or IDC, because both need the radar echo.
- An hour with more missing Tb than `miss_thresh` (50 % of the domain, the same for all the years) is skipped. Tracks continue across up to 2 skipped hours (`timegap`). The limit keeps the hours that only lack the Tb of the eastern US (31-33 % of the domain, about 140 hours in 2004 and in 2008), but the tracks in the missing part are cut at that hour. With `--miss-thresh 0.2` these hours are skipped for the whole domain.

## Output

| File | Content |
|---|---|
| `stats/mcs_tracks_final_<dates>.rows` | Statistics of all tracks, one row per track and hour ([how to read them](rowstats_pandas.md)) |
| `stats/mcs_tracks_final_<dates>.nc` | The same statistics as a dense netCDF file (`[tracks, times]`, as in the other PyFLEXTRKR workflows), written from the row tables at the end of the run (`run_dense_netcdf`). A full year: 52,000-96,000 tracks, 0.5-0.9 GB, 4-8 minutes on one core (2002-2026 production; GridRad v4, April-August only: 39,000-68,000 tracks, 0.4-0.7 GB) |
| `mcstracking/<dates>/mcstrack_YYYYMMDD_HHMMSS.nc` | Pixel-level maps: track numbers of the CCS and the PF, `track_type`, `mcs_number`, and the input fields |
| `stats/monthly/mcs_statsmap_YYYYMM.nc` | Monthly maps |

| Track variable | Meaning |
|---|---|
| `track_type` | 1 MCS, 2 IDC |
| `idc_source` | 0 MCS; 1 IDC from its Tb; 2 large and long-lived in Tb, but it fails the radar test of the MCS. Leave out 2 to keep only small or short storms |
| `lifecycle_stage`, `lifecycle_cycle` (per hour) and `lifecycle_*` (per track) | Lifecycle stages of the MCS, fill for IDC ([Lifecycle stages](#lifecycle-stages)) |
| `total_rainvolume`, `total_heavyrainvolume`, `conv_rainvolume`, `strat_rainvolume` and `pf_rainvolume`, `pf_heavyrainvolume`, `pf_ccrainvolume`, `pf_sfrainvolume` (per hour) | Rain volume [m³/h]: rain rate times pixel area, for the cold cloud shield and for every PF. The older `total_rain`, `conv_rain`, `pf_accumrain`, `pf_ccrainamount`, ... are sums of the rain rates of the pixels [mm/h] without their area, which is 10.5 to 14.8 km² over CONUS |
| `mcs_number` | The sequential number of the MCS tracks of the file: 1, 2, 3, ... in the order of the tracks, 0 for IDC. The same as in the radar MCS tracking. The pixel-level files have it as a map on the mask of every MCS (`mapfeature_mcs_number_varname`) |

### Monthly maps

`run_monthly_stats: True` (on in the example config and the template) makes maps with `mcs_` and `idc_` versions of every variable. `monthly_stats_level` chooses how many:

| `monthly_stats_level` | Maps | One month (July 2021), 100 workers |
|---|---|---|
| `basic` | Rain amount and hours with rain (also for all rain), hours with a CCS and with a PF, number of tracks (CCS and PF) | 11 s |
| `all` (default) | The same, and convective and stratiform rain, Tb, lifetime (mean, percentiles), initiation, speed, mean CCS and PF statistics | 20-22 s |

- **Number of tracks** (`number_ccs`, `number_pf`): a track counts once at a pixel, however long it stays. The PF is the rain above `pcp_thresh` under the CCS.
- **Speed**: the mean over the hours that have a speed (`speed_count`).
- **Statistics of the cloud shield** (`ccs_area`, `total_volrain`, `total_heavyvolrain`, `rainrate_heavyrain`) are on all pixels of the CCS, those of the PF and the speed on the pixels of the PF. Before December 2026 the three rain statistics of the CCS were on the PF pixels.
- **Months**: a track that lives in two months counts in both.

## Lifecycle stages

The robust step stages every MCS hour by hour, with the rules of [Feng et al. (2019)](https://doi.org/10.1175/JCLI-D-19-0137.1) and the same code as the radar MCS tracking (`pyflextrkr/mcs_lifecycle.py`, single method). IDC are not staged.

| Stage | Value | Rule |
|---|---|---|
| Cloud only | 1 | A cold cloud shield without convection (no convective area in its PFs) |
| Unorganized | 2 | Convection, but no convective line |
| Genesis | 3 | The first hour with a convective line: a convective core at least `mcs_lifecycle_line_thresh` (100 km) long. Once per track |
| Mature | 4 | A convective line and a stratiform area at least the median of the track (`mcs_lifecycle_sf_stat`), from the first to the last such hour. Interruptions up to `mcs_lifecycle_gap_hour` (1 h) are bridged |
| Decay | 5 | After a mature stage |
| Redeveloping | 6 | A convective line again after genesis, before a (new) mature stage |

**Inputs** (from the PF statistics, which include the merging and splitting clouds that are folded into the MCS):

- Convective line: `pf_coremajoraxis__0`, the major axis of the largest convective core of the cloud shield.
- Convective area: the sum of `pf_ccarea` over the PFs.
- Stratiform area: the sum of `pf_sfarea` over the PFs.

**Variables.** Per hour: `lifecycle_stage`, and `lifecycle_cycle`: 0 before genesis, 1 from genesis, and 1 more at the start of every later mature stage. Per track:

- `lifecycle_index`: the first hour of each stage.
- `lifecycle_ncycles` and `lifecycle_nmature`: the number of mature stages.
- `lifecycle_complete_flag`: genesis, mature and decay, in this order.
- `lifecycle_upscale_flag`: upscale growth, bits 1 to 16, as in the radar MCS tracking. 15 means it starts unorganized, has genesis and a mature stage, and the mature stage starts at least 1 h after the start.
- `lifecycle_time_to_genesis_hr`, `lifecycle_time_to_mature_hr`, `lifecycle_time_to_redeveloping_hr`.

The attributes of the variables and the global attributes (`mcs_lifecycle_*`) give the rules and the settings.

**2002-2026 production (36 runs, 12,885 MCS):**

- All MCS are staged; 90.1 % have a complete lifecycle.
- 75.7 % grow upscale (`lifecycle_upscale_flag & 15 == 15`).
- Mature stages per MCS: one 87.2 %, none 7.8 %, two or more 5.0 %.

**Things to know:**

- An MCS whose largest convective core never reaches 100 km has no genesis and no mature stage (2.4 %). It is still an MCS by the radar test of the cloud shield. Another 5.3 % have genesis but no mature stage: the stratiform area is below the median of the track in every hour with a convective line.
- An hour without convective area is stage 1 before genesis, and between genesis and the first mature stage. Within a mature stage it is mature, and after it decay.
- The convective and stratiform areas are the sums over the largest `nmaxpf` (10) PFs. About 70 % of the MCS hours have more PFs, and the area of the smaller ones is left out.
- Mature hours before and after more missing hours than `mcs_lifecycle_gap_hour` are two mature stages (from December 2026).
- With hourly data there is no smoothing (`mcs_lifecycle_smooth_hour: 0.5` is one sample).

**Example: MCS 112, GridRad v3, 14-16 May 2008.** It starts unorganized; genesis after 4 h, when the largest core reaches 100 km; mature after 9 h, when the stratiform area also reaches the median of the track; decay after 23 h.

![Lifecycle stages of an MCS: reflectivity snapshots and the time series of the staging inputs](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/tbradar_mcs_idc_lifecycle_example_mcs112_trajectory.png)

The panels:

- (a) Composite reflectivity of the MCS at 8 equal time steps (every 4 h), only inside its cloud mask, with its convective radar features (SL3D convective updraft and convection) outlined. The path is the smooth [trajectory](trajectory.md) of the cold cloud shield (`--track_center ccs`; without it, the centers of the cloud shield), with dots colored by stage. The snapshots fade by stage (`--fade stage`): the mature hours are opaque and drawn on top (12, 16 and 20 h), genesis is at 35 % opacity (4 and 8 h), decay at 30 % (24 and 28 h) and unorganized at 15 % (0 h). The faint echo in the southwest is the young, unorganized MCS; the faint echo in the northeast is its decay.
- (b) Stratiform and convective areas, with the stratiform floor of the mature stage.
- (c) The major axis of the largest convective core and of the largest PF, with the 100 km line.
- (d) Echo-top heights of the convection.
- (e) The cold cloud shield area, with and without the folded merging and splitting clouds.

The shading gives the stage, and the pink bar the hours that pass the radar test of an MCS. Circles mark major merges and crosses major splits: the change of the total area is in the top 5 % of the track, and the area of the merging or splitting clouds rises by at least 10,000 km². This example has none.

**A catalog** of random MCS (ideal, multiple mature stages, long-lived, short-lived):

```bash
python visualization/select_tbradar_mcs_lifecycle_tracks.py --configs "config_*.yml" --ntracks 5 --out selection.csv
python visualization/plot_tbradar_mcs_lifecycle.py --selection selection.csv --outdir catalog --workers 16
python visualization/plot_tbradar_mcs_lifecycle.py --config config.yml --mcs 112 --fade stage --dbz-min 0 --track_center ccs    # one MCS, by mcs_number (or --tracks); the example above
```

`--fade` sets how the reflectivity snapshots of panel (a) fade, so that some hours stand out:

| `--fade` | Opacity of a snapshot |
|---|---|
| `peak` (default) | A Gaussian in time around the hour of the largest convective area (standard deviation 30 % of the lifetime), from 0.35 to 0.95 |
| `mature` | A Gaussian around the middle of the mature stage (standard deviation half its length), from 0.08 to 1 |
| `plateau` | 1 through the mature stage; outside it a Gaussian fall-off from its nearest end (standard deviation 12 % of the lifetime), down to 0.08 |
| `stage` | Fixed by stage: mature 1, genesis and redeveloping 0.35, decay 0.3, unorganized 0.15, cloud only 0.1 |

The most opaque snapshots are drawn on top. An MCS without a mature stage fades as with `peak`. `--dbz-min` is the lowest reflectivity drawn (default 10 dBZ).

Ideal: a complete lifecycle with each stage once (cloud only and unorganized at most once, then genesis, mature and decay). Long and short: the top 10 % and bottom 25 % of the lifetimes. The 20 tracks of 2002-2026 took 42 s with 4 workers.

## Differences from the IDL version

> **The PyFLEXTRKR numbers in this section are not from the current version.** Except for the row on no echo, they are from an earlier run of 2021, which differs in four ways:
>
> - no `sl3d_noecho_fill`;
> - no folding into IDC;
> - the older folding rule (direct links to an MCS, hours outside its life not used);
> - an error in the cloud identification, fixed since then: in hours without any smoothed cold core (3-4 % of the hours), the pixels below 225 K were left out of the clouds.
>
> The 2002-2026 production (MRMS averaged in linear Z) has 424 MCS and 89,443 IDC in 2021, with 3.8 % more MCS rain and 3.3 % more IDC rain than IDL. The effects in the table were not computed again.

All numbers are for 2021 with the same input, unless noted. The two agree closely: 443 MCS against 472, the same total rain, 6 % more MCS rain and 2 % less IDC rain.

| Topic | IDL | PyFLEXTRKR | Why PyFLEXTRKR does it differently | Effect |
|---|---|---|---|---|
| Pixel area | 16 km² everywhere | True area, 10.5-14.8 km² | A pixel at 48N covers 26 % less than one at 25N | Smaller areas: the median largest CCS of an MCS is 243,000 against 275,000 km² |
| CCS duration of an MCS | More than 6 h (7 hourly times) | At least 6 h | Consistent with the other PyFLEXTRKR workflows. 7 gives the rule of Li et al. (2021) | 32 of the 54 MCS that only PyFLEXTRKR has |
| No echo (-99) in SL3D | A reflectivity of -99 dBZ | No echo; 0 dBZ (the radar sensitivity) in the background of the peakedness test | [See below](#no-echo--99-dbz-in-sl3d) | 1.7 times as many convective pixels in IDL (1-10 July), 3.4 times in January (sample hours), more IDC, mostly in the cold season |
| Echo below 0 dBZ | Used | Left out of the classification | Such echo is cloud, not convection | Fewer convective pixels without rain |
| PF size | The rain area is widened by 1 pixel on every side before labeling ([where](#rules-in-the-idl-code)) | Not widened | The PF size then is the size of the rain area itself | Longer PFs in IDL: median largest major axis of an MCS 680 against 564 km |
| Reflectivity that joins CCSs | 2 km; 3 km where 2 km is not observed | Composite (config) | As in the other PyFLEXTRKR radar configs; the 2-km level is below the terrain or the beam in the West | Small: on 1-3 July, 2 km gives 14 instead of 13 MCS and 2.6 % more IDC |
| Short tracks that merge or split | The hours in common are folded into MCS and IDC, the rest stays a track | Folded into MCS and IDC only if completely within them ([rule](#merging-and-splitting-tracks)) | The same rule as the radar MCS tracking; a track is never cut in two | Without folding into IDC there are 14 % more IDC; MCS hardly change ([test](#test-with-the-idl-settings)) |
| Links between two hours | Overlap of the pixels below 225 K, or of those below 241 K | Overlap of all the pixels of the cloud, with the warmer pixels that a PF added | One rule for all the pixels of a cloud | About 1.5 % more links in PyFLEXTRKR (test week) |
| Smallest IDC | 2 pixels of convection ([why](#rules-in-the-idl-code)) | 1 pixel | Decided for this workflow: the same on any grid | Part of the difference in the number of IDC |
| Movement speed | Shift of the center of the CCS | Shift of the radar echo, by cross-correlation | The center jumps when clouds merge or split | MCS mean 22 m/s against 13 m/s. With the IDL formula PyFLEXTRKR gives the same speed as IDL |
| Speed of small storms | Every track of 2 hours or more | Not for echo below 20 pixels | The correlation is not reliable for a few pixels | 8 % of the IDC have a speed, 30 % in IDL |
| Missing Tb | Mean of the valid pixels in 3 x 3 pixels, once | Median of the valid pixels in 5 x 5 pixels | [How it works](tbpf_mcs_workflow.md#missing-tb-pixels). The larger window closes larger gaps | Mean difference of the filled Tb 1.7 K |
| PF count of the monthly maps | Rain > 0 mm/h | Rain > 1 mm/h (`pcp_thresh`) | The same PF in all the outputs | IDC counts half of those of IDL. With rain > 1 mm/h for both, they agree within 5 % (MCS) and 3 % (IDC) |

Maps and animations: [`plot_mcs-idc_tracks.py`](visualization/mcs_maps.md#mcs-and-isolated-deep-convection-mcs-idc-runs) for the PyFLEXTRKR data, [visualization/idl](visualization/idl_flextrkr_mcsidc_maps.md) for the IDL data; `stack_mcsidc_animations.py` in that folder stacks the frames of both.

## Test with the IDL settings

Do the settings explain the differences, or does the Python code do something else? The year 2021 was run again with every setting and rule as in the IDL code. It was run twice: with short tracks folded into MCS only, as PyFLEXTRKR did at that time, and folded into MCS and IDC, as IDL does. "Normal settings" is the earlier run described [above](#differences-from-the-idl-version). The two runs with the IDL settings do not have its error in the cloud identification.

| 2021 | IDL | Normal settings | IDL settings | IDL settings and IDL folding |
|---|---|---|---|---|
| Number of MCS | 472 | 443 | 472 | 471 |
| Number of IDC | 101,048 | 88,660 | 115,213 | 100,727 |
| MCS rain [km³] | 2,282 | 2,419 (+6.0 %) | 2,279 (-0.1 %) | 2,277 (-0.2 %) |
| IDC rain [km³] | 1,994 | 1,956 (-1.9 %) | 1,987 (-0.3 %) | 1,998 (+0.2 %) |
| MCS: median of the largest CCS [km²] | 275,200 | 243,292 | 275,200 | 274,528 |
| MCS: median of the largest PF [km²] | 67,368 | 49,578 | 66,840 | 65,552 |
| MCS: median of the largest core length [km] | 247 | 209 | 247 | 247 |
| IDC: median of the largest PF [km²] | 256 | 135 | 256 | 256 |
| IDL MCS that are also an MCS in PyFLEXTRKR | - | 403 | 470 | 469 |
| IDL track clouds with exactly the same pixels | - | 20.6 % | 76.3 % | 93.7 % |
| Monthly rain maps, mean correlation (MCS / IDC) | - | 0.95 / 0.92 | 0.999 / 0.997 | 0.999 / 0.997 |

**The settings explain the differences.** With the IDL settings and folding, the numbers of tracks and the rain agree within 0.3 %. The way that merging and splitting tracks are folded has almost no effect on the MCS, but it changes the number of IDC by 14 %. With the speed formula of IDL, the mean MCS speed is 23.1 m/s in both.

What remains: 444 of the 472 IDL MCS have the same first and last hour. About 2 % of the SL3D pixels differ, mostly at the edge of the radar coverage where IDL classifies columns without real echo. The effect of each setting on its own was not tested.

The test ran on a copy of the code with the rules below. They are not options of PyFLEXTRKR.

### Rules in the IDL code

These rules are not in the papers, and the result depends on them. All of them were checked against the IDL files of 2021.

| Step | Rule in IDL | Where |
|---|---|---|
| Missing Tb | Mean of the valid pixels in 3 x 3 pixels, once, not at the edge of the domain | `idclouds_core_sat.pro` |
| Cold cores | Tb smoothed over 11 x 11 pixels (`smooth(t108, 10)` uses the next odd width). PyFLEXTRKR with 10 gives half weight to the outer pixels | `subroutine_futyan_idclouds_v4.pro` |
| Growing the cores | All the cores grow by one ring at a time, the largest first | the same |
| Reflectivity that joins CCSs | 2 km, or 3 km where 2 km is not observed. No echo is **-9999** in the 5 x 5 mean, so one such pixel in the box removes the PF there. PyFLEXTRKR uses 0 dBZ for no echo. Corners connect pixels (8 neighbors) | `idclouds_core_sat.pro` |
| Pixels that a PF adds to a CCS | Only those below 261 K. PyFLEXTRKR adds them at any Tb | the same |
| Links between two hours | More than 50 % overlap of the pixels below 225 K, **or** of those below 241 K. PyFLEXTRKR uses all the pixels of the cloud | `tracksingle_core.pro` |
| **PF size** | The mask (convective or precipitating stratiform, rain > 1 mm/h) is **widened by 3 x 3 pixels** "to remove missing pixels and connect nearby PFs", then labeled with 8 neighbors | `match_sat_gridrad_tracks_optimization_fullback_update.pro`, lines 337 and 694 |
| PF area | Pixels of the widened PF with convective or precipitating stratiform echo, also with rain below 1 mm/h | the same |
| Length of a convective feature | The pixel size should enter as 1/12, but `1/12` is an integer division and gives 0. One pixel has length 0, so an IDC needs **2 pixels** of convection | `aspect_ratio.pro`, lines 98-99 |
| Folding into IDC | Tracks of 6 hours or more take the shorter ones that merge or split, then those of 5 hours, 4 hours, and so on. Hours outside the life of the longer track stay a track | `identify_convection_sat_cloudtracks_combination.pro` |

## Discrepancies and errors in the IDL version

Found while porting, by comparing the IDL code, its 2021 output and the papers.

### CCS duration: consistent with the paper

Li et al. (2021) ask for a CCS above 60,000 km² "for more than 6 continuous hours", and the IDL code does that: the duration must be larger than 6, so a storm needs 7 hourly times. This is not an error. PyFLEXTRKR uses at least 6 hours, so it accepts storms that miss the paper's rule by one hour. Set `mcs_tb_duration_thresh: 7` to follow the paper.

### No echo (-99 dBZ) in SL3D

**What the paper does.** For GridRad, Li et al. (2021, section 2.1.2) regrid the reflectivity in linear units with no echo as zero, and set no echo to missing (NaN) before SL3D.

**What the IDL MRMS version does.** The value -99 stays in the data as a number. With -99 as a value, the PyFLEXTRKR code marks 97 % of the convective pixels of the IDL output on 1-3 July 2021; with no echo left out, 30 %. The IDL source of SL3D was not available, so this is inferred from its output. In the [test with all the IDL settings](#test-with-the-idl-settings), the two classes of convection and the precipitating stratiform agree at 98 % of the pixels (4 hours).

**What PyFLEXTRKR does.** The input has a flag for "observed, no echo" (-99 in the combined MRMS files; -9999 in the separate MRMS and GridRad files) and a missing value for "not observed" (NaN). In the SL3D classification:

- No echo, and echo weaker than `sl3d_min_reflectivity` (0 dBZ), is no echo: no class, no echo depth, no echo top.
- In the background of the peakedness test only, these pixels are 0 dBZ (`sl3d_noecho_fill: 0`): the radar sensitivity, as in the Steiner code of PyFLEXTRKR.
- Pixels that the radar does not observe stay missing and are left out of the background.

**Why it matters.** The peakedness test compares the reflectivity Z of a pixel with a *background*: the median (in dBZ) of the 7 x 7 pixels within 12 km at the same height. A pixel stands out if Z - background is larger than the threshold of 4 to 10 dB, which is smaller for stronger echo. Near an echo edge, more than half of the 49 pixels have no echo, so their value sets the median.

A real column at an echo edge (28.0N 79.6W, 2 July 2021, 06 UTC, combined MRMS file) with 17 dBZ rain, which IDL calls convective. Of the 49 pixels of the box, 30 (1 km) and 27 (2 km) are -99, and 6 and 8 more are regridding mixtures below 0 dBZ:

| Height | Z | -99 pixels of 49 | Threshold | -99 as a value (IDL): background, excess | 0 dBZ fill (PyFLEXTRKR): background, excess | No echo left out (`sl3d_noecho_fill: null`): background, excess |
|---|---|---|---|---|---|---|
| 1 km | 16.9 dBZ | 30 | 9.2 | -99.0 dBZ, **+115.9** | 0.0 dBZ, **+16.9** | 30.6 dBZ, -13.7 |
| 2 km | 17.2 dBZ | 27 | 9.1 | -99.0 dBZ, **+116.2** | 0.0 dBZ, **+17.2** | 29.6 dBZ, -12.4 |

- **-99 as a value:** any echo next to no echo stands out by more than 100 dB. -99 also counts as echo depth in the 30 % rule.
- **0 dBZ fill:** the background is the radar sensitivity, so echo at an edge stands out if it is at least about 10 dB above it. This pixel is still convective. Weak edge echo (below about 10 dBZ) is not, and no echo never counts as echo depth.
- **No echo left out:** the background is the median of the echo of at least 0 dBZ next to the pixel, and the pixel is stratiform.

All three give a rim of convective pixels around the echo, of different width. Convective pixels of MRMS 2021 in sample hours (48 hours of 1-10 July, 50 hours of January; `sl3d_min_reflectivity: 0` in the first two rows):

| | July: convective pixels | Share with rain > 1 mm/h | Convective share of the rain | January: convective pixels |
|---|---|---|---|---|
| No echo left out (`sl3d_noecho_fill: null`) | 335,111 | 62 % | 25.8 % | 48,801 |
| 0 dBZ fill (`sl3d_noecho_fill: 0`, the default) | 931,486 (2.8 x) | 31 % | 31.8 % | 219,536 (4.5 x) |
| -99 as a value (`sl3d_noecho_as_value: True`) | 1,593,343 (4.8 x) | 20 % | 33.7 % | 757,101 (15.5 x) |
| IDL output | 1,564,880 (4.7 x) | 19 % | 32.8 % | 740,525 (15.2 x) |

The IDL output has 1.7 times the convective pixels of the default in July and 3.4 times in January. The extra pixels are mostly without rain, and they add IDC, because one convective pixel with rain is enough for an IDC. The rim of the default comes from the median in dBZ: the mean of the linear reflectivity, as in the Steiner code, would give 0.72 times the convective pixels of the run without the fill (July) and 0.45 times (January). The median was kept.

**The same problem in the regridded input.** The MRMS files were interpolated bilinearly **with -99 as a number in dBZ** (attribute `regrid_method` of the combined files). Next to an echo edge this gives mixtures such as -44 or -86 dBZ:

- Combined files: 15 % of the values other than -99 are below -35 dBZ in the hours that were tested.
- Separate MRMS files of the production runs (-99 replaced by -9999): the mixtures are still there, down to -98.9 dBZ. At 06 UTC on 2 July 2021, 11 % of the echo values are below -35 dBZ.
- GridRad (regridded in linear units, Li et al. 2021): echo below 0 dBZ is rare (0.05-0.06 % of the values in one hour of v3.1 and one of v4.2), and none is below -60 dBZ.

The reflectivity in the IDL output has the same kind of values. `sl3d_min_reflectivity: 0` makes them no echo (0 dBZ in the background), but real echo at the edge is still too weak. Regridding as in the paper (linear units, no echo = 0) avoids this. The 2021-2026 production does it with [regrid_mrms_linearz.py](../workflows/mcs_idc_conus/regrid_mrms_linearz.py); its README tells [where the regridding weights are and how to make them again](../workflows/mcs_idc_conus/README.md#mrms-regridding-input-and-weights).

### Life cycle stages

`define_robust_convection_tracks_update.pro` assigns the stages of the MCS that last 8 hours or more. The paper does not use them, so they can only be compared with Feng et al. (2019) and with the comments in the code.

**An indexing error makes the stages unusable.** Line 419 reads `ilength = length[i]`, where `i` counts the long MCS. It must be `length[trackid[i]]`, as for every other variable in the loop. Each MCS is therefore cut at the length of an unrelated track, often an IDC of one hour. In the 2021 file:

| | 470 MCS of 8 hours or more |
|---|---|
| Median length, true / used by the code | 19 h / 1 h |
| Stages that stop before the end of the track | 464 |
| No stage after the first hour | 383 |
| Stages that run past the end of the track | 6 |

This affects `lifecycle_stage`, `lifecycle_index` and `lifecycle_complete_flag`. The tracks, their types, the rain and the maps do not use them.

**Other problems in the same block**, which remain after that fix:

- The genesis time is the *second* hour with a convective line above 100 km (`idxconvline[1]`), not the first as in Feng et al. (2019).
- The mature stage starts at the *second* hour that meets its criteria (`idxsfarea[1:-1]`), and hours in between that do not meet them get no mature label.
- There is no termination stage. Feng et al. (2019) end the MCS when its largest PF falls below 20 km; the comments in the code list five stages, but the code assigns four, and the last one is "dissipate".

PyFLEXTRKR stages the MCS with the rules of the radar MCS tracking instead ([Lifecycle stages](#lifecycle-stages)): genesis is the first hour with a convective line, the mature stage runs from the first to the last hour that meets its criteria, and every MCS is staged, whatever its lifetime.

### PF count of the monthly maps

`MCS_PF_event_count` and `IDC_PF_event_count` count the pixels with any rain (`pcptracknumber0`, above 0 mm/h), not the PFs of the method (above 1 mm/h). Recomputing July 2021 from the pixel-level files shows this: with rain above 0 the counts are the same at 99.98 % of the pixels or more, with rain above 1 at 48 % (IDC) and 72 % (MCS).

### Smoothing of the reflectivity that joins clouds

Feng et al. (2019) smooth the 2-km reflectivity in linear units before the 28-dBZ test. The IDL code averages the dBZ values (`smooth(dbz, ...)`), and PyFLEXTRKR does the same, with values below 0 dBZ set to 0. The dBZ average is lower where the echo varies strongly, so fewer clouds are joined than with the published method. The effect has not been measured.

## Performance

**Run a year as one job.** One job needs one wait in the queue and no stitching of months, and costs fewer node-hours than a split campaign.

- **On one node** (`--layout single` of the [campaign generator](#many-months-a-campaign), or the [year jobs](#one-job-per-year-three-radar-data-sets)): the fewest node-hours. A year takes 1.1-1.5 hours; with the current code and the 120 MB radar files of MRMS it took 2 hours.
- **On two nodes** (`--nodes 2` of the year jobs, the 2002-2026 production): 1.8-1.9 times faster for 3-10 % more node-hours, with identical results. A year takes 38-47 minutes.
- **A split campaign** (`--layout split`, the default of the campaign generator) is the fastest in compute time (27 minutes), but it needs 13 jobs, and the time to the result is mostly the wait in the queue.

The clean test of the second node is one year with the same code and input on one and on two nodes (December 2026, one run each). All hourly files, track tables and monthly maps are identical:

| | 1 node | 2 nodes | Faster | Node-hours, 1 and 2 nodes |
|---|---|---|---|---|
| GridRad v3.1, 2010 | 74 min | 40 min | 1.8 times | 1.23, 1.35 (+10 %) |
| MRMS, 2021 (radar files averaged in dBZ) | 118 min | 61 min | 1.9 times | 1.97, 2.02 (+3 %) |

The figures and the table below compare more runs. Their code and input are not all the same (see the notes).

![Node-hours of each step, split campaign and one job per year on 1 and 2 nodes](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_mcs_idc_layouts_2nodes_compare_steps.png)

*Figure 1. Node-hours of each step: the 2021 campaign, the same year and input in one job, and the production years in one job each, on one node (blue) and on two (orange). Dots: the median year, whiskers: the range. Black factor: the node-hours of the campaign divided by those of the one job of the same input. Orange factor: how many times faster the step is on two nodes (GridRad v3.1). Right: the node-hours of a year; the light part is the dense netCDF file, a step that the other runs did not include.*

![A year in compute time, split campaign and one job per year on 1 and 2 nodes](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_mcs_idc_layouts_2nodes_compare_clock.png)

*Figure 2. A year in compute time, the jobs one after the other (the 12 track jobs of the campaign side by side), with the waits in the queue at the right. The production rows show their median year.*

All runs use the example config on Perlmutter CPU nodes (128 cores), with 100 Dask workers per node in the one-job runs. The jobs on two nodes are the final production.

| | Campaign, MRMS 2021 | 1 node, MRMS 2021 | 1 node, MRMS 2021-2025 | 1 node, GridRad v3.1, 13 years | 2 nodes, MRMS 2021-2025 | 2 nodes, GridRad v3.1, 16 years |
|---|---|---|---|---|---|---|
| Input | Combined files | Combined files | Separate files, radar averaged in dBZ | Separate files | Separate files, radar in linear Z | Separate files |
| Jobs | 12 track jobs of 1 node (4.0-4.6 min), then the statistics job on 2 nodes (22.3 min) | 1 | 1 per year | 1 per year | 1 per year | 1 per year |
| **Compute time** | **27 min** | **69 min** | **86-89 min** | **66-71 min** | **42-47 min** | **38-44 min** |
| **Node-hours** | **1.61** | **1.16** | **1.43-1.48** | **1.09-1.19** | **1.41-1.57** | **1.26-1.47** |
| Without the dense netCDF file (median) | 1.61 | 1.16 | 1.46 | 1.13 | 1.19 | 1.19 |
| Before the tracking | | | | | Regridding: 16 min, 0.54 node-hours | |
| Wait in the queue | Track jobs 4.6-6.0 h, then 27 min for the statistics job | Interactive node | 18-46 min | 6-155 min | 3.7-15.6 h | 2.4-17.0 h |

The other runs of the production on two nodes: GridRad v4, April-August, 18-23 minutes and 0.61-0.75 node-hours a year (14 years); MRMS 2026, January-September, 35 minutes and 1.15 node-hours, after 12 minutes of regridding.

- **What the second node speeds up** (GridRad v3.1, median years): `mapfeature` 2.1 times, `speed` 1.7, `matchpf` 1.5. `trackstats` and `identifymcs` gain 1.3 times, and `gettracks`, `robustmcs` and the monthly maps almost nothing, so the second node mostly waits there. `idfeature` (2.8 times) and `tracksingle` (3.6 times) gain more than a second node can give: something else changed between the runs too. For `tracksingle` it is the code: a faster way to read the files (23 December 2026) halved its time from 5.0 to 2.5 minutes, both on two nodes. For `idfeature` the reason is not known.
- **The dense netCDF file** takes 4-9 minutes in the production on two nodes, 0.14-0.30 node-hours. One core writes it, so it costs twice the node-hours on two nodes. The campaign and the older runs on one node did not include it.
- **Radar files of MRMS.** The files averaged in dBZ are not compressed (120 MB per hour), those in linear Z are (about 4 MB). On two nodes `idfeature` takes 20-38 minutes a year with the first and 9 minutes with the second. This is why MRMS on two nodes needs no more node-hours than on one.
- **Where the campaign costs more** than one job of the same input. The statistics steps run on 2 nodes but gain little from the second one: `trackstats` 1.8 times the node-hours, `identifymcs` 1.9, `matchpf` 1.6, `robustmcs` 1.8 (serial: the second node waits), the monthly maps 1.9. The start and end of 13 jobs cost 0.21 node-hours, against 0.02 for one job. The steps per month (`idfeature`, `tracksingle`, `gettracks`) and `mapfeature` cost the same in both.
- **Where it gains.** The 12 months of `idfeature`, `tracksingle` and `gettracks` (38 minutes in one job) run side by side in 4-5 minutes.
- **The queue.** The waits are samples of different days and do not show that jobs on two nodes wait longer. With one job per year, the years of a data set run side by side, as the months of a campaign do.
- **Input files.** The production years read the separate files of the data set (Tb, radar, Stage IV and melting level, each opened every hour). On one node this makes `idfeature` of MRMS 17 minutes slower than with the combined files (42 against 25 minutes).
- **Years left out of the figures.** GridRad v4 (April-August only), 2026 (January-September), and on one node three years that were run again after a failure (2004: a slow node, 2010 and 2011: `matchpf` lost the connection to the Dask scheduler).
- **The figures** come from [compare_mcs_idc_layouts.py](../Analysis/compare_mcs_idc_layouts.py). It reads the performance JSON of the campaign (`Analysis/collect_campaign_performance.py`), the logs of the one-job runs, and `sacct`.

### Smooth trajectories (optional)

The runs above did not include the optional `trajectory` step ([smooth trajectories](trajectory.md)). MRMS 2024 (8,755 hourly files, 84,647 tracks, dense netCDF statistics of 1 GB, cloud shield and precipitation features), median of 3 runs for the trajectories:

| | 1 node, 32 workers | 1 node, 64 workers | 1 node, 100 workers | 2 nodes, 200 workers |
|---|---|---|---|---|
| Trajectories, both masks | 83 s | 54 s | 46 s | 38 s |
| Movement of the cloud shield (`speed_ccs: True`), a second pass of the speed step | 185 s | 115 s | 100 s | 73 s |

Of the 38-83 s, reading the pixel-level files takes 21-64 s, the fits 2-5 s and writing the statistics 11 s. Writing is serial, so a second node saves little time and costs more node-hours.

### The 2021 campaign

The split campaign of 2021, step by step, made with `Analysis/collect_campaign_performance.py` and `Analysis/make_performance_tbpf_figures.py`, as for the [Tb+PF workflow](performance_tbpf.md):

![The 2021 campaign by step](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_mcs_idc_2021_campaign.png)

*Time and node-hours of every step: the track jobs, the statistics job, and the monthly maps at its end.*

![The 2021 campaign in compute time](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_mcs_idc_2021_timeline.png)

*The jobs in compute time, without the waits in the queue.*

![Node-hours of each step](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_mcs_idc_2021_steps.png)

*Left: the cost of each step. Right: the time of the track-job steps in each month.*

### Time of the monthly maps

Most of the time is reading and adding up the pixel-level files. July 2021, one node shared with other work:

| | Read and add up | Swaths and lifetime | Write | Total |
|---|---|---|---|---|
| `all`, 48 files per task (earlier default) | 31.8 s | 0.8 s | 5.0 s | 38 s |
| `all`, 16 files per task (default now) | 16.4 s | 0.9 s | 4.9 s | 22 s |
| `basic`, 16 files per task | 9.8 s | 0.2 s | 1.0 s | 11 s |

`monthly_files_per_task` sets the size of a task. The number of tracks and the lifetime percentiles cost less than 1 second.

**A run that stopped for hours in `monthly_stats`.** The first run of 2021 finished January and then did nothing until the node time was used up. The cause was `np.set_printoptions(threshold=np.inf)` in several steps. With it, every text made from an array has all the values. Dask writes a whole data buffer into an error message that it catches itself, which then takes hours. The setting is removed from all the active modules, and a test keeps it out (`tests/test_no_print_options.py`). Without it, `trackstats` to `monthly_stats` ran through for the whole year in one job.

## Changes for existing workflows (December 2026)

These changes are in modules that other workflows share. The same config gives different results than before.

| Workflow | Change |
|---|---|
| Tb + radar (`tb_pf_radar3d`), GridRad and WRF configs | SL3D: the background of the peakedness test leaves out missing data and follows the local grid spacing. `sl3d_window: uniform` and `sl3d_background_method: scipy` give the earlier classes for data without missing values. The value `fillval` in the reflectivity is missing data, unless it is listed in `reflectivity_noecho_values` |
| Tb + radar | The PF step counts observed clear air as 0 dBZ (only with `reflectivity_noecho_values`). A time without any melting level uses a climatology instead of -2 km |
| Tb + radar | The MCS test is "at least `mcs_pf_durationthresh` hours" (it was "more than"): the example configs have 6 instead of 5. **An own config with 5 must be changed to 6** |
| All Tb workflows | Missing Tb is filled with the median of the valid pixels ([how it works](tbpf_mcs_workflow.md#missing-tb-pixels)) instead of `medfilt2d`. This matters for the native 0.04 degree MergedIR data, which have scattered missing pixels. The global 0.1 degree data have few, because the averaging fills most of them |
| All Tb and radar workflows | Hours without data are gaps in the duration tests of the MCS |
| All Tb workflows | `pf_lon_maxrainrate` and `pf_lat_maxrainrate` are those of each PF (they were those of the cloud), and centroids in the first row or column are stored |
| `radar_feature` (`run_mcs_radar3d.py`) | Folding of merging and splitting tracks: the order of a chain, and the second choice ([rule](#merging-and-splitting-tracks)) |
| `radar_feature` | A stretch without data that is longer than `mcs_lifecycle_gap_hour` ends a mature stage |
| Tb + radar | The reflectivity-weighted centroids of the convective cores (`pf_corelon_weightedcentroid`, `pf_corelat_weightedcentroid`) give no weight to missing and negative reflectivity (missing pixels had a weight of -9999). A core without any weight has no weighted centroid |
| Tb + radar | The aspect ratio of a core without a minor axis, and the rain rate skewness of a PF whose rain rates are all equal, are missing data |
| Tb + radar | Eight new variables in the PF and final statistics: rain volumes [m³/h] ([list](#output)) |
| All Tb + PF and Tb + radar workflows | `pf_lifetime` counts the hours with a PF of at least `mcs_pf_majoraxis_for_lifetime`. An hour with exactly this size added the size itself (e.g. 20) instead of 1 |
| All Tb workflows with `idclouds_hourly: 1` | The minutes are compared around the hour: with `idclouds_minute: 0`, files at minute 58 or 59 are used too |
| Tb + PF, Tb + radar and `radar_feature` run scripts | A run stops after `idfeature` or `matchpf` if more than 5 % of the outputs are missing (before: only if all were). Frames skipped on purpose (`miss_thresh`, `idclouds_hourly`) do not count as missing |
| MCS maps (`pyflextrkr/visualization`) | The track shading of the two-panel maps has opaque light colors instead of transparency, which gave dark lines in the shading |
| All `label_grow` workflows | In a frame where no core is left after the smoothing, the pixels beyond the core threshold belong to the clouds (they were holes) |
