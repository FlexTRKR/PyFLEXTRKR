# The Tb+PF MCS tracking workflow: how to use it

How to run MCS tracking from brightness temperature (Tb) and precipitation (PF), `feature_type: tb_pf`, with the unified run script
[run_mcs_tbpf_unified.py](../runscripts/run_mcs_tbpf_unified.py): for one period, for a campaign of months or a year (one job per month for the
first three steps, one stitched job for the rest), with row-table statistics, output checks, optional monthly rain maps and optional per-track
precipitation accumulation. The short version (what to fill in, the commands) is [tbpf_campaign_quickstart.md](tbpf_campaign_quickstart.md); the
stitching is described in [stitching.md](stitching.md), the row tables in [rowstats.md](rowstats.md) and their analysis with Pandas in [rowstats_pandas.md](rowstats_pandas.md), the precipitation along the tracks in
[track_precipitation.md](track_precipitation.md). The worked example is the E3SM ne120 simulation on a 0.1 degree global grid
([The E3SM example](#the-e3sm-example-01-degree-global-hourly)).

## Which script, which MCS definition

**Use `run_mcs_tbpf_unified.py` for new work.** It replaces the `run_mcs_tbpf*.py` scripts, which are kept in `runscripts/legacy/` for old workflows: the steps and
the outputs are the same, the differences between the old scripts are config keys. The one choice that changes the MCSs you get is the definition of
the robust MCS, and it is a required key without a default, so it is always written down in the config:

```yaml
robustmcs_definition: mcsmip      # or feng21
```

| | `mcsmip` | `feng21` |
|---|---|---|
| origin | MCSMIP / SAAG ([robustmcspf_saag.py](../pyflextrkr/robustmcspf_saag.py)) | Feng et al. (2021) ([robustmcspf.py](../pyflextrkr/robustmcspf.py)) |
| PF major axis | between `mcs_pf_majoraxis_thresh` and `max_pf_majoraxis_thresh` for at least `mcs_pf_durationthresh` hours (at most `mcs_pf_gap` time steps from one time to the next; 1: no missing time) | the same |
| rain | the largest PF maximum rain rate above `heavy_rainrate_thresh` for at least `mcs_pf_durationthresh` hours, and the total rain volume above `mcs_min_rainvol_thresh` for at least `mcs_volrain_duration_thresh` hours | the PF area, the PF mean rain rate and the PF rain rate skewness above values that grow linearly with the duration (`coefs_pf_area`, `coefs_pf_rr`, `coefs_pf_skew`) for at least `mcs_pf_durationthresh` hours, and the heavy rain share of the volume above a value that grows with the duration (`coefs_pf_heavyratio`) |
| keys | `mcs_min_rainvol_thresh`, `mcs_volrain_duration_thresh`, `heavy_rainrate_thresh` | `coefs_pf_area`, `coefs_pf_rr`, `coefs_pf_skew`, `coefs_pf_heavyratio` |
| fitted to a data set | no: simple thresholds | yes: the coefficients of [config_imerg_mcs_tbpf_example.yml](../config/config_imerg_mcs_tbpf_example.yml) are fitted to IMERG |
| used by | the IMERGv7 reference config and the E3SM template of this workflow | `run_mcs_tbpf.py`, `run_mcs_tbpf_wrf.py`, `run_mcs_tbpf_gpm.py` and their configs |

Both definitions need the same earlier steps and give the same files; only `pf_mcsstatus`, `pf_lifetime` and the selection of the tracks differ. Take
`mcsmip` to compare with MCSMIP results or to track a model without a fit of the coefficients; take `feng21` to repeat the criteria of the earlier
Tb+PF tracking of observations. If `run_robustmcs` is on and the key is missing or wrong, or a key of the definition is missing, the run stops at its
start with a message that names both options, the old scripts each one replaces and the keys each one needs.

**What replaces the other differences of the old scripts**

| old script | what it did | in the unified script |
|---|---|---|
| `run_mcs_tbpf.py` | Feng21 definition, optional HEALPix remapping | `robustmcs_definition: feng21`, `run_remap_healpix` |
| `run_mcs_tbpf_mcsmip.py` | MCSMIP definition, HEALPix remapping, Dask timeouts | `robustmcs_definition: mcsmip`, `run_remap_healpix`, the keys `timeout` and `nprocesses` |
| `run_mcs_tbpf_saag.py` | WRF preprocessing, MCSMIP definition, regridding of the mask | `robustmcs_definition: mcsmip`, `run_preprocess`, `run_regrid_mask` |
| `run_mcs_tbpf_wrf.py` | WRF preprocessing, Feng21 definition, regridding of the mask | `robustmcs_definition: feng21`, `run_preprocess`, `run_regrid_mask` |
| `run_mcs_tbpf_gpm.py` | the year added to `clouddata_path` and `tracking_outpath` in the script | `clouddata_subdir_format: '%Y'` and a `root_path` (or `tracking_path_name`) per year |
| `run_mcs_tbpfradar3d.py`, `run_mcs_tbpfradar3d_wrf.py` | Tb + 3D radar, Feng et al. (2019) definition | `robustmcs_definition: radar` ([tbradar_mcs_idc.md](tbradar_mcs_idc.md)) |
| `run_mcs_tb.py` | Tb only | not covered: this script is still used (`runscripts/run_mcs_tb.py`) |

## The defaults of this workflow

| | decision | where it is |
|---|---|---|
| MCS definition | **explicit**: `robustmcs_definition` is required (`mcsmip` or `feng21`), no default | [Which script, which MCS definition](#which-script-which-mcs-definition) |
| statistics format | **`stats_format: rows`** in the templates of this workflow: the files of identifymcs, matchpf, robustmcs and speed are row tables (`mcs_tracks_*.rows`, Parquet folders). The code default stays `dense` (the old netCDF files, bit-identical to the old scripts) | [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml), [Reading the outputs](#reading-the-outputs) |
| many months | **stitched campaigns**: the months are tracked at once and their track numbers are joined, so a track or MCS that crosses a month boundary stays one track | [generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py), [A campaign](#a-campaign-months-or-a-year) |
| dense netCDF file of the final statistics | **on** (`run_dense_netcdf: True` in the template; a config without the key: on in the run that does `speed` with `stats_format: rows`): `stats/mcs_tracks_final_<dates>.nc`, the file that the old pipeline wrote and most users expect | [Reading the outputs](#reading-the-outputs), [performance_tbpf.md](performance_tbpf.md) |
| monthly rain maps | **on** (`run_rainmap: True` in the template) | [Rain maps and the accumulation along the tracks](#rain-maps-and-the-accumulation-along-the-tracks) |
| per-track pixel accumulation | **off** (`run_trackpcp: False` in the template) | [the same section](#rain-maps-and-the-accumulation-along-the-tracks) |
| continuation | **no automatic continuation**: a job that failed or ran out of time is submitted again by hand (`skip_completed_steps: True` continues it from the step that was not finished) | [Restarting a job](#restarting-a-job-that-ran-out-of-time-or-failed) |
| submission | the generator **writes files and submits nothing** unless `--submit` is given | [A campaign](#a-campaign-months-or-a-year) |

## Overview

Every box is one kind of job or step. The underlined step names link to their source files on GitHub (`main` branch).

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "20px", "lineColor": "#4b5563", "primaryTextColor": "#111111", "edgeLabelBackground": "#ffffff"}, "flowchart": {"htmlLabels": true, "nodeSpacing": 40, "rankSpacing": 26, "padding": 22, "diagramPadding": 0, "curve": "basis", "wrappingWidth": 700, "subGraphTitleMargin": {"top": 4, "bottom": 18}}}}%%
flowchart TB
  IN["<b>Input:</b> hourly Tb or OLR + precipitation files,<br/>or the raw model output (optional remap step)"]
  subgraph single["&nbsp;"]
    TITLE["<b style='font-size:20px;color:#111111'>Single-node: one job per month (multiple jobs, all at once)</b>"]
    T1["track job<br/>month <b>1</b> (1 node)<br/>[<a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/remap_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>remap</span></a>,]<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/idfeature_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>idfeature</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/tracksingle_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>tracksingle</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/gettracks.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>gettracks</span></a>"]
    T2["track job<br/>month <b>2</b> (1 node)<br/>[<a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/remap_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>remap</span></a>,]<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/idfeature_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>idfeature</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/tracksingle_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>tracksingle</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/gettracks.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>gettracks</span></a>"]
    DOTS["<b>...</b>"]
    TN["track job<br/>month <b>N</b> (1 node)<br/>[<a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/remap_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>remap</span></a>,]<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/idfeature_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>idfeature</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/tracksingle_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>tracksingle</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/gettracks.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>gettracks</span></a>"]
  end
  subgraph multi["&nbsp;"]
    direction TB
    TITLE2["<b style='font-size:20px;color:#111111'>Multi-node: one stats job per chunk of months<br/>(1 job, 4 nodes for a year)</b>"]
    ST["stats job per chunk of months<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/runscripts/link_period_folders.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>links</span></a>, <b><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/runscripts/stitch_tracknumbers.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>stitch</span></a></b> track numbers"]
    RW["<a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/trackstats_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>trackstats</span></a>, <a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/identifymcs_tb_rows.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>identifymcs</span></a>,<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/matchtbpf_rows.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>matchpf</span></a>, <a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/robustmcs_rows.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>robustmcs</span></a><br/>(row tables)"]
    PX["<a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/mapfeature_rows.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>mapfeature</span></a>, <a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/movement_speed_rows.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>speed</span></a><br/>pixel files, movement"]
    OP["<b>optional:</b> <a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/dense_netcdf_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>dense_netcdf</span></a> (on),<br/><a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/rainmap_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>rainmap</span></a> (on), <a href='https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/trackpcp_driver.py' target='_blank' style='text-decoration:underline dotted'><span style='color:#111111'>trackpcp</span></a> (off)"]
    OUT["<b>Final outputs</b><br/>stats/ (.rows and .nc)<br/>mcstracking/ (.nc)<br/>stats/monthly/ (.nc)"]
    TITLE2 ~~~ ST
    ST --> RW --> PX --> OP --> OUT
  end
  IN ~~~ TITLE
  TITLE ~~~ T1 & T2 & DOTS & TN
  IN --> T1
  IN --> T2
  IN ~~~ DOTS
  IN --> TN
  T1 --> multi
  T2 --> multi
  DOTS ~~~ multi
  TN --> multi
  classDef cin fill:#e8e8e8,stroke:#334155,stroke-width:2px,color:#111111
  classDef ctrack fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#111111
  classDef cdots fill:none,stroke:none,color:#111111
  classDef cstitch fill:#e5e7eb,stroke:#57534e,stroke-width:2px,color:#111111
  classDef crows fill:#fde68a,stroke:#b45309,stroke-width:2px,color:#111111
  classDef cpix fill:#ede9fe,stroke:#4338ca,stroke-width:2px,color:#111111
  classDef copt fill:#ccfbf1,stroke:#0e7490,stroke-width:2px,color:#111111
  classDef cout fill:#bbf7d0,stroke:#15803d,stroke-width:2px,color:#111111
  class IN cin
  class T1,T2,TN ctrack
  class DOTS,TITLE,TITLE2 cdots
  class ST cstitch
  class RW crows
  class PX cpix
  class OP copt
  class OUT cout
  style single fill:#eff6ff,stroke:#1d4ed8,stroke-width:3px
  style multi fill:#f8fafc,stroke:#475569,stroke-width:3px
  linkStyle default stroke-width:3px
```

If a link in the diagram does not open in your viewer, use the table below: the same steps, with links that work on GitHub and in VS Code. `identifymcs` to `speed` have a module for `stats_format: rows` (the default of the templates) and one for `stats_format: dense`; the other steps are the same in both.

| step | what it does | source (`stats_format: rows`) | flag | module of `stats_format: dense` |
|---|---|---|---|---|
| links, stitch | one folder of links to the cloudid and track files of the months, and the track numbers of the months joined into one set | [link_period_folders.py](../runscripts/link_period_folders.py), [stitch_tracknumbers.py](../runscripts/stitch_tracknumbers.py) ([stitch_tracks.py](../pyflextrkr/stitch_tracks.py)) | the first thing of every stats job | the same |
| remap (optional) | the raw model output (cubed sphere or another grid) remapped to the lat-lon grid of the tracking ([The remap step](#the-remap-step)) | [remap_driver.py](../pyflextrkr/remap_driver.py) | `run_remap` (off) | the same |
| idfeature | cold clouds and precipitation features of every hour | [idfeature_driver.py](../pyflextrkr/idfeature_driver.py) | `run_idfeature` | the same |
| tracksingle | links the features of consecutive hours | [tracksingle_driver.py](../pyflextrkr/tracksingle_driver.py) | `run_tracksingle` | the same |
| gettracks | gives every chain of links a track number | [gettracks.py](../pyflextrkr/gettracks.py) | `run_gettracks` | the same |
| trackstats | statistics of every track (the sparse file) | [trackstats_driver.py](../pyflextrkr/trackstats_driver.py) | `run_trackstats` | the same |
| identifymcs | the Tb MCSs | [identifymcs_tb_rows.py](../pyflextrkr/identifymcs_tb_rows.py) | `run_identifymcs` | [identifymcs.py](../pyflextrkr/identifymcs.py) |
| matchpf | the precipitation features of every MCS | [matchtbpf_rows.py](../pyflextrkr/matchtbpf_rows.py) | `run_matchpf` | [matchtbpf_driver.py](../pyflextrkr/matchtbpf_driver.py) |
| robustmcs | the robust MCSs (`mcsmip` or `feng21`) | [robustmcs_rows.py](../pyflextrkr/robustmcs_rows.py) | `run_robustmcs` | [robustmcspf_saag.py](../pyflextrkr/robustmcspf_saag.py), [robustmcspf.py](../pyflextrkr/robustmcspf.py) |
| mapfeature | the pixel-level files of the MCSs (`mcstracking/`) | [mapfeature_rows.py](../pyflextrkr/mapfeature_rows.py) | `run_mapfeature` | [mapfeature_driver.py](../pyflextrkr/mapfeature_driver.py) |
| speed | the movement of every MCS | [movement_speed_rows.py](../pyflextrkr/movement_speed_rows.py) | `run_speed` | [movement_speed.py](../pyflextrkr/movement_speed.py) |
| trajectory | smooth positions of every MCS close to its masks ([Smooth trajectories](trajectory.md)) | [trajectory.py](../pyflextrkr/trajectory.py) | `run_trajectory` (on) | the same |
| dense_netcdf | the dense `mcs_tracks_final_*.nc` from the row tables | [dense_netcdf_driver.py](../pyflextrkr/dense_netcdf_driver.py) | `run_dense_netcdf` (on) | none: the file is the dense file |
| rainmap | the monthly rain maps | [rainmap_driver.py](../pyflextrkr/rainmap_driver.py) | `run_rainmap` (on) | the same |
| trackpcp | the precipitation of every MCS at every pixel over its life | [trackpcp_driver.py](../pyflextrkr/trackpcp_driver.py) | `run_trackpcp` (off) | the same |

The jobs are made by [generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py), the steps run through `run_step` of [step_outputs.py](../pyflextrkr/step_outputs.py) in
[run_mcs_tbpf_unified.py](../runscripts/run_mcs_tbpf_unified.py).

A chunk of one month is the plain job: all steps in one job on one node, with the same file names. `run_mcs_tbpf_unified.py config.yml` on its own runs
the steps whose `run_<step>` flags are on, for the dates of the config, with no generator at all.

## Setup

1. **Environment.** A PyFLEXTRKR environment (the jobs use the environment that runs the generator, or `--python-env`), with this checkout,
   Dask, xarray, pyarrow. Check: `python -c "import pyflextrkr.rowstats, pyflextrkr.step_outputs, pyflextrkr.rainmap_driver"`.
2. **Templates.** [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) (config; for raw model output that is remapped
   first: [config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml)), [slurm_tbpf_mcstracking_track.sh](../config/slurm_tbpf_mcstracking_track.sh)
   (one node, a Dask LocalCluster started by the run script) and [slurm_tbpf_mcstracking_stats_multinode.sh](../config/slurm_tbpf_mcstracking_stats_multinode.sh) (a Dask
   scheduler and workers on several nodes, `run_parallel: 2`). The generator fills them.
3. **Run script.** [run_mcs_tbpf_unified.py](../runscripts/run_mcs_tbpf_unified.py): every step goes through `run_step` (timing, optional skip of completed steps, check of the
   outputs, a `sys.exit()` without a code ends the run with exit code 1).

## Templates and the generator

```
config template (STARTDATE, ENDDATE, YEAR-MONTH, RAW_DIR, INPUT_DIR, TRACK_DIR)  ──┐
slurm templates (@TOKENS@)                                                       ──┼─> generator ──> <out>/config_..._track<YYYYMM>.yml, slurm_track<YYYYMM>.sh
run script                                                                       ──┘                  <out>/config_..._stats<first>_<last>.yml, slurm_stats...sh
                                                                                                     (--submit: sbatch with the dependencies)
```

| file | use | notes |
|---|---|---|
| [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) | config template of the E3SM 0.1 degree global tracking | the thresholds of [config_mcs_tbpf_imergv7_mcsmip.yml](../config/config_mcs_tbpf_imergv7_mcsmip.yml); `robustmcs_definition`, `stats_format: rows`, `run_rainmap: True`, `run_trackpcp: False` |
| [config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml) | config template of raw SCREAM output (ne1024pg2, hourly `1hi.INSTANT` files), remapped to 0.1 degree 60S-60N by the remap step of every track job | the E3SM template with `run_remap: True` and a filled `remap` block: conservative weights made with the MPI build of ESMF, `int32` with the measured scale factors, one file per hour; the placeholder `RAW_DIR`. The example for a new model data set ([A new model data set](#a-new-model-data-set)) |
| [config_mcs_tbpf_imergv7_global_template.yml](../config/config_mcs_tbpf_imergv7_global_template.yml) | config template of the global combined Tb + IMERG V07B tracking | the E3SM template with the IMERG data keys (`clouddatasource: gpmirimerg`, `idclouds_minute: 00`, `tb_varname: Tb`, `pcp_varname: precipitation`, `databasename: merg_`): a campaign of each differs only in the data |
| [config_mcs_tbpf_healpix_zarr_template.yml](../config/config_mcs_tbpf_healpix_zarr_template.yml) | config template of OLR + precipitation in a HEALPix Zarr store (local, or in an intake catalog) | the E3SM template with the Zarr keys (`healpix_path`, `healpix_basename`) and `run_remap_healpix: True`; example: [quick start](tbpf_campaign_quickstart.md#example-a-healpix-zarr-store) |
| [slurm_tbpf_mcstracking_track.sh](../config/slurm_tbpf_mcstracking_track.sh) | slurm template, one node | track jobs, the plain job of one month, a stats job on one node; `run_parallel: 1`, `nprocesses` of the config |
| [slurm_tbpf_mcstracking_stats_multinode.sh](../config/slurm_tbpf_mcstracking_stats_multinode.sh) | slurm template of a stats job on several nodes | a Dask scheduler on the first node and 64 workers per node; the communication timeouts of the production scripts |
| [generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py) | the generator | self-contained; nothing is submitted without `--submit` |

Placeholders of the config template (replaced where they stand in a value; a comment that names one is not a placeholder):

| placeholder | replaced by |
|---|---|
| `STARTDATE`, `ENDDATE` | `YYYYMMDD.HHMM` of the period of the job; the first of the month and of the next month for a month |
| `YEAR-MONTH` | `YYYY-MM`: the template has `tracking_path_name: tracking/YEAR-MONTH`, so each month has its own folder of cloudid and track files |
| `INPUT_DIR`, `TRACK_DIR` | `--input-dir` and `--root-path` (the input data of idfeature, i.e. the remapped files with the remap step, and `root_path` of the outputs) |
| `RAW_DIR` | `--raw-dir`: the raw model output that the remap step reads (`input_path` of the `remap` block); a template with `run_remap: True` and this placeholder stops the generator without the option |

The slurm templates have `@ACCOUNT@`, `@QOS@`, `@JOB_NAME@`, `@NODES@`, `@WALLCLOCK@`, `@MAIL_LINES@`, `@PYTHON_ENV@`, `@ENV_LINES@` (`--pin-code`), `@PRELUDE@` (the links and the stitching of a stats job),
`@RUN_SCRIPT@`, `@CONFIG@`, `@WORKERS_PER_NODE@`, `@CPUS_PER_WORKER@` and `@WORKER_MEMORY@`; a placeholder that is left stops the generator. No e-mail address or account is written in the
files: they come from the options.

| option of `generate_tbpf_mcstracking_scripts.py` | meaning |
|---|---|
| `-s`, `-e` | first and last month, `YYYY-MM`; the end date of a month is the start date of the next one, so neighbouring months share the input file of that instant |
| `-c`, `-o` | config template, output folder (written with a `logs/` folder) |
| `--input-dir`, `--root-path` | replace `INPUT_DIR` and `TRACK_DIR`; one root per campaign, never one that already holds another run of the same months (a WARNING is printed for a month folder that has files) |
| `--raw-dir` | replaces `RAW_DIR`: the folder of the raw model output of the remap step. The generator then checks that output (below) |
| `--account`, `--qos`, `--mail-user` | Slurm account (required), QOS (default `regular`), the address for the job mails (default: none) |
| `--seam-offset-minutes N` | minutes by which the time of a cloudid file is later than the time in the name of its input file (default 0; 30 for the IMERG combined files); the end date of a month is then the start date of the next one plus this ([Seams](#seams-and-the-time-of-the-cloudid-files)) |
| `--layout split\|single` | `split` (default): the track jobs of the months and the stats job of the chunk described here; `single`: one job of all steps per chunk, on one node, nothing stitched (`all<first>_<last>`; recommended for the [MCS-IDC tracking](tbradar_mcs_idc.md#many-months-a-campaign)) |
| `--chunk-months N` | months per chunk, stitched inside a chunk with `--layout split` (default 12: a year is one chunk; 1: plain monthly jobs; several years need 24 or more, 12 cuts at the year boundaries) |
| `--track-time`, `--stats-time` | wallclock of the track jobs, and of the stats jobs and of the plain job of one month (all steps), `sbatch --time` syntax (defaults `01:00:00` and `06:00:00`, see [Recommended settings](#recommended-settings)) |
| `--stats-nodes N`, `--workers-per-node`, `--worker-memory` | nodes of a stats job (more than 1 uses the multi-node template and `run_parallel: 2`), Dask workers per node (64) and their memory limit (`7GB`) |
| `--rainmap`, `--trackpcp` | `on` or `off`: replaces the `run_rainmap` / `run_trackpcp` of the template (default: the template decides) |
| `--run-script`, `--python-env` | the run script (default `run_mcs_tbpf_unified.py`), the conda environment of the jobs |
| `--profile-dir DIR` | the step ledgers (wall time, CPU, memory of every step): every job gets its own folder `DIR/<job name>` as `step_profile_dir` (jobs that run at the same time must not share one ledger); default: the key of the template, i.e. off |
| `--pin-code` | the jobs import the checkout the generator is in (`export PYTHONPATH=...` in every script). The conda environment has an editable install of one working copy, so a queued job imports whatever that copy holds when it starts (a branch switch breaks it): run the generator from a `git worktree` of a commit and pin it |
| `--submit`, `--jobs NAME ...` | submit (and append every job with its id and the ids it waits for to `submissions.jsonl` in the output folder); only the named jobs (the jobs they need that are not listed are taken as finished) |

Before the first file is written the generator checks the template: the placeholders in `startdate`, `enddate` and `tracking_path_name`, and, with `run_robustmcs` on, `robustmcs_definition` and the keys of
its definition; with `run_remap` on, the `remap` block (and that `RAW_DIR` was replaced). Every generated config can be read with `load_config` (the tests do that).

With `run_remap` on, the generator also checks the raw model output of every job that remaps, after the files are written: every hour of the period of the job must be in the raw files once, and no
file may be truncated or have holes (`remap_driver.check_input`; a file that `hsi` or `htar` is still writing has its final size before all its blocks are written). A track job checks the same at its
start, but only after its queue wait. The missing hours are printed; with `--submit` nothing is submitted until the output is complete (with `--jobs`, only the listed jobs are checked):

```
The model output of 2 of 2 jobs that remap is not complete:
  track201908: the input does not have every time of 2019-08-01 00:00 to 2019-09-01 00:00 once (31 input files looked at):
    missing: 2019-08-19 01:00, 2019-08-19 02:00, ... 
```

## Where the outputs go

One root per campaign (`root_path`); everything inside is named by date:

```
<root_path>/tracking/YYYY-MM/                    cloudid_YYYYMMDD_hhmmss.nc, track_*.nc   (feature identification and pairwise tracks, one folder per month)
<root_path>/tracking/campaign_<first>_<last>/    links to the cloudid and track files of the months of a chunk (made by the stats job)
<root_path>/stats/                               tracknumbers_*, trackstats_sparse_*, mcs_tracks_*.rows, mcs_tracks_pf_*.rows, mcs_tracks_robust_*.rows, mcs_tracks_final_*.rows
<root_path>/stats/mcs_tracks_final_*.nc          the dense netCDF file of the final statistics, next to its .rows folder   (run_dense_netcdf)
<root_path>/stats/monthly/                       mcs_rainmap_YYYYMM.nc   (run_rainmap)
<root_path>/stats/trackpcp_*                     trackpcp_pixels_*.parquet, trackpcp_metrics_*.parquet, trackpcp_grid.nc   (run_trackpcp)
<root_path>/mcstracking/<START>_<END>/           mcstrack_*.nc   (the pixel-level files of the MCSs, one folder per run)
```

The four MCS files are the successive stages of one table: `mcs_tracks_` (the Tb MCS), `mcs_tracks_pf_` (plus the PF statistics), `mcs_tracks_robust_` (the robust MCSs, renumbered) and
`mcs_tracks_final_` (plus the movement). With `stats_format: dense` they are netCDF files of the same names (`.nc`); with `stats_format: rows` the final one is also written as the netCDF file
`mcs_tracks_final_<dates>.nc` (step `dense_netcdf`, below), the other three can be converted ([Dense netCDF files of the other statistics](#dense-netcdf-files-of-the-other-statistics)).

## One period

```bash
python runscripts/run_mcs_tbpf_unified.py my_config.yml                 # serial or a Dask LocalCluster (run_parallel: 0 or 1)
python runscripts/run_mcs_tbpf_unified.py my_config.yml scheduler.json  # a Dask scheduler that is already running (run_parallel: 2)
```

The flags `run_idfeature` ... `run_speed` (and the optional steps) say which steps run; the dates and the paths are the keys of the config
([config_mcs_tbpf_imergv7_mcsmip.yml](../config/config_mcs_tbpf_imergv7_mcsmip.yml) is a complete example; add `robustmcs_definition`). The plain job of one month of the generator
(`--chunk-months 1`) is the same thing with the dates and the Slurm script written for you.

## A campaign: months or a year

```bash
cd config
# 1. write the files and read the job list (nothing is submitted)
python generate_tbpf_mcstracking_scripts.py -s 2009-01 -e 2009-12 -c config_mcs_tbpf_e3sm_0p1deg_template.yml -o campaign_2009 \
    --input-dir /path/to/ne120_remap_0.1deg/olr_pcp \
    --root-path /path/to/ne120_remap_0.1deg/mcs_tbpf/2009 --account <account> --stats-nodes 4
# 2. read campaign_2009/slurm_*.sh, then submit with the same command and --submit
# 3. after a failed job: write again (the same command) and submit only what is needed
python generate_tbpf_mcstracking_scripts.py ... --submit --jobs track200906 stats200901_200912
```

| job | does | nodes |
|---|---|---|
| `weights` (only with `run_remap` and if the weights do not exist) | the weights of the remap step; the track jobs wait for it | 1 |
| `track<YYYYMM>` (one per month, all start together) | [remap,] idfeature, tracksingle, gettracks of that month | 1 |
| `stats<first>_<last>` (one per chunk, after all the track jobs of the chunk, `afterok`) | links to the cloudid and track files of the months, stitch of the track numbers, then trackstats, identifymcs, matchpf, robustmcs, mapfeature, speed, the dense netCDF file of the final statistics, and rainmap / trackpcp if on | `--stats-nodes` |

```
months of a chunk, all at once:   track200901   track200902   track200903   ...        idfeature > tracksingle > gettracks   (one node each)
                                       \             |             /
one job after all of them:                  stats200901_200912                         links + stitch (minutes), then
                                                                                       trackstats > identifymcs > matchpf > robustmcs > mapfeature > speed > dense_netcdf > rainmap
```

How it is set up (the same design as the radar workflow):
- **No separate stitch job.** A further job costs a further queue wait; the stitching takes minutes. It is the first thing the stats job does on its node:
  [link_period_folders.py](../runscripts/link_period_folders.py) makes one folder (`tracking/campaign_<first>_<last>/`) of links to the cloudid and track files of the months (the steps after
  `gettracks` open the files by name in one folder; a file that two months share is linked once and the two copies must have the same size), then
  [stitch_tracknumbers.py](../runscripts/stitch_tracknumbers.py) joins the monthly `tracknumbers_*.nc` into `stats/tracknumbers_<first start>_<last end>.nc` and compares the shared cloudid
  file of every seam ([stitching.md](stitching.md)).
- **Seams.** Neighbouring months share the cloudid file of the first instant of the next month, and the stitching command runs with `--require-seams`: if two periods that are closer than `timegap` share no file, so that no pair
  links them and the tracks would restart there, the stats job stops at once with a message instead of cutting the tracks ([Seams and the time of the cloudid files](#seams-and-the-time-of-the-cloudid-files)).
- **One grid-area file.** With `area_method: latlon` the 12 track jobs, which start together, all write `stats/grid_area_from_latlon.nc` if it does not exist: `save_grid_area` writes a
  temporary file and moves it into place in one step, so a job never reads a half-written file.
- **Chunk length.** With row tables a chunk can be a year or more. With `stats_format: dense` the stats job holds [tracks, times] arrays of all the tracks of its months in memory.

### Seams and the time of the cloudid files

`idfeature` chooses the input files by the **time in their names** (`time_format`), every later step chooses the cloudid files by **their own time**, the time in the data. A period that ends at a seam has to include the cloudid file of
the seam instant in its tracking window, or the pair of files that ends in the seam belongs to neither period and no track crosses the boundary.

| input | time in the file name | time of its cloudid file | `--seam-offset-minutes` |
|---|---|---|---|
| E3SM, one file per hour (this workflow); the global IMERG demo | 00:00 | 00:00 | 0 (the default) |
| the IMERG combined files of the Sahel and IMERG demos | 00:00 | 00:30 | 30 |

With an offset the end date of a month is the start date of the next one plus the offset (`20090201.0030` for January), the start dates stay at the first of the month, and the stats job still runs from the first start to the last end. The offset must be less than the time between
two input files. The test of the demos found the problem: with the :30 data and no offset every seam lost one pair (94 of 95 tracking files for two chunks, 93 for three) and the stitcher only logged a warning; since the stitching command is run with `--require-seams` the job
now stops with the message `periods 0 and 1 ... share no cloudid file`.

### How the jobs wait for each other

`--submit` submits the track jobs first (`sbatch --parsable` prints the id of each) and then the stats job with

```
sbatch --parsable --dependency=afterok:<id1>:<id2>: ... :<id12> --kill-on-invalid-dep=yes slurm_stats200901_200912.sh
```

Slurm holds the stats job (PENDING, reason `Dependency`) until every track job ended COMPLETED with exit code 0. If one ends in any other way, `--kill-on-invalid-dep=yes` makes Slurm cancel the
stats job instead of leaving it pending. After fixing the month, write the files again and submit the failed job and the stats job: `--submit --jobs track200906 stats200901_200912`.
The scripts end in `python ...; status=$?; date; exit $status`, so the exit code of a job is the one of the run (a failed last step shows as FAILED), and a step whose outputs are not complete ends the
run with exit code 1 (`verify_step_outputs`). The links, the stitching and the Dask start of the stats job each stop the job at once (`|| exit 1`) when they fail.

## The E3SM example: 0.1 degree global hourly

The input is the E3SM ne120 simulation (0.25 degree output regridded to a 0.1 x 0.1 degree longitude-latitude grid): one file per hour,
`<input-dir>/<year>/ne120_olr_pcp_<YYYYMMDDHH>.nc` (8,760 files for 2009), with `FLUT` (outgoing longwave radiation, W/m2) and `PRECT`
(precipitation, m/s) on the 1200 x 3600 grid of the IMERG land-sea mask (`IMERG_landmask_180W-180E_60S-60N.nc`, the same grid, checked), one time per file, noleap calendar.

The template [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) has every threshold of the IMERGv7 reference config (the grid is the same).
What differs, and why:

| key | IMERGv7 reference | E3SM template | why |
|---|---|---|---|
| `clouddatasource` | `gpmirimerg` | `e3sm_ne120` | any other value skips the 30-minute handling of the combined Tb + IMERG files (two Tb snapshots per file); the precipitation is read at the time of the Tb |
| `idclouds_hourly` | `1` | `0` | the same reason |
| `olr2tb`, `olr_varname`, `tb_varname` | `Tb` | `True`, `FLUT` | the Tb is calculated from the OLR |
| `pcp_varname`, `pcp_convert_factor` | `precipitation` | `PRECT`, `3600000.0` | m/s to mm/h (written with all its digits: PyYAML reads `3.6e6` as a string; the run stops with a message if the factor is not a number) |
| `databasename`, `time_format` | `merg_`, `yyyymoddhh` | `ne120_olr_pcp_`, `yyyymoddhh` | the file names |
| `clouddata_subdir_format` | none | `'%Y'` | one folder per year |
| `input_format` | `inptut_format` (typo, harmless: netcdf is the default) | `input_format: netcdf` | spelling |
| `calendar` | (no such key) | `noleap` | the model has no 29 February: [Leap years](#leap-years-and-the-calendar-of-the-data) |
| `robustmcs_definition` | (the script chose it) | `mcsmip` | explicit |
| `stats_format`, `trackstats_dense_netcdf` | dense, `1` | `rows`, `0` | the MCS steps read the sparse trackstats file; the dense file of a global year is not needed |
| `tracking_path_name` | `tracking` | `tracking/YEAR-MONTH` | one folder per month |
| `run_rainmap`, `run_trackpcp` | (no such steps) | `True`, `False` | [rain maps and the accumulation along the tracks](#rain-maps-and-the-accumulation-along-the-tracks) |

**A frame without OLR is skipped, not an error.** In the first days of 2009 the file of 01 UTC on 1 January has `FLUT` missing everywhere (the file of 00 UTC and the ones after 01 UTC are complete;
measured on the 6-hour and the 3-day runs below). The frame is skipped by `miss_thresh: 0.4` (no cloudid file); `idfeature_driver` records the skipped frames in
`idfeature_manifest.json`, so the output check counts them ([Checks while the job runs](#checks-while-the-job-runs)). The two cloudid files around a skipped frame are linked as a pair like any other
pair, as in the old scripts. Look at `n_calls_skipped` in the manifest of each month: a month with many skipped frames has a data problem.

### Leap years and the calendar of the data

The file names and the times of the data are read as dates of the Gregorian calendar (seconds since 1970, the `base_time` of the statistics). A model with a **noleap** calendar (E3SM) has
no 29 February: in a leap year its hourly files go from `..._2012022823` to `..._2012030100`, which is 1 hour in the model and **25 hours** when the names are read as Gregorian dates. Without
the key `calendar` this 25 h is a data gap (longer than `timegap: 3.1`): tracksingle makes no pair for it, an MCS alive at midnight 28 / 29 February is cut into two tracks, and the February
chunk of a campaign has a last cloudid file (1 March 00:00, the seam file) that is in no pair.

`calendar: noleap` (the E3SM templates) makes the tests that decide whether two files are consecutive measure the time in the calendar of the data (`ft_utilities.elapsed_seconds`, no 29
February): the pair test of tracksingle, the gap test of gettracks, the periods of the MCS duration tests (`mcs_tb_gap`, `mcs_pf_gap`), the missing-pair check of the step checks and the stitching (a global attribute `calendar` of the track numbers file, written
only when it is not `standard`, tells the stitching). Nothing else changes: file names and the stored `base_time` keep the Gregorian dates, so the `base_time` of a track that crosses 29 February has a jump of 25 h
at that step in the files (compute durations from the number of times, not from `base_time` differences). Years without a 29 February give the same files with either value. Data with a real
29 February (IMERG, GPM, WRF with a standard calendar) use `standard` (or no key).

The gettracks check also accepts a last cloudid file that is a genuine gap after the file before it (more than `timegap` later, in the calendar of the data): such a file starts no pair, so it is
in no track file and not in the track numbers. If that gap is a 29 February of a noleap model while `calendar` is `standard`, the check passes with a warning that says to set `calendar: noleap`.

## The remap step

The raw output of E3SM and SCREAM is on the cubed sphere (one `ncol` dimension), the tracking needs a lat-lon grid. With `run_remap: True` every track job first remaps the hours of its month with NCO
(`ncremap`) and then runs idfeature on the result. The same step works for any source grid that has a SCRIP file and for lat-lon input (`src_grid_file: null`: NCO infers the grid), and for any regular lat-lon destination.
Without the key nothing changes.

The example is [config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml) (raw SCREAM ne1024pg2 output to 0.1 degree, 60S-60N); a campaign of it:

```bash
cd config
python generate_tbpf_mcstracking_scripts.py -s 2019-09 -e 2019-10 -c config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml -o campaign_scream \
    --raw-dir /pscratch/.../run/1hi.INSTANT --input-dir /pscratch/.../remap_0.1deg --root-path /pscratch/.../mcs \
    --account <account> --track-time 02:00:00 --stats-nodes 4 --profile-dir /pscratch/.../mcs/profile --pin-code
# the job list and the check of the raw files are printed; then the same command with --submit
```

The keys of the block (a sketch: a variable can also be the sum of two raw variables, as PRECC+PRECL of E3SM):

```yaml
run_remap: True
remap:
  input_path: /path/to/raw/
  input_pattern: "1hi.INSTANT.nhours_x1.%Y-%m-%d-*.nc"   # shell wildcards; %Y %m %d: only the files near the period are opened
  src_grid_file: /path/to/ne1024pg2_scrip.nc             # SCRIP file of the source grid
  dst_grid_file: /path/to/IMERG_landmask.nc              # a file with 1-D lat and lon, or a SCRIP file
  map_dir: /path/to/maps/                                # map_<source>_to_<destination>_<method>.nc: used if there, made if not
  default_method: conserve
  variables:
    - {out: FLUT, expr: FLUT, scale_factor: 0.01, add_offset: 0.0}
    - {out: PRECT, expr: PRECC+PRECL, scale_factor: 1.0e-10, add_offset: 0.0, method: conserve}
# the remapped files are the input of idfeature
clouddata_path: INPUT_DIR/
clouddata_subdir_format: '%Y%m'
databasename: olr_pcp_
time_format: yyyymoddhh
```

| key of `remap` | default | meaning |
|---|---|---|
| `input_path`, `input_pattern` | required | the raw files. **Which hours a file has is read from its time coordinate**, not from its name (SCREAM files hold 00:00 to 23:00 or 01:00 to 24:00, depending on the restarts) |
| `src_grid_file`, `dst_grid_file`, `map_dir` | required (`src_grid_file` can be `null`) | the grids and the folder of the weights |
| `src_name`, `dst_name` | the names of the grid files | names of the grids in the name of the map |
| `default_method`, and `method` of a variable | `conserve` | an algorithm of `ncremap -a`. OLR and precipitation are fluxes: keep `conserve` for them |
| `variables` | required | `out` (name in the remapped files, the `olr_varname` / `pcp_varname` of the config), `expr` (a raw variable or a sum), `scale_factor`, `add_offset`, optional `method`, `units`, `long_name`, `mask_all_zero` (a field of zeros is missing: the first output of a run that starts from rest) |
| `output_hours` | `1` | hours per file. One file per hour gives idfeature the most files to work on at the same time, for one inode per hour. Months that are stitched need 1 (the file of the day of the seam would belong to two months; the generator refuses other values). idfeature reads a whole file in every worker: 24 hours at 0.1 degree did not fit with 128 workers per node (below) |
| `pack` | `int32` | `int32`, `int16` or `float32` in the files; a value that does not fit stops the step, nothing is clipped |
| `deflate` | `1` | compression level |
| `workers`, `threads` | `auto`, `1` | processes (one per input file; auto: from the cores and the memory of the node), threads of one `ncremap` |
| `tmp_dir` | `null` | folder of the temporary files; `null`: `_tmp_remap` in `clouddata_path`, removed at the end |
| `weight_env_script`, `weight_command_prefix`, `weight_options` | none | to make the weights with an MPI build of ESMF (below) |
| `nco_bin` | the environment variable `PYFLEXTRKR_NCO_BIN`, then `PATH` | the folder of the NCO and ESMF programs (on NERSC Perlmutter, e.g. the `bin` folder of E3SM-unified) |

All the variables must be in the same raw files: a run that has the OLR and the precipitation in different history files (E3SMv3 ne120: `FLUT` in h1, `PRECT` in h2) cannot be remapped with this step.

What the step checks and does:

- Before any work, every hour of the period must be in the raw files once and no file may be truncated (a copy that has not finished). Otherwise the step stops with the list of the missing hours.
  The generator checks the same before it submits (and also looks for files with holes); by hand, for the period of a config: `python -m pyflextrkr.remap_driver check-input config.yml`.
- The weights are made if they do not exist. In a campaign the generator writes a `weights` job for that, which the track jobs wait for; if the file exists there is no such job. By hand:
  `python -m pyflextrkr.remap_driver make-weights config.yml`.
- An output file appears under its name when it is complete, and a file that exists is not made again: submit a job that ran out of time again. Files that were made with other settings stop the step.
- `remap_report.json` in the tracking folder of the month has the time of every sub-step, the sizes, the number of missing values, the times with a field of zeros and the smallest and largest values.

**Very large grids.** The serial `ESMF_RegridWeightGen` ended with a segmentation fault for ne1024pg2 (25,165,824 cells) after 8 minutes. The MPI build of E3SM-unified made the weights to the 0.1 degree grid
(48.7 million weights, 3.7 GB) in 345 s with 64 tasks on one Perlmutter node:

```yaml
  weight_env_script: /global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh
  weight_command_prefix: srun --overlap -N1 -n 64 -c 2 --cpu-bind=cores
```

**When the environment script fails.** The script is sourced in a `bash` shell before `ncremap` runs, and a non-zero exit status of the script
stops the step with `ncremap (with <script>) failed with exit code <n>` and the end of its output (in the log of the `weights` job). This is on
purpose: if the script fails, the `ncremap` and `ESMF_RegridWeightGen` found next are not the MPI builds it should have set up, and for a very
large grid the serial ESMF ends with a segmentation fault after minutes. Read the end of the message first: a missing module or a wrong path
is a real error. If the script works but its last command returns a non-zero status harmlessly (a `module load` that only warns, a `conda
activate` hook, a test such as `[ -n "$X" ] && ...` that is false), then either

- end the script with `true` (or `return 0`), or add `|| true` to that command; or
- point `weight_env_script` to a small wrapper of your own that sources the site script and ends with `true`:

  ```bash
  # my_e3sm_env.sh
  source /global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh
  true
  ```

Check the script by hand with `bash -c 'source <script> > /dev/null; echo $?; which ncremap ESMF_RegridWeightGen'`: the status must be 0
and the programs those of the environment.

**Measured** (SCREAMv1 Cess2 P4K, ne1024pg2 to 0.1 degree 60S-60N, OLR and precipitation, 24-hour raw files of 7.5 GB, one Perlmutter CPU node, 2026-12-04):

| settings | 3 days (3 processes) | size of an hourly file |
|---|---|---|
| `pack: int32` (scale factors 0.01 W/m2 and 1.0e-10 m/s) | 34 s (the first run: raw files not in the cache of the node) | 8.7 MB |
| the same, `threads: 4` | 24 s | 8.7 MB |
| the same, temporary files in the memory of the node | 27 s | 8.7 MB |
| `pack: int16` (0.01 W/m2 and 1.0e-8 m/s) | 26 s | 7.4 MB |
| `pack: float32` | 33 s | 21.3 MB |
| `output_hours: 24` | 27 s | 207 MB per day |

A whole month (September 2019, 721 hours, 31 raw files, 145 GB read, 31 processes) takes 63 s of remapping, 1.4 min for the step with the check of the input times.
One process needs about 28 s for a day (19 s `ncremap`, 7 s compression and writing) and 6.2 GB of memory for `ncremap`. The choices make little difference: the step is short compared with idfeature. The defaults are the simple ones.
The next step, idfeature, on two days of these files (48 hours, 128 workers, one node): `int32` 180 s and 137 s (the first and the last run of the test: the spread of the measurement), `int16` 151 s, `float32` 145 s, so the
packing makes no measurable difference there. With `output_hours: 24` idfeature **failed** (`KilledWorker`): the 3.7 GB of memory of a worker are not enough for a file of 24 hours. Keep 1 for grids of this size, or use fewer workers.

The values in the files are those of the weights applied with numpy to the raw fields, within half a scale factor, and the area means before and after agree (OLR 1e-8, precipitation 3e-5 relative).

### Two campaigns with the step: SCREAMv1 Cess2 P0K and P4K

The two SCREAMv1 Cess2 runs (P0K, and P4K with SST + 4 K) were tracked with this step from their raw hourly output, 2019-08-03 to 2021-03-06 (13,921 hours, 19 months; 584 raw files
of a day, about 7.5 GB each, ne1024pg2). The runs used `conserve`, `int32` and the MCSMIP definition, with 20 track jobs (one month each, one node, 128 workers, 2 h asked) and one stats job (4 nodes, 64 workers per node,
4 h asked), pinned code `perf-workflow` 19a3373, on 2026-12-04/05. The weights already existed (the map of the pilot, made once in 345 s, see above): there was no `weights` job. The stats job also
wrote the HEALPix zoom-8 copy of the pixel-level masks (`remap_healpix`, a step of the unified script). Numbers from `Analysis/collect_campaign_performance.py`; its JSON and the text of `sacct` are
`performance_cess2_<run>.json` and `sacct_performance_cess2_<run>.txt` in the `campaign/` folder of each run.

| | Cess2 P0K | Cess2 P4K |
|---|---|---|
| **compute time** (the longest track job + the stats job; queue waits not counted) | **2.26 h** (34.9 + 100.6 min) | **2.06 h** (31.2 + 92.5 min) |
| **node-hours** (20 track jobs + the stats job + the failed attempt) | **16.6** (9.9 + 6.7 + 0.01) | **15.4** (9.2 + 6.2 + 0.01) |
| a track job (elapsed; the 5 days of 2021-03 are the short one) | 29.8 ± 5.7 min (7.5 - 34.9) | 27.7 ± 5.2 min (6.9 - 31.2) |
| &nbsp;&nbsp;remap | 1.06 ± 0.18 min (0.67 - 1.45) | 0.94 ± 0.11 min (0.65 - 1.13) |
| &nbsp;&nbsp;idfeature | 25.4 ± 5.0 min (5.4 - 29.1) | 24.0 ± 4.8 min (5.0 - 27.5) |
| &nbsp;&nbsp;tracksingle, gettracks | 1.21, 0.69 min | 1.09, 0.65 min |
| &nbsp;&nbsp;setup and shutdown | 2.1 min | 1.4 min |
| largest memory of a track job (`sacct` MaxRSS of the batch step: the main process and the 128 workers) | 377 GB of 512 GB | 385 GB of 512 GB |
| the stats job on 4 nodes | 100.6 min | 92.5 min |
| &nbsp;&nbsp;trackstats, identifymcs, matchpf, robustmcs | 36.4, 2.8, 15.4, 0.2 min | 33.2, 2.3, 13.4, 0.2 min |
| &nbsp;&nbsp;mapfeature, speed | 11.5, 7.4 min | 10.8, 6.8 min |
| &nbsp;&nbsp;dense netCDF file, rain maps, HEALPix masks | 7.5, 3.8, 12.4 min | 7.3, 3.9, 11.9 min |
| &nbsp;&nbsp;setup and the rest | 3.1 min | 2.7 min |
| queue: first to last start of the 20 track jobs; wait of the stats job after the last of them | 12.2 h; 36 min | 21.6 h; 36 min |
| tracks, Tb MCSs, robust MCSs | 5,545,589; 118,312; 93,118 | 4,957,361; 110,890; 91,913 |
| raw files read, remapped files written | 2.80 TB, 123 GB (8.8 MB per hour) | 2.80 TB, 122 GB |
| tracking, pixel-level files, statistics (`root_path`) | 533 GB, 545 GB, 4.8 GB | 527 GB, 537 GB, 4.5 GB |

- **The remap step is 2 % of the node-hours** (0.35 and 0.31 node-hours over the 20 months): about one minute per month (39 - 87 s of `ncremap` with up to 32 processes, one per raw file, plus the check of the input
  times), against 25 minutes of idfeature. The pilot month (63 s) predicted this. **idfeature is half of all node-hours** (51 and 52 %).
- **Every hour was remapped once and tracked**: 13,921 input files, cloudid files and pixel-level files, no frame skipped, no missing value and no field of zeros in the remapped files. The 19 hours at the seams of two months belong to the jobs of both
  months: 14 (P0K) and 13 (P4K) of them were there already when the second job came to them and were not made again; the others were made by both jobs (they ran at the same
  time, from the same raw file with the same weights).
- **One failed attempt in each run.** The track job of March 2020 stopped in the input check after 35 s (P0K) and 32 s (P4K): the first hour of 1 March of a noleap run is in the raw file of 28 February, which the step did not open. Fixed in 19a3373 (the step now looks two days before the period); the job was submitted again, and the stats job that waited for it was cancelled before it started
  and submitted again. **When jobs are submitted again with `--jobs`, check the dependency of the new stats job** (`squeue -o "%i %j %E"`): the generator makes it wait only for the jobs that it submits in that call,
  so track jobs of the first submission that have not finished yet are not in it. In P0K the dependency was set by hand (`scontrol update JobId=<stats> Dependency=afterok:<all unfinished track jobs>`).
- **Dask**: no worker removed or killed, no worker at its memory limit, no failed gather. The stats jobs logged 1,329 and 1,101 `Event loop was unresponsive` lines (INFO; tasks that hold the GIL for a few seconds)
  and the track jobs 10 and 11 renewals of a file lock that came late (the same harmless messages as in the IMERG campaign, [performance_tbpf.md](performance_tbpf.md#dask-health)).
- **Settings.** `--track-time 01:00:00` is enough for a month (the longest took 35 min); the stats job of 19 months with the dense file, the rain maps and the HEALPix masks took 1.5 - 1.7 h on 4 nodes, so
  ask for `03:00:00` (2 h would leave a factor of 1.2).

### A new model data set

The steps for model output on a grid that has not been tracked before. Copy the template that is closest ([config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml) for E3SM / SCREAM output on the cubed sphere) and go through them in order:

1. **The raw files.** All the variables must be in the same files (one history stream). `ncdump -h` of one file: the names and units of OLR and precipitation, the time coordinate and its calendar
   (`noleap` for E3SM and SCREAM: set `calendar: noleap`, [Leap years](#leap-years-and-the-calendar-of-the-data)). `input_pattern` with `%Y`, `%m`, `%d` opens only the files near the period of a job
   (its days, two days more before it and one after: the first hour of 1 March of a noleap run can be in the file of 28 February); which hours a file holds is read from its time coordinate.
2. **The grids.** `src_grid_file`: the SCRIP file of the model grid (the E3SM grids on Perlmutter: `/global/cfs/cdirs/e3sm/mapping/grids/`, e.g. `ne1024pg2_scrip_20221011.nc`). `dst_grid_file`: a file with
   1-D `lat` and `lon` of the tracking grid; the land mask of the tracking (`landmask_filename`) is enough, and the remapped files then have the grid of the land mask.
3. **The variables.** `out` is the name in the remapped files, so `olr_varname` and `pcp_varname` are the `out` names; `expr` a raw variable or a sum (`PRECC+PRECL`). `pcp_convert_factor`
   converts the raw unit to mm/h (`3600000.0` for m/s, `3600.0` for kg m-2 s-1). With `pack: int32` every variable needs a `scale_factor`: the step stops if a value does not fit, and the scale factor is the
   precision (0.01 W/m2; 1.0e-10 m/s = 0.00036 mm/h). `mask_all_zero: True` for precipitation if the first hour of the run is all zeros (a run that starts from rest).
4. **The weights.** The generator writes a `weights` job if the map file is not in `map_dir`. For a grid of millions of cells the serial ESMF fails ([Very large grids](#the-remap-step)): set
   `weight_env_script` and `weight_command_prefix` as in the template. By hand, on a compute node: `python -m pyflextrkr.remap_driver make-weights config.yml`.
5. **A pilot of a few days.** A config with the dates of 2-3 days and only `run_remap` and `run_idfeature` on, run on one node. Look at `remap_report.json` (the ranges of the values, the times with a field of
   zeros, missing values), and at one remapped field next to the raw one.
6. **The campaign.** The generator with `--raw-dir`, `--input-dir` (where the remapped files are written: about 8.7 MB per hour at 0.1 degree 60S-60N with `int32`, 6.3 GB per month), `--root-path`,
   `--pin-code` and `--profile-dir`. Read the printed check of the raw files; when it says complete, the same command with `--submit`.

### Why `conserve`: the measured effect of the method

OLR and precipitation are fluxes, and the method of the remapping changes the precipitation features. September 2019 of SCREAMv1 Cess2 P4K (ne1024pg2, 721 hours) was remapped to 0.1 degree twice and
tracked twice with the same config: with this step (`conserve`: every 0.1 degree pixel is the area mean of the model cells inside it), and with the method of the first tracking of the Cess2 P0K run
(Delaunay interpolation to HEALPix zoom 9, the weighted mean of the 3 nearest model cells, then the HEALPix cell nearest to every 0.1 degree pixel). 60S-60N, difference of the second from the first (2026-12-04):

| quantity | `conserve` | Delaunay + nearest | difference |
|---|---|---|---|
| mean rain [mm/day] | 3.571 | 3.571 | 0.0 % |
| mean OLR [W/m2] | 258.93 | 258.93 | 0.0 % |
| area with rain > 2 mm/h [%] | 1.42 | 1.34 | -5.5 % |
| share of the rain from > 10 mm/h [%] | 45.1 | 49.7 | +10.2 % |
| P99 of the wet pixels (> 0.1 mm/h) [mm/h] | 28.7 | 33.7 | +17.5 % |
| P99.9 of the wet pixels [mm/h] | 60.6 | 70.4 | +16.1 % |
| number of robust MCSs | 4,581 | 4,596 | +0.3 % |
| area of the largest PF of a robust MCS [km2] | 13,530 | 12,192 | -9.9 % |
| mean rain rate of the largest PF [mm/h] | 11.26 | 12.42 | +10.3 % |
| rain volume of a robust MCS [km2 mm/h] | 337,195 | 339,688 | +0.7 % |
| speed of a robust MCS [m/s] | 11.90 | 12.58 | +5.7 % |
| MCS share of the precipitation [%] | 48.2 | 48.5 | +0.6 % |

The means and totals agree within 1 %. The interpolated fields keep the point values of the 3 km grid, so their rain is more intense and their PFs smaller. The rain rates, PF sizes and speeds of two
data sets can therefore only be compared when both were remapped with the same method; `conserve` is the default.

## Missing Tb pixels

Satellite Tb has gaps of one or a few pixels, and they would cut holes into the cold cloud shields. `idfeature` fills them before it finds the clouds (`fill_missing_median` in
[idclouds_tbpf.py](../pyflextrkr/idclouds_tbpf.py)):

1. Tb outside `absolutetb_threshs` becomes missing, so unphysical values are replaced too and never enter a median.
2. Every missing pixel gets the **median of the valid pixels** in a window of `medfiltsize` x `medfiltsize` pixels around it (default 5). Missing pixels in the window are left out, not counted as a number. The outside of the
   domain is also missing, so the window only gets smaller at the edges.
3. Pixels with a valid Tb do not change. All medians come from the original field, so a filled pixel is never used to fill another one.
4. A pixel stays missing only if its window has no valid pixel: a gap closes by 2 pixels from its edge with the default window, and its inside stays missing.
5. The frame is skipped if the missing fraction that is left is not below `miss_thresh`.

Example, with the center pixel missing (`-` is missing). The median of the 18 valid pixels is 227 K:

```text
231 229  -  226 225
230  -  227  -  224
229 228 [-] 225  -
230  -  226 224 223
231 229 227  -  222
```

**What was wrong before.** The earlier code took the median with `scipy.signal.medfilt2d`, whose result is undefined when a window contains NaN, because NaN does not sort like a number. In the example it gives 229 K. It often
returned NaN although most of the window was valid, which left the scattered missing pixels in the output.

Test with 24 hours of the MergedIR Tb over the US, spread over 2021 (2.2 % of the pixels are missing). For the error, valid pixels were hidden in the same pattern as the real gaps and compared with their true Tb:

| | median of the valid pixels | `medfilt2d` before |
|---|---|---|
| missing pixels that stay missing | 0 % | 23 % |
| hidden pixels that are not filled | 0 % | 30 % |
| mean absolute error of the filled pixels | 1.9 K | 2.1 K |
| mean error | +0.1 K | 0.0 K |

The largest errors are at sharp cloud edges, where no median can know the missing value. The change affects every Tb-based tracking with missing pixels, so a rerun gives slightly different clouds than an older run. Data without
missing pixels, such as most model output, give the same result as before.

## Reading the outputs

`pyflextrkr.rowstats.load_trackstats` is a drop-in for `xarray.open_dataset` on the statistics files: the same call reads a dense netCDF file and a row folder (and the `.nc` name of a
file that only exists as a row folder). The format and the guarantees are in [rowstats.md](rowstats.md); the translation of Xarray analyses to Pandas on the row tables (a cheat sheet, recipes, and a notebook that repeats
the Xarray demo with Pandas) is [rowstats_pandas.md](rowstats_pandas.md).

To see what is in the files without Python, use the command `rowsdump` ([rowstats.md](rowstats.md#quick-look-from-the-command-line)): `rowsdump config.yml` lists the statistics files of a
config by step, `rowsdump config.yml --step final` shows the dimensions, variables, units and global attributes of the final one.

```python
from pyflextrkr.rowstats import load_trackstats, RowStats, stats_exists
path = f"{stats}/mcs_tracks_robust_20090101.0000_20100101.0000.nc"        # the .rows folder is found by the same name
stats_exists(path)                                                         # True for the .nc file or the .rows folder
ds = load_trackstats(path, variables=["pf_area", "ccs_area"], tracks=[0, 1, 2])   # a dense Dataset of these tracks and variables
rs = RowStats.open(path[:-3] + ".rows")                                    # lazy access
rs["track_duration"]                                                       # one value per track
rs["pf_area"][5]                                                           # the PF areas of track 5: [duration, nmaxpf]
rs.to_pandas("entries", variables=["ccs_area", "total_rain"])              # one row per (track, time)
```

The PF statistics ([tracks, times, nmaxpf]: `pf_area`, `pf_majoraxis`, `pf_rainrate`, ...) are stored as the columns `pf_area__0`, `pf_area__1`, ... of the entries table, one per
precipitation feature (`vars_entry3d` in `meta.json`); `rs["pf_area"]` is a ragged array with the trailing dimension, `load_trackstats` and `write_dense_netcdf` give the dense array back.
**The dense file of the final statistics is written by the run** (step `dense_netcdf`, after `speed`, on by default with `stats_format: rows`): `stats/mcs_tracks_final_<dates>.nc`, the file of the old pipeline (same dimensions, variable names, dtypes,
fill values and attributes; [rowstats.md](rowstats.md#dense-netcdf-from-row-tables)). `run_dense_netcdf: False` leaves it out; `dense_netcdf_block_tracks` and `dense_netcdf_variables` are the memory of the conversion and the variables to write
([config keys](#config-keys-of-this-work)). It is written under a temporary name and renamed when complete, so a job that is killed never leaves a file that looks finished. It is a serial step (one process, one core): the other nodes of a stats job
wait for it, and it took 26 s for the E3SM year and 128 s for the IMERG year ([performance_tbpf.md](performance_tbpf.md)).

### Dense netCDF files of the other statistics

The other statistics files (`mcs_tracks_`, `mcs_tracks_pf_`, `mcs_tracks_robust_`) stay row folders; write a dense netCDF file of any of them with the function that the step uses. The file gets the name of the old step (the folder
name with `.rows` replaced by `.nc`, next to it), or the name you give, and has the layout of the old file:

```python
import numpy as np
from pyflextrkr.rowstats import RowStats, write_dense_netcdf

stats = "/path/to/root_path/stats"                  # the stats folder of the run

# The robust MCSs (the same tracks as the final file, without the speed): mcs_tracks_robust_<dates>.nc next to the folder, 4000 tracks built at a time
write_dense_netcdf(f"{stats}/mcs_tracks_robust_20090101.0000_20100101.0000.rows", block_tracks=4000)

# A file with many tracks (mcs_tracks_ and mcs_tracks_pf_ hold every Tb MCS): write the tracks and the variables that you need, to a file of your own
rs = RowStats.open(f"{stats}/mcs_tracks_pf_20090101.0000_20100101.0000.rows")
long_lived = np.nonzero(rs["track_duration"] >= 12)[0]                       # track numbers (0-based row of the track)
write_dense_netcdf(f"{stats}/mcs_tracks_pf_20090101.0000_20100101.0000.rows", outfile=f"{stats}/mcs_pf_long_lived.nc",
                   tracks=long_lived, variables=["total_rain", "pf_area"], block_tracks=4000, overwrite=True)
```

The command line does the same (`python runscripts/convert_stats.py to-dense mcs_tracks_robust_X.rows`, `--select is_mcs=1 --variables area majoraxis`). The result does not depend on the block size, and an existing file is an error unless
`overwrite=True`. **The size follows the arrays, not the data**: tracks x 400 times (x 50 merge / split slots for those variables) of every variable.
Measured on the E3SM 2009 files (one Perlmutter CPU node, one Python process, `block_tracks=4000`; [performance_tbpf.md](performance_tbpf.md) has the IMERG year and where the time goes):

| statistics file | tracks | time | dense file | peak memory |
|---|---|---|---|---|
| `mcs_tracks_robust_` | 7,608 | 24 s | 0.09 GB | 4.2 GB |
| `mcs_tracks_final_` (the step) | 7,608 | 26 s | 0.10 GB | 4.4 GB |
| `mcs_tracks_` (every Tb MCS) | 89,464 | 165 s | 0.28 GB | 6.7 GB |
| `mcs_tracks_pf_` (every Tb MCS with the PF statistics) | 89,464 | 245 s | 0.61 GB | 6.7 GB |
| the example above: `mcs_tracks_pf_`, 48,117 tracks of 12 hours or more, `total_rain` and `pf_area` | 48,117 | 60 s | 0.07 GB | |

The time follows the dense arrays that are written (tracks x 400 times, and 50 merge / split slots for the merge and split variables), which are mostly empty: it is the compression and writing, not the reading of the rows.

## Rain maps and the accumulation along the tracks

Two optional steps after `speed` (flags of the config; the generator takes them from the template unless `--rainmap` / `--trackpcp` say otherwise).

**`run_rainmap` (on in the template): monthly maps.** For every calendar month of the period, from the pixel-level files of the MCSs: `precipitation` (total, mm), `mcs_precipitation` (inside the
cold cloud shield of the MCSs, `cloudtracknumber`), `mcs_cloud_count` (hours with an MCS cloud shield at the pixel), `mcs_precipitation_count` (hours with an MCS precipitation feature,
`pcptracknumber`) and `ntimes`, in `stats/monthly/mcs_rainmap_<YYYYMM>.nc` (`rainmap_outdir` moves them). It is the calculation of
[calc_tbpf_mcs_monthly_rainmap.py](../Analysis/calc_tbpf_mcs_monthly_rainmap.py) (the same variables, values and attributes for hourly data: a test compares the files), as a step of the run, so a year of 12 months runs in the stats job.

*Time step.* Each pixel-level file stands for one time step of `datatimeresolution` hours: the sums over the files are multiplied by it, so the totals are in mm and the counts in hours
for any time step (for hourly data the factor is 1). The step stops if the files of a month are not `datatimeresolution` apart (the median spacing of the times in their names), if the
key is missing, or if the precipitation of the files is not a rate per hour (mm/h): a wrong time step cannot scale the maps silently. Every file has the attributes
`time_resolution_hour` and `time_coverage` (the fraction of the time steps of the calendar month that have a file).

*Which months.* A month gets a file if the period touches it, except a last month that the period covers for less than `monthly_min_coverage` (default 0.8) when the period also
has at least one complete month: e.g. the 30 minutes of January 2010 at the end of the 2009 campaign of the IMERG files (`--seam-offset-minutes 30`), or a run that stops on 15 June.
A first month that starts late and a short period without a complete month (a test of a few days) keep all their months. Missing files inside a month do not count against it:
see `time_coverage`. The class maps of `trackpcp` by month follow the same months.

With a Dask client every pixel-level file is read by a task of its own (opened and closed inside the task, so all the workers read) and the maps are written by the main process. The script of
`Analysis/` opens the files lazily in the main process and lets the workers write the file; under a distributed client that leaves the netCDF lock of a worker locked now and then (xarray's
`CombinedLock.acquire(blocking=False)` is not all-or-nothing, and the garbage collection of a file manager calls it), and the next read of that worker waits for ever: the step hung in about
every second month of the 2019 IMERG year ([performance_tbpf.md](performance_tbpf.md)). The files of both ways are identical (tests; E3SM 2009 and IMERG 2019: all 23 monthly files equal bit by bit).

**`run_trackpcp` (off in the template): the precipitation of every MCS at every pixel, over its life.** This is step 2 of the track-matched precipitation of the radar pipeline
([track_precipitation.md](track_precipitation.md)) for Tb+PF: for every robust MCS, the precipitation of the hours at the pixels of its cloud shield mask (`cloudtracknumber`: the merging and
splitting small clouds are in the mask, one owner per pixel and hour), summed over its life. The precipitation is the `precipitation` of the pixel-level files of the run itself
(`trackpcp_data_path: null`), so no second copy of the data is read; the settings for hourly data are in the template (`trackpcp_time_match: nearest`, `trackpcp_window_sec: 3600`, no class
variable, no convective split, `trackpcp_steps: [2]`). The outputs, in `stats/` (`trackpcp_outdir` moves them):

| file | content |
|---|---|
| `trackpcp_pixels_<dates>.parquet` | one row per track and pixel: `track_number`, `pix_index` (`iy * nx + ix`), `accum_mm` (the depth over the life of the track), `rate_mm_day`, `max_1h_mm`, `n_windows` |
| `trackpcp_metrics_<dates>.parquet` | one row per track: the largest accumulation, the volume, the swath area, the areas above the thresholds, the largest connected region above `trackpcp_cluster_thresh_mm`, the local box depth and rate (`trackpcp_box_km`) |
| `trackpcp_grid.nc` | latitude and longitude of the grid |

```python
import pyarrow.parquet as pq
from pyflextrkr.trackpcp_driver import track_pixels_to_map
table = pq.read_table(f"{stats}/trackpcp_pixels_20090101.0000_20100101.0000.parquet", filters=[("track_number", "==", 123)])
accum = track_pixels_to_map(table.to_pandas(), 123, 1200, 3600)            # a [ny, nx] map of the accumulated rain of MCS 123 (NaN outside its swath)
```

The pixel table has one row per (MCS, pixel); it is why the step is off by default. The accumulated rain of all the MCSs at a pixel equals `mcs_precipitation` of the rain maps of the same
period (every pixel has one track number per hour), which is a check of both; [how to read the tables](#reading-the-trackpcp-tables) has the check (the year of E3SM 2009 agrees to 5e-8 of the total).

### Reading the trackpcp tables

`track_number` in the two tables is the number of the robust MCS: its row (+ 1) in the robust-MCS statistics `mcs_tracks_robust_<dates>.rows` and the value of `cloudtracknumber` in the pixel-level files; both tables
are sorted by it. The numbers here are those of the E3SM ne120 year 2009 (7,608 MCSs, 102.9 million pixel rows, 0.86 GB); the IMERG 2019 year has 41,501 MCSs and 243 million rows (2.4 GB).

**The pixel table** (`trackpcp_pixels_<dates>.parquet`): one row per MCS and pixel; zstd, row groups of 1 million rows.

| column | type | meaning |
|---|---|---|
| `track_number` | int32 | the robust MCS |
| `pix_index` | int32 | `iy * nx + ix` on the tracking grid (row-major); `grid_ny` and `grid_nx` are in the metadata of the file, the latitude and longitude of the pixels in `trackpcp_grid.nc` (`latitude[y, x]`, `longitude[y, x]`) |
| `accum_mm` | float32 | the rain at the pixel over the life of the MCS [mm]: the sum, over the hours in which the pixel is in the cloud-shield mask of the MCS (one owner per pixel and hour), of the rain rate times the window (`trackpcp_window_sec`, 1 h) |
| `rate_mm_day` | float32 | `accum_mm` divided by the life of the MCS in days |
| `max_1h_mm` | float32 | the largest depth of one window at the pixel |
| `n_windows` | int16 | the number of windows in which the pixel was in the mask of the MCS |

**The metrics table** (`trackpcp_metrics_<dates>.parquet`) is the summary of the pixel map of each MCS: one row per MCS, 20 columns, 1 MB. Use it to find the MCSs you want (the largest, the most intense, a region and a season), then read only their pixels.

| column | unit | meaning |
|---|---|---|
| `track_number` | | the robust MCS |
| `accum_max_mm` | mm | the largest `accum_mm` of the MCS |
| `accum_vol_1e6m3` | 10^6 m3 | the rain volume over its life: the sum of `accum_mm` x pixel area |
| `swath_area_km2` | km2 | the area the MCS covered (all its pixels) |
| `area_ge25mm_km2`, `area_ge50mm_km2`, `area_ge100mm_km2` | km2 | the area with `accum_mm` of at least 25, 50 and 100 mm (`trackpcp_accum_thresholds_mm`) |
| `local_depth_mm_30km`, `_50km`, `_90km` | mm | the largest mean `accum_mm` in a box of 3 x 3, 5 x 5 and 9 x 9 pixels (`trackpcp_box_km`, 0.1 degree pixels; pixels of the box outside the swath count as 0). With `area_method: latlon` the box is L km wide in x and y at the track's latitude (more pixels in x away from the equator, see [area_method_latlon.md](area_method_latlon.md)) |
| `local_rate_mm_h_30km`, `_50km`, `_90km` | mm/h | the largest box mean of the hourly rain rate in any hour of the life (the same boxes) |
| `cluster_area_km2`, `cluster_vol_1e6m3` | km2, 10^6 m3 | of the connected regions with `accum_mm` of at least `trackpcp_cluster_thresh_mm` (50 mm), the one with the largest volume: its area and its volume (0 if no pixel reaches it) |
| `start_time`, `end_time` | s | the first and the last time of the track (seconds since 1970-01-01 UTC) |
| `duration_h` | h | `end_time` minus `start_time`, plus one data interval |
| `start_lon`, `start_lat` | degree | the mean position (`meanlon`, `meanlat` of the statistics) at the first time |

**Loading them quickly.** Parquet is columnar and the pixel table is sorted by `track_number` with the minimum and maximum of every row group in the footer: read only the columns you need (`columns=`), ask for the MCSs you need
(`filters=`: the row groups that cannot hold them are not read), and add up with `np.bincount`. The snippet is the one that was run on the E3SM files on a compute node (the whole file takes 10 s; the times in its comments are measured there):

```python
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

root = "/path/to/ne120_remap_0.1deg/mcs_tbpf/2009"           # root_path of the run
stats = f"{root}/stats"                                                         # trackpcp_outdir (default: stats_outpath)
tag = "20090101.0000_20100101.0000"                                             # <startdate>_<enddate> of the run
pix_file = f"{stats}/trackpcp_pixels_{tag}.parquet"
met_file = f"{stats}/trackpcp_metrics_{tag}.parquet"

# The metrics: one row per robust MCS (7,608 rows x 20 columns, 1 MB): read the whole file
metrics = pd.read_parquet(met_file)
top = metrics.nlargest(10, "accum_vol_1e6m3")             # the ten MCSs with the largest rain volume [10^6 m3]

# The pixels of one MCS. The file is sorted by track_number in row groups of 1 million rows with the minimum and maximum in the footer, so
# a filter reads only the row groups that can hold the track (0.05 s)
track = int(top["track_number"].iloc[0])                  # track_number: the robust MCS (row + 1 of the robust-MCS statistics)
rows = pd.read_parquet(pix_file, filters=[("track_number", "==", track)])

# pix_index = iy * nx + ix on the tracking grid: the shape of the grid is in the metadata of the file, latitude and longitude in trackpcp_grid.nc
meta = pq.ParquetFile(pix_file).schema_arrow.metadata
ny, nx = int(meta[b"grid_ny"]), int(meta[b"grid_nx"])
iy, ix = np.divmod(rows["pix_index"].to_numpy(), nx)
grid = xr.open_dataset(f"{stats}/trackpcp_grid.nc")
rows["lat"], rows["lon"] = grid["latitude"].values[iy, ix], grid["longitude"].values[iy, ix]
accum = np.full(ny * nx, np.nan, dtype=np.float32)
accum[rows["pix_index"].to_numpy()] = rows["accum_mm"].to_numpy()
accum = accum.reshape(ny, nx)                             # [ny, nx] map of the rain of this MCS over its life [mm], NaN outside its swath

# Select MCSs with the metrics (small), then read only their pixels (42 MCSs, 2.4 million rows: 1.2 s)
ids = metrics.loc[metrics["accum_max_mm"] > 500, "track_number"].tolist()
selected = pd.read_parquet(pix_file, filters=[("track_number", "in", ids)])

# All rows, only the two columns that are needed (the other four are not read: 102.9 million rows, 0.8 GB, 1.4 s), and the rain of all the MCSs at
# every pixel over the year [mm] (0.4 s)
pix = pd.read_parquet(pix_file, columns=["pix_index", "accum_mm"])
year = np.bincount(pix["pix_index"].to_numpy(), weights=pix["accum_mm"].to_numpy(), minlength=ny * nx).reshape(ny, nx)

# The same without holding the table in memory (the IMERG file has 243 million rows): add up batch by batch
year_batches = np.zeros(ny * nx)
for batch in pq.ParquetFile(pix_file).iter_batches(columns=["pix_index", "accum_mm"], batch_size=5_000_000):
    year_batches += np.bincount(batch["pix_index"].to_numpy(), weights=batch["accum_mm"].to_numpy(), minlength=ny * nx)

# The statistics of the same MCSs from the robust-MCS row tables (tracks = 0-based rows = track_number - 1; only these tracks are built)
from pyflextrkr.rowstats import load_trackstats
robust = load_trackstats(f"{stats}/mcs_tracks_robust_{tag}.nc", tracks=np.array(ids) - 1, variables=["base_time", "meanlon", "meanlat"],
                         fragments=False, mask_and_scale=False, decode_times=False)

# A check: the rain of all the MCSs equals mcs_precipitation of the rain maps. The period of the run ends with the first hour of the next year
# (the last pixel-level file), which the monthly maps of the year do not hold: add it
maps = sum(xr.open_dataset(f)["mcs_precipitation"].values[0] for f in sorted(glob.glob(f"{stats}/monthly/mcs_rainmap_2009*.nc")))
with xr.open_dataset(sorted(glob.glob(f"{root}/mcstracking/*/mcstrack_*.nc"))[-1]) as last_hour:
    maps = maps + np.nan_to_num(last_hour["precipitation"].where(last_hour["cloudtracknumber"] > 0).values[0])
print("largest difference between the rain of the MCSs and the maps [mm]:", float(np.abs(year - maps).max()))
```

The metrics table is small enough to read whole; the pixel table of the IMERG year has 243 million rows (about 2 GB for two columns), so read it by filter or by batch there.

**Two runs of the step are equal to float32 rounding, not bit by bit.** The depth of a pixel is a float32 sum over the hours of the MCS, added in the order in which the windows finish, so the same step on another number of nodes gives the same rows and keys and depths that differ in the last digit (at most
3.1e-7 relative: 7 % of the E3SM depths). The columns that count pixels above a threshold (`area_ge25mm_km2`, `area_ge50mm_km2`, `area_ge100mm_km2`) and the cluster of 50 mm (`cluster_area_km2`) can change for an MCS that has a pixel exactly at the threshold: in the IMERG year (many depths are exactly 25.0,
50.0 or 100.0 mm) 833 / 242 / 36 pixels of 243 million fell on the other side between a 1-node and a 4-node run, which changed the area above the threshold of 771 / 233 / 36 MCSs of 41,501 and the cluster area of 107; the E3SM runs had no such change ([performance_tbpf.md](performance_tbpf.md)).
Compare a threshold column of two runs with a tolerance, not for equality. The rain of the MCSs and the rain maps differ in the one hour that the check adds:
the year of the pixel table is 0.015 % above the sum of the 12 monthly maps until the last pixel-level file of the period (the first hour of the next year) is added, and then the two agree to 5e-8 of the total (0.0014 mm at most, float32 rounding).

## Config keys of this work

| key | default in the template | meaning |
|---|---|---|
| `robustmcs_definition` | `mcsmip` (required, no default in the code) | the robust MCS definition, `mcsmip` or `feng21` |
| `stats_format` | `rows` (code default `dense`) | `rows`: the statistics of identifymcs, matchpf, robustmcs, speed are Parquet row folders; `dense`: the netCDF files of the old steps |
| `verify_step_outputs` | `True` | after every step its outputs are checked; the run stops with exit code 1 if they are not complete |
| `skip_completed_steps` | `False` | `True`: a step whose outputs are complete is not run again (the steps after the first one that runs always run); submit the same script again to continue |
| `step_profile_dir` | `null` | a folder: ledger of wall time, CPU and memory per step |
| `trackstats_dense_netcdf` | `0` | `1` also writes the dense `trackstats_*.nc` (not needed by the MCS steps) |
| `run_idfeature` ... `run_speed` | all `True` | which steps run (the generator sets them per job) |
| `run_dense_netcdf` | `True` (a config without the key: on for `stats_format: rows` in the run that does `speed`) | the dense netCDF file of the final statistics, `stats/mcs_tracks_final_<dates>.nc`: the file that most users and the old pipeline expect; the step after `speed` |
| `dense_netcdf_block_tracks`, `dense_netcdf_variables` | `4000`, `null` | tracks built and written at a time (the memory of the step: 6.5 GB for the IMERG year; the time does not depend on it) and the `[tracks, times]` variables to write (`null` = all) |
| `run_rainmap`, `run_trackpcp` | `True`, `False` | the optional steps after `speed` |
| `run_trajectory`, `speed_ccs` | `True` (a config without the key: off), `False` | smooth trajectories after `speed`; `speed_ccs: True`: `speed` also measures the movement of the cloud shield (`ccs_movement_*`), which the trajectory of the cloud uses ([Smooth trajectories](trajectory.md)) |
| `monthly_min_coverage` | `0.8` (not in the template) | the share of a calendar month that the period must cover for its last month to get a monthly rain map or class map ([Rain maps](#rain-maps-and-the-accumulation-along-the-tracks)); `0` keeps every month |
| `speed_max_nan_pair_fraction` | `0.05` (a config without the key or with `null`: 0.05) | the largest share of the measured feature pairs (a track in two pixel files) that may have no measurable movement before `speed` stops with an error. A pair has none when the track occupies a single row or column of the grid in both files (empty bounding box) or when the largest values of the correlation map are tied (no pixel above its 99.5 % quantile, e.g. a field that is constant over blocks of pixels, as in the E3SM output regridded from 25 / 100 km): no correlation peak, its movement is NaN, it is logged, and the counts are the attributes `speed_pairs_measured` and `speed_pairs_without_movement` of the final statistics (and of the dense file). `0`: stop if any pair has none; `1`: never stop; a value outside 0 - 1 stops the step at its start. Before this key such a pair stopped the step with an `IndexError` (np.quantile of the empty correlation map). The tied maximum was a silent case before 2026-11-17: the pair got a huge lag (cast of NaN to int) that `max_speed_thresh` removed and the filter interpolated, with a direction of exactly 45 degrees (0.05 % of the measured pairs in the E3SM ne30 year at 2 mm/h, none at 10 mm/h) |
| `run_remap`, `remap` | `False`, a block | remap the raw model output first ([The remap step](#the-remap-step)) |
| `run_preprocess`, `run_remap_healpix`, `run_regrid_mask` | `False` | the optional steps of the WRF and HEALPix workflows (no output check: they run when their flag is on and are never skipped) |
| `medfiltsize`, `absolutetb_threshs` | `5`, `[160, 330]` | window [pixels] of the median that fills missing Tb, and the valid range of Tb [K] ([Missing Tb pixels](#missing-tb-pixels)) |
| `miss_thresh` | `0.4` | frames with a missing fraction above it are skipped (no cloudid file) |
| `calendar` | `noleap` (E3SM template), `standard` (IMERG template); no key or `null` = `standard` | the calendar of the data ([Leap years](#leap-years-and-the-calendar-of-the-data)): `noleap` for a model without a 29 February; any other value stops the run at the start |

## Restarting a job that ran out of time or failed

Every step has a flag in the config and finished steps keep their files. **Without editing the flags:** with `skip_completed_steps: True` in the config, a step whose outputs are complete (checked from
the files, below) is not run again, and every step after the first one that runs runs in any case; submitting the same script again continues the job from the step that was not finished. With
`verify_step_outputs: True` (the default) the run stops with exit code 1 when a step did not make complete outputs. **By editing the flags:** copy the generated config, set the flags of the finished steps to
`False` and submit the script again. `run_mapfeature` needs the `mcs_tracks_robust_*` file of `run_robustmcs`; the run stops before the step with a message if it is not there.
The log of a job is `logs/log_<job name>_<job id>.log` (and `dask_scheduler_<job id>.log`, `dask_workers_<job id>.log` of a multi-node stats job): the job id is in the name, so a job that is submitted again keeps the log of
its first attempt; `submissions.jsonl` in the folder of the scripts lists every submission with its job id.

## Checks while the job runs

[step_outputs.py](../pyflextrkr/step_outputs.py) checks invariants computed from the inputs and the config after each step that ran (and, with `skip_completed_steps`, before a step to decide whether
to skip it):

| step | check |
|---|---|
| remap | the files listed in `remap_report.json` exist, and the report is of this period and these settings |
| idfeature | cloudid files plus the frames skipped by `miss_thresh` or `idclouds_hourly` are at least 95 % of the input files (a warning below 99.5 %); for the skip decision: all of them |
| tracksingle | a track file for every pair of consecutive existing cloudid files closer than `timegap` |
| gettracks | `tracknumbers` exists, its last file is the last cloudid file, more than one track number |
| trackstats | the sparse file has at least one track |
| identifymcs | `mcs_status`, `ccs_area`, `track_duration` exist, at least one MCS track |
| matchpf | `pf_area`, `total_rain`, `pf_npf` exist **and at least 95 % of the entries were matched to a cloudid file** (the fraction is in the message: a file that is complete in its variables and empty in its values must not pass on the exit code) |
| robustmcs | `pf_mcsstatus`, `pf_lifetime`, `track_duration` exist, at least one robust MCS track |
| mapfeature | one pixel file per cloudid file |
| speed | `movement_speed` has at least one finite value; with `speed_ccs: True`, `ccs_movement_speed` exists |
| dense_netcdf | the dense file opens and has the tracks and the times of the row folder (and the variables of `dense_netcdf_variables`); for the skip decision it must also be newer than the row tables |
| rainmap, trackpcp | the files of the step exist and are not empty (one rain map for every calendar month of the period that has pixel files) |

A frame skipped by `miss_thresh` has no cloudid file; `idfeature_driver` writes `idfeature_manifest.json` with the number of skipped frames (for `tb_pf` as for the radar pipeline), so the
skip decision counts them. A period in which no cloudid file has a feature has no tracks: trackstats writes an empty file, the checks pass with a warning and the later steps are skipped.

## What was tested

Everything is tested against what the old scripts give, and the stitched run against a continuous one. The tests are in `tests/`:

| test | what it shows |
|---|---|
| [test_identifymcs_tb_rows.py](../tests/test_identifymcs_tb_rows.py), [test_matchtbpf_rows.py](../tests/test_matchtbpf_rows.py), [test_robustmcs_rows.py](../tests/test_robustmcs_rows.py) | the row tables of each step equal what `dense_to_rows` makes of the dense file of the old step, on random tracks (merge and split slots including overflow, periodic boundary, missing PF, a 0 / 0 heavy rain ratio, a PF major axis exactly at the lifetime threshold), for both definitions |
| [test_rowstats_entry3d.py](../tests/test_rowstats_entry3d.py) | the [tracks, times, nmaxpf] variables round-trip exactly through the row tables |
| [test_rowsdump.py](../tests/test_rowsdump.py) | what `rowsdump` shows is what is in the row folder, for every input and option; the files of a config are those of the steps |
| [test_run_mcs_tbpf_unified.py](../tests/test_run_mcs_tbpf_unified.py) | the wiring of the run script, the start-up checks (the definition is required), exit codes |
| [test_dense_netcdf_driver.py](../tests/test_dense_netcdf_driver.py) | the dense file equals the dense file the rows were made from (every variable, dtype, fill value and attribute), the temporary name, the output check, the default of the flag and the place of the step |
| [test_rowstats_pandas_doc.py](../tests/test_rowstats_pandas_doc.py) | the code of [rowstats_pandas.md](rowstats_pandas.md) runs, and each Pandas command of its cheat sheet gives what the Xarray command gives on the dense file |
| [test_generate_tbpf_scripts.py](../tests/test_generate_tbpf_scripts.py) | the generator: months, seams, flags per job, links and stitching, tokens, dependencies, a stand-in `sbatch` |
| [test_rainmap_driver.py](../tests/test_rainmap_driver.py), [test_trackpcp_tbpf.py](../tests/test_trackpcp_tbpf.py) | the rain maps equal plain sums and the files of the old analysis script; the accumulation along the tracks equals a sum over the hours with plain loops |
| [test_tbpf_unified_demo.py](../tests/test_tbpf_unified_demo.py) | on four demo data sets (IMERG Tb + precipitation, IMERG V07B over the Sahel with both definitions, global IMERG with periodic boundaries): every cloudid, track, statistics and pixel file of the unified script equals that of the old script, for `stats_format: dense` and, as tables, for `rows`: 95 cloudid and track files, 7 statistics files and 48 pixel files per data set, no difference (the [trajectory](trajectory.md) variables, which the old scripts do not make, are expected in the final statistics of the unified script only) |
| [test_tbpf_stitch_demo.py](../tests/test_tbpf_stitch_demo.py) | on the demos: 2 or 3 chunks made and run with the generator's own scripts and stitched equal one continuous run, with and without periodic boundaries |
| [test_tbpf_e3sm_local.py](../tests/test_tbpf_e3sm_local.py) | the E3SM template on the real data (a compute node): 3 days of 2009 as three one-day periods with a stitched stats job equal one continuous job: 143 cloudid and track files, 6 statistics files, 72 pixel files, the monthly rain map and the `trackpcp` tables, no difference; the frame without OLR is skipped and counted |

The demo tests need the demo input and a compute node (`PYFLEXTRKR_TEST_DATA`, `PYFLEXTRKR_TEST_WORKDIR`, `PYFLEXTRKR_TEST_NPROCS`; see the head of each file). The comparison of two runs is
[tbpf_compare.py](../tests/tbpf_compare.py) (also a command: `python tests/tbpf_compare.py ROOT_A ROOT_B`).

## Recommended settings

**Measured: the E3SM data, the first 3 days of 2009.** 73 hourly files of 1200 x 3600, one Perlmutter CPU node, the 128 Dask workers of the template, `stats_format: rows`, rain maps and the accumulation
along the tracks on. All steps in one job (`--chunk-months 1`) took 2.1 min; as three one-day track jobs and one stitched stats job 3.1 min (the workers start four times). Both gave the same files
([What was tested](#what-was-tested)). One frame (01 UTC on 1 January, no OLR) is skipped; the run found 9,665 tracks, 719 Tb MCSs and 51 robust MCSs (`mcsmip`), and the PF statistics matched all 10,179
(track, time) entries. The step ledger of the run (`step_profile_dir`: wall time, CPU, memory of every step) gives:

| step | wall time | cores in use | peak memory of the job | largest worker |
|---|---|---|---|---|
| idfeature | 49.5 s | 57 | 95 GB | 1.35 GB |
| tracksingle | 9.1 s | 16 | 44 GB | 0.48 GB |
| gettracks | 3.5 s | 3 | 36 GB | 0.34 GB |
| trackstats | 11.4 s | 35 | 56 GB | 0.86 GB |
| identifymcs | 1.0 s | 4 | 37 GB | 0.34 GB |
| matchpf | 17.1 s | 61 | 65 GB | 0.75 GB |
| robustmcs | 0.6 s | 4 | 37 GB | 0.34 GB |
| mapfeature | 11.9 s | 45 | 133 GB | 1.79 GB |
| speed | 4.4 s | 43 | 39 GB | 0.35 GB |
| rainmap | 10.2 s | 11 | 45 GB | 0.41 GB |
| trackpcp | 5.9 s | 14 | 40 GB | 0.35 GB |
| all steps | 125 s | | | |

"Cores in use" is the CPU time of the step divided by its wall time. The memory of the job is that of its processes (the main process and the 128 workers, which hold about 0.3 GB each before they work);
a node has 512 GB. The largest worker needs less than 2 GB, so the 128 workers of the template fit with a large margin.

**Measured for a year (2026-11-14/15).** Two campaigns, E3SM ne120 2009 and IMERG V07B 2019 (8,760 hourly files of 1200 x 3600 each): 12 track jobs of one node, one stats job on 4 nodes (`--stats-nodes 4`, the multi-node
template) up to speed, and a post-processing job on 4 nodes for the rain maps and trackpcp. The track job took 8.9 - 11.8 min (E3SM) and 14.5 - 16.9 min (IMERG). The compute time of a year (the longest track job, then the stats job, then the
post-processing job, the dense netCDF file; queue waits are not counted) is 0.95 h for E3SM and 1.36 h for IMERG, 4.6 and 7.0 node-hours of work, and the stats job with its post steps and the dense file takes 0.75 h and 1.07 h (the projection below for one node: 2.1 h); the files are 211 and 251 GB.
[performance_tbpf.md](performance_tbpf.md) has the numbers of every step, the figures, and the hang of the rain-map step that the IMERG campaign found and that is fixed here.

**Projected for a year, before those campaigns.** A linear scaling of the measured times by the number of files (a month is 10 times, a year 122 times these 3 days) gives about 10 min per month for
the track job (idfeature, tracksingle, gettracks; measured: within 3 % for E3SM, 16 % faster for IMERG) and about 2.1 h for the stats job of a year on one node (trackstats to trackpcp, 63 s measured for 3 days; not run on one node at that size). The steps that depend on the number of tracks
rather than on the number of files do not grow faster: for a million tracks (the size of a global year, about 1.2 million) the benchmark
[benchmark_tbpf_rows_scale.py](../tests/benchmark_tbpf_rows_scale.py) measured `identifymcs_tb_rows` at 17 s and 1.1 GB, `robustmcs_rows` at 1 s per definition, where the dense `identifymcs_tb` needs 576 s and 15.2 GB
(the dense arrays are [MCS, longest track, `nmaxlinks`] and every MCS scans all tracks); the Tb row tables of that size are 12 MB. The files of a year: about 96 GB of cloudid and track files, 99 GB of pixel-level files and a
few GB of statistics, rain maps and `trackpcp` tables (the 3 days have 0.9 million (MCS, pixel) rows, 7 MB; a year would have 106 million rows, 0.9 GB), about 200 GB on `$SCRATCH`, which is purged: copy what you keep.

**What this gives for the settings** (all are options of the generator or keys of the template):

| setting | recommended | why |
|---|---|---|
| `nprocesses` | 128 (the template) | one worker per core of a CPU node; the largest worker needs 1.8 GB |
| `--stats-nodes` | 4 for a year | measured on E3SM: 0.51 h up to speed on 4 nodes (multi-node template, `run_parallel: 2`) and 0.22 h for the rain maps and trackpcp, against a projected 2.1 h for all on one node; mapfeature, speed and matchpf gain most from the nodes, trackstats, identifymcs, robustmcs and trackpcp little. The queue made the 4-node job wait 53 - 56 min: with one node the job starts earlier and takes longer |
| `--track-time` | `01:00:00` (default) | measured 8.9 - 11.8 min per month for E3SM and 14.5 - 16.9 min for IMERG; the default leaves a factor of 5 and 3.5. With the remap step (SCREAM Cess2, [two campaigns](#two-campaigns-with-the-step-screamv1-cess2-p0k-and-p4k)): 25 - 35 min, a factor of 1.7 |
| `--stats-time` | `02:00:00` with `--stats-nodes 4` for a year (the campaigns asked 4 h; the default `06:00:00` is for one node) | the stats steps with the rain maps, trackpcp and the dense file took 0.75 h (E3SM) and 1.07 h (IMERG): 2 h leaves a factor of 2.7 and 1.9. The 19 months of SCREAM Cess2 (more tracks, and the HEALPix masks) took 1.5 - 1.7 h: ask for `03:00:00` there |
| `--chunk-months` | 12 | one stats job per year; with row tables the length is not limited by memory |
| `run_dense_netcdf` | on (always, by default) | the dense file of the final statistics takes 0.4 min (E3SM) and 2.1 min (IMERG) on one core, 4.4 and 6.5 GB of memory with `dense_netcdf_block_tracks: 4000`; it is serial, so inside a 4-node stats job the other nodes wait for it (0.03 and 0.14 node-hours) |
| `run_rainmap` / `run_trackpcp` | on / off | the rain maps take 2.1 - 2.2 min for a year on 4 nodes (9 - 10 s a month) and about 3 min on one node; the accumulation along the tracks took 10.0 min (E3SM, 103 million (MCS, pixel) rows, 0.9 GB) and 20.8 min (IMERG, 243 million rows, 2.4 GB; the main process held 34 GB) on 4 nodes, and the same on one node (9.7 and 20.1 min): more nodes do not help, the main process is the bottleneck. It is off because its table grows with the number of MCS pixels (switch it on for a study of the rain of the tracks) |
| `skip_completed_steps` | `True` for a job that is submitted again | it continues from the step that did not finish ([Restarting a job](#restarting-a-job-that-ran-out-of-time-or-failed)) |
| `step_profile_dir` | a folder of your campaign | records the wall time, the CPU time and the memory of every step: the numbers for the next campaign's settings |

## Troubleshooting

| symptom | what to look at |
|---|---|
| the run stops at the start with `robustmcs_definition must be one of ...` | the key is missing or wrong, or a key of the definition is missing: the message lists both definitions and their keys |
| the job shows FAILED with `Step <name> did not make complete outputs` | the message says which invariant failed ([Checks](#checks-while-the-job-runs)); fix and submit again; with `skip_completed_steps: True` the finished steps are skipped |
| `Step identifymcs ended the run without making its outputs` | an old module called `sys.exit()` because it found nothing (no files, no MCS); the run now ends with exit code 1 |
| `No PF statistics: none of the cloudid files could be matched` | `matchpf` found no cloudid file for any MCS entry: the cloudid files of the period are missing or named differently from `cloudid_filebase` |
| `No MCS identified` or `No robust MCS found` (a warning, then the check fails) | the thresholds are not met in the period: look at `mcs_tb_area_thresh`, `mcs_tb_duration_thresh` and the PF criteria of the definition |
| a job that should have run stays PENDING with the reason `Dependency` | it waits for the jobs it needs ([How the jobs wait for each other](#how-the-jobs-wait-for-each-other)); `scontrol show job <id>` lists them |
| a job is PENDING with `DependencyNeverSatisfied`, or was CANCELLED without having run | a job it needed did not end COMPLETED 0:0: find it with `sacct`, fix it, submit it and the waiting job again (`--jobs`) |
| `Step gettracks did not make complete outputs: the last file of the track numbers is cloudid_YYYY0228_230000.nc, the last cloudid file is cloudid_YYYY0301_000000.nc` (an E3SM February) | an older code that has no `calendar` key; the model has no 29 February: set `calendar: noleap` and run the month again with `skip_completed_steps: False` (the track file of the pair 23:00 -> 00:00 is missing: [Leap years](#leap-years-and-the-calendar-of-the-data)) |
| the stitch step stops with `... share no cloudid file, so no pair links them` | the cloudid file of the seam is not in the window of the period that ends there: the time of the cloudid files is not the time in the names of the input files; use `--seam-offset-minutes` ([Seams](#seams-and-the-time-of-the-cloudid-files)) |
| the stitch step reports a mismatching cloudid file at a seam | the months do not share the first file of the next month: use the generator (the end date of a month is the start date of the next) |
| a script written for the dense files fails on `.rows` | read it with `load_trackstats` ([Reading the outputs](#reading-the-outputs)); pass `variables=` and `tracks=` for a year |
| the stats job on several nodes ends its per-file stage and then logs `Couldn't gather N keys` | the Dask communication timeouts are missing: the multi-node template has them (`DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=360s`, `...TCP=360s`) |
| a `CommClosedError ... heartbeat_worker` traceback after `Dask client shutdown complete.` | noise of the end of a run with many LocalCluster workers (a worker sends a heartbeat to the scheduler that just closed), the same as in the old scripts; the run is judged by its exit code and the `outputs verified` lines, not by this traceback |

## File index

| file | role |
|---|---|
| [runscripts/run_mcs_tbpf_unified.py](../runscripts/run_mcs_tbpf_unified.py) | the run script |
| [runscripts/link_period_folders.py](../runscripts/link_period_folders.py), [runscripts/stitch_tracknumbers.py](../runscripts/stitch_tracknumbers.py) | links to the files of the months in one folder, stitching of the track numbers |
| [config/generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py) | the generator of the configs and the Slurm scripts of a campaign |
| [config/config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) | the E3SM 0.1 degree config template |
| [config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml) | the config template of raw SCREAM output with the remap step (the example of the step) |
| [config/slurm_tbpf_mcstracking_track.sh](../config/slurm_tbpf_mcstracking_track.sh), [config/slurm_tbpf_mcstracking_stats_multinode.sh](../config/slurm_tbpf_mcstracking_stats_multinode.sh) | the Slurm templates |
| [pyflextrkr/remap_driver.py](../pyflextrkr/remap_driver.py) | the remap step: weights, remapping, packing, the check of the input times; the commands `make-weights` and `check-input` |
| [pyflextrkr/step_outputs.py](../pyflextrkr/step_outputs.py) | the checks of the step outputs, `run_step` |
| [pyflextrkr/identifymcs_tb_rows.py](../pyflextrkr/identifymcs_tb_rows.py), [pyflextrkr/matchtbpf_rows.py](../pyflextrkr/matchtbpf_rows.py), [pyflextrkr/robustmcs_rows.py](../pyflextrkr/robustmcs_rows.py) | the row-table versions of the Tb MCS, PF matching and robust MCS steps |
| [pyflextrkr/rowstats.py](../pyflextrkr/rowstats.py) | the row tables (with the small [tracks, times, n] variables) |
| [pyflextrkr/rowsdump.py](../pyflextrkr/rowsdump.py) | the command `rowsdump`: the header of the row tables, as `ncdump -h` |
| [pyflextrkr/dense_netcdf_driver.py](../pyflextrkr/dense_netcdf_driver.py) | the step that writes the dense netCDF file of the final statistics |
| [rowstats_pandas.md](rowstats_pandas.md), [Notebooks/demo_mcs_track_stats_rows_pandas.ipynb](../Notebooks/demo_mcs_track_stats_rows_pandas.ipynb) | Xarray to Pandas on the row tables: cheat sheet, recipes, and the notebook that repeats the Xarray demo |
| [pyflextrkr/rainmap_driver.py](../pyflextrkr/rainmap_driver.py), [pyflextrkr/trackpcp_driver.py](../pyflextrkr/trackpcp_driver.py) | the monthly rain maps, the accumulation along the tracks |
| [pyflextrkr/stitch_tracks.py](../pyflextrkr/stitch_tracks.py) | the stitching of the track numbers |
