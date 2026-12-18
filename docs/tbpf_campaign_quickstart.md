# Quick start: MCS tracking campaigns from Tb and precipitation

This page is the short way to track mesoscale convective systems (MCSs) from brightness temperature (Tb) or outgoing longwave radiation (OLR)
and precipitation over months or years with the campaign workflow: what you must fill in, the commands that write and submit the Slurm jobs, and
where the results go. The details are in [tbpf_mcs_workflow.md](tbpf_mcs_workflow.md).

- [Why use the campaign workflow](#why-use-the-campaign-workflow)
- [1. Pick a template](#1-pick-a-template)
- [2. What you fill in](#2-what-you-fill-in)
- [3. Write the jobs, read them, submit them](#3-write-the-jobs-read-them-submit-them)
- [4. Check the run and read the results](#4-check-the-run-and-read-the-results)
- [Example: a HEALPix Zarr store](#example-a-healpix-zarr-store)
- [Data that are not hourly](#data-that-are-not-hourly)
- [Further reading](#further-reading)

## Why use the campaign workflow

The campaign workflow runs the same tracking steps as the earlier `run_mcs_tbpf*.py` scripts, with the same results, but splits a long
period into jobs that are cheaper and faster on an HPC system:

```
one track job per month, all at the same time (1 node each)            one stats job per year (1 to 4 nodes)
  idfeature -> tracksingle -> gettracks                         ---->     stitch the months -> trackstats -> identifymcs -> matchpf
                                                                          -> robustmcs -> mapfeature -> speed -> dense netCDF file
                                                                          -> monthly rain maps (optional: precipitation along the tracks)
```

- **Faster and cheaper.** A year of global IMERG V07B (0.1 degree, hourly) took 0.93 h of compute time and 5.7 node-hours up to the final
  statistics (1.29 h and 7.2 node-hours with the rain maps and the precipitation along the tracks): 5.3 to 6.3 times faster and 2.2 to 6.9 times
  fewer node-hours than the earlier scripts, with identical tracks ([performance_tbpf.md](performance_tbpf.md)).
- **Months tracked side by side, joined without seams.** The track numbers of the months are stitched, so a system that crosses the end of a
  month is one track, exactly as in a single run of the whole period ([stitching.md](stitching.md)).
- **Compact statistics.** The track statistics are written as row tables (`stats_format: rows`, Parquet folders): a year of global tracks
  fits in memory on one node. The final statistics are also written as the usual dense netCDF file `mcs_tracks_final_<dates>.nc`, so existing
  analysis scripts work unchanged. Conversion tools go both ways ([rowstats.md](rowstats.md),
  [rowstats_pandas.md](rowstats_pandas.md)).
- **Safe to rerun.** Every step checks its outputs; a job that fails stops with a message that names the missing files, and a job submitted again
  continues from the step that did not finish (`skip_completed_steps: True`).
- **Optional products.** Monthly rain maps of all precipitation and MCS precipitation (on by default), and the precipitation of every MCS at every
  pixel over its life (off by default, [track_precipitation.md](track_precipitation.md)).

**Recommended for new runs.** One period on one node still works without the generator: `python runscripts/run_mcs_tbpf_unified.py config.yml`
runs the steps whose `run_<step>` flags are on ([One period](tbpf_mcs_workflow.md#one-period)). The earlier scripts remain for existing
workflows.

## 1. Pick a template

Copy the config template that is closest to your data. The capitalized words in it (`STARTDATE`, `ENDDATE`, `YEAR-MONTH`, `INPUT_DIR`,
`TRACK_DIR`, `RAW_DIR`) are placeholders that the generator fills in for each job: leave them as they are.

| your data | template |
|---|---|
| model output already on a latitude-longitude grid (OLR + precipitation, one file per time) | [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) |
| satellite Tb + precipitation (the combined Tb + IMERG files) | [config_mcs_tbpf_imergv7_global_template.yml](../config/config_mcs_tbpf_imergv7_global_template.yml) |
| raw model output on another grid (e.g. cubed sphere), remapped to latitude-longitude by the first step of every track job | [config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml](../config/config_mcs_tbpf_scream_ne1024pg2_0p1deg_template.yml) ([A new model data set](tbpf_mcs_workflow.md#a-new-model-data-set)) |
| OLR + precipitation on a HEALPix grid, all times in one Zarr store (a local store or one in an intake catalog) | [config_mcs_tbpf_healpix_zarr_template.yml](../config/config_mcs_tbpf_healpix_zarr_template.yml) ([example](#example-a-healpix-zarr-store)) |

The file paths in the templates (land mask, model grid files, the NCO programs of the remap step) are those on NERSC Perlmutter: replace them on
another system. The Slurm templates ([slurm_tbpf_mcstracking_track.sh](../config/slurm_tbpf_mcstracking_track.sh),
[slurm_tbpf_mcstracking_stats_multinode.sh](../config/slurm_tbpf_mcstracking_stats_multinode.sh)) are written for NERSC Perlmutter CPU nodes
(`-C cpu`, `module load python`). On another system, edit the `#SBATCH` lines and the environment lines of these two files once.

## 2. What you fill in

**In the config template** (open your data file with `ncdump -h` next to it):

| what | config keys | example (E3SM template) |
|---|---|---|
| file names | `databasename` (the part before the date), `time_format` (the date in the name), `input_format` (`netcdf` or `zarr`), `clouddata_subdir_format` (subfolders by year, or `null`) | `ne120_olr_pcp_2009010100.nc` in `<input>/2009/`: `databasename: ne120_olr_pcp_`, `time_format: yyyymoddhh`, `clouddata_subdir_format: '%Y'` |
| variable names | `olr_varname` (OLR, converted to Tb) or `tb_varname` (Tb), `pcp_varname` | `olr_varname: FLUT`, `pcp_varname: PRECT` |
| precipitation unit | `pcp_convert_factor`: multiplies the precipitation to get mm/h | `3600000.0` for m/s, `3600.0` for kg m-2 s-1, `1` for mm/h |
| dimensions and coordinates | `time_dimname`, `x_dimname`, `y_dimname`, `time_coordname`, `x_coordname`, `y_coordname` | `time`, `lon`, `lat` |
| spatial resolution | `pixel_radius` [km], `area_method` (`latlon` for a latitude-longitude grid: the area of a grid cell depends on latitude) | `pixel_radius: 10.0`, `area_method: latlon` |
| time resolution | `datatimeresolution` [hours] (the time step of the files), `calendar` (`noleap` for most climate models) | `datatimeresolution: 1.0`, `calendar: noleap`; not hourly: [Data that are not hourly](#data-that-are-not-hourly) |
| domain | `geolimits` [lat_min, lon_min, lat_max, lon_max]; `pbc_direction: x` for a global grid (tracks cross the date line) | `[-60, -360, 60, 360]` |
| land mask | `landmask_filename`, `landmask_varname` and its dimension and coordinate names, `landfrac_thresh` | a file on the tracking grid |
| MCS definition | `robustmcs_definition`: `mcsmip` or `feng21` (required, no default) | `mcsmip` ([which one](tbpf_mcs_workflow.md#which-script-which-mcs-definition)) |

The thresholds of the tracking (Tb, area, duration) are those of the published global tracking. Durations are in hours; gaps (`mcs_tb_gap`,
`mcs_pf_gap`) are in time steps.

**On the command line of the generator**:

| what | option | example |
|---|---|---|
| period | `-s`, `-e`: first and last month (`YYYY-MM`, both included) | `-s 2009-01 -e 2009-12` |
| config template, output folder of the job files | `-c`, `-o` | `-c my_template.yml -o campaign_2009` |
| input data | `--input-dir` (fills `INPUT_DIR`) | `--input-dir /path/to/olr_pcp` |
| outputs | `--root-path` (fills `TRACK_DIR`): one new folder per campaign | `--root-path $SCRATCH/mcs_tbpf/2009` |
| raw model output (remap template only) | `--raw-dir` (fills `RAW_DIR`) | `--raw-dir /path/to/raw_output` |
| Slurm | `--account` (required), `--qos` (default `regular`), `--mail-user` | `--account <account>` |
| layout | `--layout`: `split` (default: a track job per month, all at once, then a stats job that stitches the months: much faster for a year of global data) or `single` (one job of all steps per year, on one node; recommended for the [MCS-IDC tracking](tbradar_mcs_idc.md#many-months-a-campaign)) | default |
| months per job | `--chunk-months` (default 12): the months that are joined | `--chunk-months 13` for 13 months |
| size of the stats job (`--layout split`) | `--stats-nodes` (1 to 4; 4 for a year), `--stats-time` (default `06:00:00`; `02:00:00` with 4 nodes for a year) | `--stats-nodes 4 --stats-time 02:00:00` |
| Python environment of the jobs | `--python-env` (default: the environment that runs the generator) | `--python-env /path/to/conda/env` |
| keep the code of the jobs fixed | `--pin-code`: the jobs import the checkout of the generator, not whatever your installed copy holds when they start | |
| step timings (optional) | `--profile-dir` | `--profile-dir $SCRATCH/mcs_tbpf/2009/profile` |

The other options (`--chunk-months`, `--seam-offset-minutes`, `--rainmap`, `--trackpcp`, `--workers-per-node`, ...) have defaults that fit most
campaigns; they are listed in [Templates and the generator](tbpf_mcs_workflow.md#templates-and-the-generator).

## 3. Write the jobs, read them, submit them

Run the generator from the `config` folder, on a login node (it only writes files):

```bash
conda activate <your PyFLEXTRKR environment>
cd PyFLEXTRKR/config
```

**Write the files** (nothing is submitted):

```bash
python generate_tbpf_mcstracking_scripts.py -s 2009-01 -e 2009-12 -c my_template.yml -o campaign_2009 \
    --input-dir /path/to/olr_pcp --root-path $SCRATCH/mcs_tbpf/2009 --account <account> --stats-nodes 4 --stats-time 02:00:00
```

It prints the jobs and what each one waits for, and writes into `campaign_2009/` one config and one Slurm script per job:
`track200901` ... `track200912` (one month each) and `stats200901_200912` (the year). The template is checked first: a missing key, a placeholder
that is left, or an unknown MCS definition stops the generator with a message.

**Read** one track config and the stats config, e.g. `campaign_2009/config_*_track200901.yml`: the dates, the paths and your data keys.

**Submit** with the same command and `--submit`:

```bash
python generate_tbpf_mcstracking_scripts.py <the same options> --submit
```

The track jobs start together; the stats job waits until all of them finished (`afterok`). The job ids are appended to
`campaign_2009/submissions.jsonl`, the logs are in `campaign_2009/logs/`.

**A job failed or ran out of time?** Fix the cause, then write the files again (the same command) and submit only the jobs that are needed:

```bash
python generate_tbpf_mcstracking_scripts.py <the same options> --submit --jobs track200906 stats200901_200912
```

With `skip_completed_steps: True` in the template, a job submitted again skips the steps whose outputs are complete
([Restarting a job](tbpf_mcs_workflow.md#restarting-a-job-that-ran-out-of-time-or-failed)).

**Try it small first.** `-s 2009-01 -e 2009-01 --chunk-months 1` writes one job that runs all steps for one month on one node. Run it before a
year to check the data keys.

## 4. Check the run and read the results

Every step logs `Step <name>: <what was found>` after its output check; a step whose outputs are incomplete ends the job with exit code 1 and
says what is missing. The outputs, under `--root-path`:

```
tracking/YYYY-MM/                 cloudid and track files of each month
stats/mcs_tracks_final_<dates>.nc the final MCS statistics, dense netCDF (the file of the earlier scripts)
stats/mcs_tracks_*.rows           the same statistics and the intermediate ones as row tables (Parquet folders)
stats/monthly/mcs_rainmap_YYYYMM.nc   monthly rain maps
mcstracking/<dates>/mcstrack_*.nc the pixel-level files of the MCSs
```

Look at a row table from the command line with [`rowsdump`](rowstats.md#quick-look-from-the-command-line):

```bash
rowsdump $SCRATCH/mcs_tbpf/2009/stats/mcs_tracks_final_20090101.0000_20100101.0000.rows
```

Read any statistics file, netCDF or row folder, in Python with the same call:

```python
from pyflextrkr.rowstats import load_trackstats
ds = load_trackstats("stats/mcs_tracks_final_20090101.0000_20100101.0000.nc")   # an xarray Dataset either way
```

and convert between the two forms with `runscripts/convert_stats.py to-dense` or `to-rows`
([rowstats.md](rowstats.md), [Reading the outputs](tbpf_mcs_workflow.md#reading-the-outputs)).

## Example: a HEALPix Zarr store

The global UM simulation of the km-scale hackathon (glm.n2560_RAL3p3) is one Zarr store with all hourly times on the HEALPix grid at zoom 9 (about 13 km):

```
/path/to/UM/um.PT1H.hp_z9.zarr      dimensions: time, healpix_index; variables: rlut [W m-2], pr [kg m-2 s-1], ...; crs: healpix_nside 512, nested order
```

**The input keys** of the template ([config_mcs_tbpf_healpix_zarr_template.yml](../config/config_mcs_tbpf_healpix_zarr_template.yml)):

```yaml
input_format: zarr
healpix_path: INPUT_DIR/            # filled by --input-dir: the folder of the store
healpix_basename: um.PT1H.hp_z9     # the name of the store without .zarr
cell_dimname: null                  # the pixel dimension; null: found automatically (here healpix_index, in most stores cell)
olr2tb: True
olr_varname: rlut
pcp_varname: pr
pcp_convert_factor: 3600.0          # kg m-2 s-1 to mm/h
landmask_filename: /path/to/IMERG_landmask_180W-180E_60S-60N.nc    # its grid (0.1 degree) is the grid of the tracking
area_method: latlon
```

- **The store** must have the nested pixel order and a variable or coordinate `crs` with the attribute `healpix_nside`.
- **The grid of the tracking** is that of the land mask file: each grid cell takes the value of the HEALPix pixel that contains its center. Use a zoom level whose
  pixels are about as large as the grid cells (zoom 9, 13 km, for 0.1 degree).
- **A store in an intake catalog**: use `catalog_file`, `catalog_location`, `catalog_source` and `catalog_params` in place of `healpix_path` and `healpix_basename`
  (they are in the template as comments).
- **Times without data** (the last hour of this store has no OLR) are skipped by `miss_thresh`, like missing files, and the output check counts them.
- **The MCS masks on the HEALPix grid** are written by the stats job (`run_remap_healpix: True`): one store `mcstracking/mcs_mask_hp8_v1_<dates>.zarr` under `--root-path`, with the zoom
  level and the names of `zarr_output_presets`.

**The campaign** (13 months, February 2020 to February 2021, joined in one stats job):

```bash
python generate_tbpf_mcstracking_scripts.py -s 2020-02 -e 2021-02 --chunk-months 13 -c config_mcs_tbpf_healpix_zarr_template.yml -o campaign_um \
    --input-dir /path/to/UM --root-path $SCRATCH/mcs_tbpf/um --account <account> --stats-nodes 4 --stats-time 02:00:00
```

`--chunk-months 13` keeps the 13 months in one chunk, so that the tracks cross the end of every month; the default (12) would make a second chunk of the last month.
Add `--submit` when the files look right, as in [step 3](#3-write-the-jobs-read-them-submit-them).

## Data that are not hourly

Nothing in the workflow assumes hourly data, but a few keys must follow the time step:

- **`datatimeresolution`** must be the time step of the files, in hours (`0.5` for 30-minute data, `3.0` for 3-hourly data). The durations of
  the tracking are converted with it, and the monthly rain maps use it to turn rates (mm/h) into totals (mm) and counts of files into hours.
  The rain-map step compares it with the spacing of the files and stops if they differ, so a wrong value cannot scale the maps silently.
- **Gaps in time steps.** `mcs_tb_gap` and `mcs_pf_gap` are the largest number of time steps from one time of a period to the next: `1` allows no missing time, `2` one. With 30-minute data `2` bridges one missing half hour, `3` a missing hour.
  Times without a file count too: with `1`, one missing file inside a track starts a new period of the duration tests.
- **`timegap`** [hours]: a longer gap between two files restarts the tracks. Keep it larger than the time step.
- **The file names** must hold the time to the minute if there is more than one file per hour (e.g. `time_format: yyyymodd_hhmm` for
  `..._20200101_0030.nc`).
- **Monthly files** are written for every calendar month of the period, except a last month that the period covers for less than 80 %
  (`monthly_min_coverage`, e.g. the 30 minutes after the end of a year with `--seam-offset-minutes 30`). Missing files inside a month do not
  remove it: each rain map records its `time_coverage`.

## Further reading

| page | what it covers |
|---|---|
| [tbpf_mcs_workflow.md](tbpf_mcs_workflow.md) | the full guide: every step, every option and config key, the remap step for raw model output, restarts, troubleshooting |
| [performance_tbpf.md](performance_tbpf.md) | what a year costs, step by step, against the earlier workflow; recommended job sizes |
| [rowstats.md](rowstats.md) | the row-table statistics format, `rowsdump`, conversion to and from dense netCDF |
| [rowstats_pandas.md](rowstats_pandas.md) | analysing the row tables with Pandas, side by side with Xarray on the dense file |
| [stitching.md](stitching.md) | how the track numbers of the months are joined, and why the result equals a single run |
| [track_precipitation.md](track_precipitation.md) | precipitation along the tracks (`run_trackpcp`) and class maps |
