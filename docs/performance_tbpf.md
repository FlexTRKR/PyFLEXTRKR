# Performance of the Tb+PF MCS tracking workflow: a year of global tracking

What a year of global Tb + precipitation MCS tracking costs on Perlmutter CPU nodes (128 cores, 512 GB) with the workflow of
[tbpf_mcs_workflow.md](tbpf_mcs_workflow.md), and how much it gains over the previous workflow. The new workflow runs a year as a campaign: one track job per month
(idfeature, tracksingle, gettracks, one node each, all months at once), then one stats job on 4 nodes that stitches the months and runs trackstats, identifymcs,
matchpf, robustmcs, mapfeature and speed with row-table statistics, then the post-processing steps (the dense netCDF file of the final statistics, the monthly
rain maps, the precipitation accumulated along the tracks (trackpcp)). The main measurement is a year of IMERG V07B observations, 2020; a second year (2019) and a
year of E3SM ne120 are summarized [further down](#2019-a-second-year-and-the-rain-map-hang) and [at the end](#e3sm-ne120-2009-where-it-differs-from-imerg).
The numbers are measured (from `sacct`, the step ledgers and the job logs); a number that is a projection says so. **Times are compute times**: queue waits are not
counted and are listed apart.

## Summary

> **The new workflow tracks a year of global IMERG V07B in 0.93 h of compute time and 5.7 node-hours.** The previous workflow (public `main`, dense
> statistics) needed **4.9 h and 39 node-hours as one 8-node job**, or **5.9 h and 12.8 node-hours as split jobs** (8 nodes for idfeature and tracksingle, then one
> node for the rest). That is **5.3 to 6.3 times faster with 2.2 to 6.9 times fewer node-hours**. All three runs tracked the same year (2020) from the same
> input with the same settings, and they wrote identical results (2,191,395 tracks, 60,179 MCS, 41,280 robust MCS, 676,725 propagation speeds).
> With the previous code you chose between speed and cost; the new workflow is faster than the fast layout and cheaper than the cheap one.
> **The gain is in the steps after idfeature.** The serial steps (gettracks, identifymcs, robustmcs: 2.2 h in which 8 nodes waited) now take 2 min, plus 34 s
> to stitch the months. tracksingle runs per month. trackstats, matchpf, mapfeature and speed write row tables on 4 nodes. idfeature, the largest step, costs
> about the same node-hours in all three runs ([the comparison](#gain-over-the-previous-workflow)).

| question | answer |
|---|---|
| how much faster than the previous workflow? | **5.3 times faster than one 8-node job, 6.3 times faster than the split jobs**: IMERG 2020, 0.93 h of compute time against 4.90 h and 5.88 h. The rain maps and trackpcp of the new workflow are left out (the previous workflow has no counterpart); with them, 1.29 h: 3.8 and 4.6 times faster ([the comparison](#gain-over-the-previous-workflow)) |
| how many fewer node-hours? | **6.9 times fewer than one 8-node job, 2.2 times fewer than the split jobs**: 5.7 node-hours against 39.2 and 12.8; with the rain maps and trackpcp, 7.2 node-hours (5.5 and 1.8 times fewer) |
| are the results the same? | Yes: the same counts in all three runs (2,191,395 tracks, 60,179 MCS, 41,280 robust MCS, 676,725 finite propagation speeds) |
| what does a year cost? | **IMERG V07B 2020: 7.2 node-hours charged, all steps included**: 3.1 in 12 track jobs of one node, 4.1 in the stats job on 4 nodes (2.4 up to speed, 0.15 for the dense file, 1.45 for the rain maps and trackpcp, the rest start and shutdown). Nothing failed and nothing was run again |
| how long does it take? | **1.29 h of compute time**, queue waits not counted: the longest of the 12 track jobs (16.4 min, side by side) + the stats job (60.8 min on 4 nodes: 36.4 up to speed, 2.3 the dense file, 2.1 the rain maps, 19.6 trackpcp). The queue waits differ from day to day and are listed apart |
| where does it go? | by node-hours: idfeature 36 %, trackpcp 19 %, trackstats 15 %, matchpf 8 %, mapfeature 6 % ([IMERG 2020](#imerg-v07b-2020)) |
| what does the dense netCDF file cost? | `mcs_tracks_final_<dates>.nc`, the file that most users expect, is written from the row tables by a serial step: **2.3 min (0.43 GB)** on one core with 6.9 GB of memory; 0.15 node-hours inside the 4-node stats job (the other nodes wait), 0.04 on one node. The time is the compression of the 26 GB of mostly empty arrays, not the reading of the rows ([the step](#the-dense-netcdf-file-of-the-final-statistics)) |
| can the stats job ask for less than 4 h? | Yes: **2 h** (`--stats-time 02:00:00`) on 4 nodes, as the 2020 campaign did: its stats job with the dense file, the rain maps and trackpcp took 61 min ([settings](#what-follows-for-the-settings)) |
| what went wrong? | In 2020, nothing after **a fix of the Dask workers**: in the first 2020 run, two threads of a worker could import `dask.array` at the same time and one got a partially initialized module (`ImportError`); Dask re-ran the tasks, but in January a lost worker stalled the job for 8 min. The workers now import `dask.array` and `xarray` before their first task; the rerun had no error ([the fix](#the-dask-import-fix-and-the-first-2020-run)). In 2019 **the rain-map step hung**: a netCDF lock left locked by xarray's garbage collection on a Dask worker; fixed, no hang since ([the rain-map step](#the-rain-map-step-before-and-after-the-fix)) |
| is every campaign output checked? | Yes: every step ran its output check (the frames, the tracks, the matched PF fraction, the pixel files, the rain maps): 0.2 s per track job and 0.9 s in the stats job |
| how big is a year? | 253 GB on `$SCRATCH` |
| what to request? | `--track-time 01:00:00` (default), `--stats-nodes 4 --stats-time 02:00:00` ([settings](#what-follows-for-the-settings)) |

![Node-hours of each step, previous workflow against the new one](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_compare_steps.png)

*Figure 1. IMERG V07B 2020: node-hours of each step in the three runs (left, log axis) and of the year (right). The bold factor on the left is the node-hours of
the cheaper previous layout divided by those of the new workflow; on the right, the node-hours of each previous layout divided by those of the new one. The
previous workflow writes the dense file inside its speed step. The rain maps and trackpcp of the new workflow are left out.*

![The year in compute time, previous workflow against the new one](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_compare_clock.png)

*Figure 2. IMERG V07B 2020: the year in compute time. Each row is one run, its jobs one after the other, queue waits left out. The 12 track jobs of the new
workflow count by the longest (July, 16.4 min). Hatched: the rain maps and trackpcp of the new workflow, drawn but not counted.*

## Gain over the previous workflow

The same year of IMERG V07B (2020: 8,785 hourly files, the 8,784 hours of the leap year and the first hour of 2021) tracked three times
on Perlmutter CPU nodes, with the same tracking settings, so that only the code and the layout of the jobs differ:

| run | code | jobs | statistics |
|---|---|---|---|
| **previous, one job** | public PyFLEXTRKR `main` (6e51ed6), `run_mcs_tbpf_mcsmip.py` | one job on 8 nodes, all steps (a Dask scheduler and 128 workers per node, the job template of the previous production runs) | dense netCDF (also the dense `trackstats` file, as in the previous production runs) |
| **previous, split** | the same | two jobs: idfeature and tracksingle on 8 nodes, then gettracks ... speed on one node (64 workers), started when the first has ended | the same |
| **new** | branch `perf-workflow` (bb2264b) with [the fix of the Dask worker imports](#the-dask-import-fix-and-the-first-2020-run) | 12 track jobs on one node each, then the stats job on 4 nodes (`--stats-nodes 4`) | row tables, then the dense netCDF file of the final statistics (step `dense_netcdf`) |

- **Same settings.** The configs of the previous workflow were made from the stats config of the new campaign by [make_baseline_jobs.py](../Analysis/perf_baseline/make_baseline_jobs.py):
  the same thresholds, MCS definition (MCSMIP), periodic boundary, `duration_range`, input files and land mask. Changed for the public code only: the input is one
  folder (links to the 8,785 files; the public code has no per-year sub-folders), the run flags, `trackstats_dense_netcdf: 1`, the output folder.
- **Same products.** Both write the cloudid, track and pixel-level files and `mcs_tracks_final_<dates>.nc`. Not compared: the monthly rain maps and trackpcp (steps of
  the new workflow only; the previous rain maps were a separate TaskFarmer job), and the dense `trackstats` file (written only by the previous workflow).
- **Pinned code.** Each run imports its own `git worktree` (first in `PYTHONPATH`). The previous runs use [run_mcs_tbpf_mcsmip_timed.py](../Analysis/perf_baseline/run_mcs_tbpf_mcsmip_timed.py),
  a timed copy of the public run script (the same steps, arguments and Dask setup, a timer around each step); it records where every `pyflextrkr` module came from,
  on the main process and on every worker.
- **Queue and load.** All runs used the `regular` QOS of the same account. The two previous runs were submitted on 2026-12-05 12:34 together with a first run of
  the new workflow; the new workflow measured here is its rerun of 2026-12-06 10:00, with the same configs and the Dask fix. The queue waits are listed apart.
- **The new campaign** was generated from the IMERG template with `--track-time 01:00:00 --stats-nodes 4 --stats-time 02:00:00 --trackpcp on --pin-code`
  (the dense file, the rain maps and trackpcp all ran in the stats job). [compare_workflow_performance.py](../Analysis/compare_workflow_performance.py) reads the
  three runs and draws figures 1 and 2.

### The result

| | previous, one job | previous, split | new |
|---|---|---|---|
| jobs (nodes x run time) | 8 x 4.90 h | 8 x 0.98 h, then 1 x 4.89 h | 12 track jobs of 1 node (14.9 - 16.4 min), then 4 x 1.01 h |
| **compute time** | 4.90 h | 5.88 h | **0.93 h** (1.29 h with rain maps and trackpcp) |
| **node-hours** | 39.2 | 12.8 | **5.7** (7.2 with rain maps and trackpcp) |
| new workflow: faster / fewer node-hours | **5.3x / 6.9x** | **6.3x / 2.2x** | |
| largest memory of a node (`sacct` MaxRSS of the batch step) | 89 GiB (the main process alone: 73 GB from trackstats on, the dense arrays) | 299 GiB (the one-node job: 64 workers and the main process) | 167 - 176 GiB (a track job: 128 workers); the first node of the stats job 38 GiB (trackpcp's main process) |
| queue wait (a single sample each) | 6.1 h | 6.7 h, then 34 min after the first job | the first run, submitted with the previous ones: track jobs 2.9 - 5.4 h, then 49 min for the stats job; the rerun, a day later: track jobs 14 - 94 min, then 19 min |
| from submission to the final file | 11.0 h | 13.1 h | 7.7 h (the first run, the same day); 3.2 h (the rerun) |

Compute time and node-hours per step (the new workflow: the minutes of the longest track job and of the stats job; the node-hours of all 12 months):

| step | previous, one job | previous, split | new | new: faster than the faster previous layout | new: fewer node-hours than the cheaper previous layout |
|---|---|---|---|---|---|
| setup, stitch, idle | 5.5 min, 0.73 | 6.6 min, 0.66 | 3.2 min, 0.37 | 1.7x | 1.8x |
| idfeature | 22.8 min, 3.04 | 20.3 min, 2.70 | 13.4 min, 2.51 | 1.5x | 1.1x |
| tracksingle | 31.7 min, 4.23 | 34.1 min, 4.54 | 1.1 min, 0.24 | 28x | 18x |
| gettracks | 94.3 min, 12.58 | 102.5 min, 1.71 | 0.6 min, 0.12 | 160x | 15x |
| trackstats | 43.6 min, 5.81 | 49.1 min, 0.82 | 16.0 min, 1.07 | 2.7x | **0.8x** |
| identifymcs | 29.2 min, 3.90 | 27.8 min, 0.46 | 1.3 min, 0.09 | 21x | 5.3x |
| matchpf | 32.4 min, 4.32 | 53.7 min, 0.89 | 7.9 min, 0.53 | 4.1x | 1.7x |
| robustmcs | 7.3 min, 0.97 | 7.2 min, 0.12 | 0.1 min, 0.01 | 80x | 20x |
| mapfeature | 18.1 min, 2.41 | 32.4 min, 0.54 | 5.8 min, 0.39 | 3.1x | 1.4x |
| speed (previous: with the dense file) | 9.3 min, 1.23 | 19.1 min, 0.32 | 3.8 min, 0.25 | 2.4x | 1.3x |
| dense netCDF | (in speed) | (in speed) | 2.3 min, 0.15 | | |
| rain maps, trackpcp (not compared) | | | 21.7 min, 1.44 | | |

- **Where the previous one-job layout spends its node-hours:** in steps that run on one core while 8 nodes wait. gettracks alone is 12.6 of the 39.2 node-hours
  (94 min on the main process), and gettracks, identifymcs and robustmcs together are 2.2 h of the 4.9. The split layout puts these steps on one node (12.8
  node-hours) but runs them as slowly, and the parallel steps get one node instead of eight (5.9 h).
- **Where the new workflow gains:** gettracks runs per month (0.6 min a month) and the stats job stitches the months (34 s); identifymcs and robustmcs read the row
  tables (1.3 and 0.1 min instead of 28 - 29 and 7); tracksingle runs per month on one node (1.1 min a month instead of 32 - 34 min on 8 nodes); matchpf,
  mapfeature and speed run on 4 nodes with row tables.
- **Where it does not:** idfeature costs about the same node-hours in all three runs (2.5 - 3.0): the same files are read and segmented; the new workflow gets its
  time back by running the months side by side. trackstats on 4 nodes uses more node-hours than on the one node of the split layout (1.07 against 0.82,
  0.8x) but is 3.1 times faster.
- **The queue** decides the time to the final file, not the compute time. On 2026-12-05, when all three were submitted together, the first run of the new
  workflow had its final file 3.2 h before the previous one-job layout and 5.4 h before the split layout. This is a single day: the 12 one-node track jobs ran
  two at a time as nodes became free, and the 8-node jobs each waited more than 6 h.
- **The previous runs used only the pinned public code:** no `pyflextrkr` module from outside the worktree, on the main process or on any of the 1,024
  workers. The ledgers' `n_workers: 5` is the count when the run started: the job template of the previous workflow starts the run 10 s after launching the
  workers, and all 1,024 had registered within a minute.

### The Dask import fix and the first 2020 run

The first run of the new workflow (2026-12-05, commit 19a3373, submitted with the previous runs) measured **1.30 h and 7.0 node-hours**: 3.8 and 4.5 times
faster, 5.6 and 1.8 times fewer node-hours, with the same results. The difference to the rerun is mostly a race in the Dask workers:

- **What happened.** In 7 of the 12 track jobs, tracksingle tasks failed with `ImportError: cannot import name 'Array' from partially initialized module
  'dask.array.core'` and Dask re-ran them. In January a worker was lost and the job stalled for about 8 min: tracksingle took 9.5 min instead of about 1.1,
  idfeature 18.4 min with the CPU time of the other months, and the job (31.9 min) set the track phase of the compute time.
- **Cause.** A worker unpacks a task in its event-loop thread (which imports the step's module and xarray) while its executor thread runs an earlier task that
  opens a file with chunks (xarray then imports `dask.array`). Two threads importing `dask.array` at once can get the partially initialized module. It comes
  from the environment (dask 2026.1.2), not from the new code: the previous one-job run hit it too (6 failed tasks; about 8 of its 1,024 workers were lost in
  the first seconds of tracksingle, with no stall: its tracksingle, 31.7 min, was faster than that of the split run, 34.1 min, which had no error).
- **The fix.** [dask_worker_imports.py](../pyflextrkr/dask_worker_imports.py): a worker plugin that imports `dask.array` and `xarray` before the worker's first
  task, registered by `run_mcs_tbpf_unified.py` right after the client starts. The scheduler keeps the plugin, so a worker that starts later (a restart) imports
  them too.
- **The rerun** (2026-12-06, commit bb2264b with the fix, the same configs): no import error in any of the 13 jobs, track jobs 14.9 - 16.4 min (January 14.9),
  identical counts. Of the 22 min less compute time, 15.5 are the track phase (the race) and 5.2 the start of the 256 workers of the stats job (6.7 min of setup
  in the first run, 1.5 min in the rerun: it varies from run to run and is not the fix). The stats steps themselves agree within 1.3 min. The node-hours went from
  7.0 to 5.7: the track jobs 3.96 to 3.11, the stats job up to the dense file 3.06 to 2.62.
- The previous runs are used as they ran: the fix is not in public `main`, and the race did not slow them down.

## Method

**The campaign.** The IMERG V07B year 2020: the MCSMIP definition of the robust MCS, the thresholds of `config_mcs_tbpf_imergv7_mcsmip.yml`, Tb at the full hour,
`stats_format: rows`, the dense netCDF file, the monthly rain maps and the accumulation along the tracks switched on, the output checks on.

| | IMERG V07B, 2020 |
|---|---|
| input | `merg_YYYYMMDDHH_10km-pixel.nc`, 8,785 hourly files of 24 MB (Tb and precipitation at :00 and :30), 1200 x 3600: the 8,784 hours of the leap year and the first hour of 2021; none skipped |
| config template | [config_mcs_tbpf_imergv7_global_template.yml](../config/config_mcs_tbpf_imergv7_global_template.yml) |
| track jobs | 12, 1 node, 128 Dask workers (a LocalCluster), 1 h asked |
| stats job | 1, 4 nodes, a Dask scheduler and 64 workers per node, 2 h asked: the stitching of the months, trackstats ... speed, the dense netCDF file, the rain maps, trackpcp |

The campaign was made and submitted with [generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py) (`--track-time 01:00:00 --stats-nodes 4 --stats-time 02:00:00 --trackpcp on --profile-dir ... --pin-code`).
It ran on 2026-12-06 with the code of the branch `perf-workflow` at commit bb2264b and the fix of the Dask worker imports.

**What is measured, and what is not.**

- `sacct`: the start, end, elapsed time and nodes of every job, and `MaxRSS` of the batch step (the main process and, in a track job, the 128 workers) and of the worker step of the stats job.
- The step ledger of every job (`step_profile_dir`, one folder per job: the wall time of every step, the effective cores, the memory of the main process and of the workers of a LocalCluster).
  **The ledger does not see the workers of the 4-node stats job**: they run on other nodes, so its cores and memory columns are those of the main process. The memory of the workers of the stats job
  is the one of `sacct`.
- The job logs: the time between `Step X finished` and `Step X outputs verified` (the output check of the step), the end of the stitching, the counts of the checks.
- [collect_campaign_performance.py](../Analysis/collect_campaign_performance.py) reads these into one JSON file per campaign, [make_performance_tbpf_figures.py](../Analysis/make_performance_tbpf_figures.py)
  draws figures 3 - 5 from it. **The wall-clock times are compute times**: the run times of the jobs; the longest of the 12 track jobs, then the stats job. **Queue waits are not counted** (they differ
  from day to day, and the 12 track jobs of a campaign start whenever nodes are free); they are listed apart. A job or step that was run again is drawn from its last run; the earlier runs stay in the
  node-hours charged. A run by hand on an interactive node is a line of `submissions.jsonl` with its own start, end and nodes (`sacct` knows only the allocation, which lives longer than the run).
- **The code.** The campaign ran from a separate `git worktree` (`--pin-code` puts it in `PYTHONPATH` of every job): the conda environment has an editable install of the working copy, so queued
  jobs would otherwise import whatever the working copy holds when they start.

## IMERG V07B, 2020

### The campaign

![The IMERG 2020 campaign by step](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_campaign.png)

*Figure 3. The IMERG 2020 campaign. Rows 1 and 2: the 12 track jobs and the stats job up to speed. Row 3 (below the dashed line): the post-processing steps, in the same stats job after speed:
the dense netCDF file, the rain maps and the precipitation accumulated along the tracks. The bars are node-hours (axis at the top), the axes at the bottom the run time (wall-clock) of each row;
the numbers in the segments are the wall-clock minutes of the step and its node-hours; the braces give the compute time and the node-hours of the tracking (rows 1 and 2) and of the post-processing.*

All 13 jobs completed at the first attempt and every step passed its output check. The 12 track jobs took 14.9 - 16.4 min (mean 15.5); they started over 80 min as nodes became free.
The stats job waited 19 min for its four nodes and ran 60.8 min: 36.4 min up to speed (1.5 min of setup: 34 s to stitch the months, 54 s to start the 256 workers), then the dense file
(2.3 min), the rain maps (2.1 min) and trackpcp (19.6 min).

The year took **1.29 h of compute time** (the longest track job, 16.4 min, and the stats job, 60.8 min) and **7.2 node-hours** (3.1 in the track jobs, 4.1 in the stats job); the step
times add to 6.9 of them, the rest is the start and shutdown of the jobs. Nothing failed or was run again.

The tracking found 8,785 frames (none skipped), 2,191,395 tracks, 60,179 Tb MCS and 41,280 robust MCS (MCSMIP); the PF statistics matched all 978,002 MCS entries, and 676,725 propagation
speeds are finite. The files: 122 GB of cloudid and track files, 127 GB of pixel-level files and 4.1 GB of statistics, rain maps and the accumulation along the tracks (2.2 GB Parquet): 253 GB.

#### The track jobs

| | mean ± SD | min - max |
|---|---|---|
| idfeature | 12.56 ± 0.38 min | 12.13 - 13.36 |
| tracksingle | 1.19 ± 0.17 min | 1.05 - 1.68 |
| gettracks | 0.58 ± 0.02 min | 0.56 - 0.61 |
| setup (module load, the Dask workers start) | 0.94 ± 0.24 min | 0.68 - 1.53 |
| the job (elapsed time) | 15.54 ± 0.47 min | 14.85 - 16.38 |

About 1.2 min of a job is not a step: the start of the Python environment and of the 128 workers before idfeature and the shutdown after gettracks.

#### The stats job

| step | wall-clock | node-hours | output check |
|---|---|---|---|
| setup + stitch | 1.5 min | 0.10 | |
| trackstats | 16.0 min | 1.07 | 0.01 s |
| identifymcs | 1.3 min | 0.09 | 0.62 s |
| matchpf | 7.9 min | 0.53 | 0.02 s |
| robustmcs | 0.1 min | 0.01 | 0.01 s |
| mapfeature | 5.8 min | 0.39 | 0.10 s |
| speed | 3.8 min | 0.25 | 0.02 s |
| (up to speed) | 36.4 min | 2.42 | |
| dense netCDF | 2.3 min | 0.15 | 0.02 s |
| rain maps | 2.1 min | 0.14 | 0.07 s |
| trackpcp | 19.6 min | 1.31 | 0.00 s |
| **the job** | **60.8 min** | **4.05** | |

The steps with a task per frame (matchpf, mapfeature, speed, the rain maps) divide over the 256 workers. trackstats has a serial part (the start and end status of the tracks, the sparse arrays) and
gains less; identifymcs, robustmcs and the dense file are serial. trackpcp gains nothing from more nodes (2019: 20.8 min on 4 nodes, 20.1 min on one): its main process, which merges the
records of the windows and holds the rows (34 GB), is the bottleneck.

The campaign ran before the optional `trajectory` step ([smooth trajectories](trajectory.md)) existed, so the table has no row for it. Measured separately on a year of global hourly data (2020,
8,784 files, 41,307 tracks, dense netCDF statistics) on **one** node with 100 workers: 1.7 min for the precipitation features, 2.2 min with the cloud shield as well (0.03 - 0.04 node-hours).
The movement of the cloud shield (`speed_ccs: True`), which that trajectory can use, is a second pass of the speed step: the speed step takes 27.8 min instead of 13.2 min on the same node.
The time on the 4 nodes of the stats job and with row tables was not measured.

### The campaign in compute time, and the cost of each step

![The IMERG 2020 campaign in compute time](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_timeline.png)

*Figure 4. The campaign in compute time: the 12 track jobs from 0 (their own length; gray = setup and shutdown), then the stats job from the end of the longest of them, with its post-processing
steps (the dense netCDF file, the rain maps, trackpcp). Queue waits are not on the axis (the stats job waited 19 min for its 4 nodes; the track jobs started over 80 min).*

![Node-hours of each step of the IMERG 2020 campaign](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_steps.png)

*Figure 5. Left: node-hours of each step, largest first (6.9 node-hours: the steps of the track jobs and of the stats job). Right: the three steps of the track jobs in the 12 months (dots) with their mean ± SD.*

### 2019: a second year, and the rain-map hang

The same template ran on the IMERG V07B year 2019 on 2026-11-14/15 (commit 088ba06), beside the E3SM campaign. The two years agree: the track jobs within 2 %, the stats steps within about 10 % (matchpf 11 %).

| | 2019 | 2020 |
|---|---|---|
| a track job | 15.86 ± 0.67 min (14.5 - 16.9) | 15.54 ± 0.47 min (14.9 - 16.4) |
| idfeature / tracksingle / gettracks, one month | 12.72 / 1.14 / 0.60 min | 12.56 / 1.19 / 0.58 min |
| the stats job up to speed, 4 nodes | 38.0 min (setup 1.7), 2.5 node-hours | 36.4 min (setup 1.5), 2.4 node-hours |
| trackstats / matchpf / mapfeature / speed | 16.3 / 8.8 / 5.9 / 4.1 min | 16.0 / 7.9 / 5.8 / 3.8 min |
| rain maps / trackpcp, 4 nodes | 2.2 / 20.8 min (a job of their own, after the fix) | 2.1 / 19.6 min (in the stats job) |
| dense netCDF file | 2.1 min (one node, afterwards) | 2.3 min (in the stats job) |
| frames / tracks / Tb MCS / robust MCS | 8,755 (6 skipped) / 2,237,492 / 62,305 / 41,501 | 8,785 / 2,191,395 / 60,179 / 41,280 |
| compute time / node-hours of the work | 1.36 h / 7.0 | 1.29 h / 7.2 |
| node-hours charged | 20.0 (12.3 lost in the hang and the debug job, 0.4 superseded) | 7.2 |
| output | 251 GB | 253 GB |

- **The rain-map step hung**, in the 4-node stats job (2.83 h until it was cancelled, 11.3 node-hours) and again in a 2-node debug job, which gave the diagnosis
  ([the rain-map step](#the-rain-map-step-before-and-after-the-fix)). With the step fixed (commit 1e7d2c4), the rain maps and trackpcp ran in a 4-node job of their own; the dense netCDF step,
  which did not exist then, ran afterwards on one node ([the step](#the-dense-netcdf-file-of-the-final-statistics)). 2020 ran all of it in its stats job.
- **The projection** from a 3-day test on one node (every step scaled by 8,760 / 73 frames), made before the 2019 campaign: a track job 18.9 min (measured 15.9, -16 %), the stats steps up to
  speed 118.6 min on one node (measured 38.0 min on 4 nodes: 3.1 times faster for 1.3 times the node-hours), 2.2 million tracks (measured 2,237,492).
- **trackpcp is reproducible to float32 rounding, not bit by bit.** The accumulated depth of a pixel is a float32 sum over the hours of the MCS, in the order in which the windows finish. Between a
  1-node and a 4-node run of 2019, the 243,051,250 rows had the same keys and the depths differed by at most 2.7e-07 relative, but many IMERG accumulations are exactly 25, 50 or 100 mm (the rain
  rates are coarse), so 833 / 242 / 36 pixels crossed these thresholds differently. That changed the area above 25 / 50 / 100 mm for 771 / 233 / 36 of the 41,501 MCSs (46 / 29 / 6 by more than
  1 %) and the cluster area above 50 mm for 107 (20 by more than 1 %). The E3SM runs (model rain rates) have no such change. Accumulating in float64, or in the order of the times, should make the
  step reproducible; that was not done here.
- The figures of 2019 are the assets `perf_tbpf_imerg_2019_{campaign,timeline,steps}.png` of the `docs-assets` release.

## The dense netCDF file of the final statistics

The steps of the workflow write the statistics as row tables. Most users, and the old pipeline, work with the dense netCDF file `mcs_tracks_final_<dates>.nc`, so the unified script has a step for it: `dense_netcdf`, after `speed`, **on by default with `stats_format: rows`**
(`run_dense_netcdf`, [config keys](tbpf_mcs_workflow.md#config-keys-of-this-work)). It writes the file from the row tables of the final statistics, with the layout, names, dtypes, fill values and attributes of the old dense file, under a temporary name that is renamed when it is complete.
**In the 2020 campaign** the step ran inside the stats job, after speed: **138 s (2.3 min)** on one core (1.0 in the ledger), 6.9 GB of memory, a 0.43 GB file for 41,280 tracks x 400 times, 0.15 node-hours (the other three nodes wait).
The 2019 campaign ran before the step existed, so it was run afterwards on the finished row tables, as one serial Python process on my interactive node (job 61356886); the measurement below is of that run:

| | IMERG V07B, 2019 |
|---|---|
| row tables of the final statistics | 41,501 tracks, 785,380 entries, 1,260,565 fragments |
| the same as dense arrays (tracks x 400 times, 50 merge / split slots) | 26.4 GB in memory |
| **wall time of the step** | **128.2 s (2.14 min)** |
| cores in use (ledger) | 1.0 |
| peak memory of the process | 6.5 GB (4000 tracks at a time) |
| the dense file | 0.43 GB |
| node-hours: one node (as run) / inside a 4-node stats job | 0.036 / 0.14 |
| the file against the row tables | 70 variables, 0 differences |

*The comparison reads the file block by block and compares every variable (dimensions, dtype, values with NaN equal NaN, attribute names) with `load_trackstats` of the row tables, and checks that what follows the longest track of the block is fill. The step is serial: one core of the node works and, inside the 4-node stats job, the other
three nodes wait (the last row). Recorded in the 2019 campaign folder as the job `post_dense` (a line of `submissions.jsonl`, the ledger in `profile/post_dense`) and collected like the other jobs.*

**Where the time goes.** Reading the three tables 0.8 s, building the dense arrays of the 11 blocks 3.8 s, **writing them 121 s**. The step is the compression and writing of 26 GB of arrays that are 95 % empty (the entries are 4.7 % of the tracks x 400 times cells), not the reading of the rows. Measured on one block of 4000 tracks (1.88 GB as arrays):

| netCDF compression of the block | time | size of the block |
|---|---|---|
| zlib level 4 (what the step uses, the level of the old file) | 12.8 s | 42 MB |
| zlib level 4 with the shuffle filter | 11.7 s | 42 MB |
| zlib level 1 | 6.3 s | 49 MB |
| zlib level 9 | 18.8 s | 42 MB |
| no compression | 5.5 s | 1,890 MB |

The block size does not change the time (the whole year: 127 s with blocks of 1,000 tracks, 126 s with 4,000, 125 s with 12,000) and sets the memory (peak 4.5, 7.6 and 18.7 GB). The step keeps the level of the old file; level 1 would halve the time for a 17 % larger file
and is not used because it changes the file that every reader of the old pipeline expects. A year of IMERG tracks takes 2 min, so there was no reason to parallelise it; with millions of tracks (the all-track files) the time grows with the arrays, see [the other statistics files](tbpf_mcs_workflow.md#dense-netcdf-files-of-the-other-statistics).

## The rain-map step: before and after the fix

**What happened.** The rain maps are a step after speed: the 12 monthly maps of the year, from the pixel-level files. In the IMERG 2019 campaign the step **hung twice**:
in the stats job on 4 nodes (the file of January was created at 16:52, then nothing for 2.8 h: two of the 256 workers each had a task that did not move, all four nodes were idle; the job was cancelled at 19:40), and again in the
2-node debug job (January took 62 s, then February stalled; 19 minutes later the evidence below was collected). The E3SM campaign's step had run without a problem through its 12 months (9.8 min on 4 nodes); IMERG hung in 2 of 2 attempts.

**Evidence** (the log files of the hung and the fixed runs, kept with the author):

1. The Python stack of the stuck worker (`faulthandler` run on it with `client.run`): its only pool thread waits in `SerializableLock.__enter__`, called by `CombinedLock.__enter__` in `NetCDF4ArrayWrapper._getitem`: a read of `mcstrack_20190205_060000.nc` waits for a netCDF lock of xarray.
2. **Nobody holds that lock.** The worker has one pool thread, and it is the thread that waits. The lock is one of the two netCDF locks of the *main process*, as the worker received them with the lazily opened dataset (one locked, one free); the worker's own locks are free.
3. Releasing the locked lock by hand from the worker's event loop let the task go on at once: February finished after 1,165 s. The same was needed 5 more times in the next 8 minutes (a watcher released each one: 6 leaks in the 11 months that finished, in 5 of the months); the months took 46-66 s each.
4. A ring buffer of all lock calls of every worker caught one in the act: the worker's event loop thread (`MainThread`) called `acquire(blocking=False)` on the `CombinedLock` of a dataset: the first lock was taken (`True`), the second was busy (`False`, the pool thread
   held it), and the first one was never released.

**Cause.** xarray's `CachingFileManager.__del__` closes a file only if it can take the dataset's lock without waiting, `acquire(self._lock, blocking=False)`, and `CombinedLock.acquire(blocking=False)` is
`all(acquire(lock) for lock in self.locks)`: **it is not all-or-nothing**. If the first lock is free and a later one is busy it returns `False` and keeps the first one locked. The rain-map step opened the 744 files of a month lazily in the
main process (`xr.open_mfdataset`) and let the workers write the maps (`to_netcdf` of Dask arrays), so the workers held the netCDF locks of the main process, and a Dask worker frees the lazily opened datasets on its event loop thread, `__del__`
included, while its pool thread reads or writes. A write takes the two locks and a distributed lock (a round trip to the scheduler of 40-100 ms) and releases them in that order, so for that time the first lock is free and the second is held; if
a `__del__` runs then, the first lock stays locked for ever and the next read of that worker waits for it for ever. It leaked 6 times in the 11 months that finished (in 5 of the months). A second finding: only 5 of the 128 workers of the debug job had the main process's locks, that is
did all the reading of a month, so the step did not use the other workers (why the scheduler placed the work this way was not examined).

**The fix** (commit 1e7d2c4, `pyflextrkr/rainmap_driver.py`): every pixel-level file is read by a task of its own that opens and closes it (`read_pixel_file`), so the graph holds paths and arrays only and no xarray file handle or lock leaves a
task; the main process writes the computed maps. The expressions of the maps are unchanged. Tests: the graph holds no xarray backend object (the `open_mfdataset` graph as the control), a `LocalCluster` run equals the threaded run, files with another
grid or with several times are refused, the files still equal those of `Analysis/calc_tbpf_mcs_monthly_rainmap.py`.

**Verification on the real files** (one node, 64 workers, the code of 1e7d2c4):

| | before (088ba06) | after (1e7d2c4) |
|---|---|---|
| IMERG 2019, 11 monthly files (January to November of the debug job; December was cut by its time limit) | made with the hangs and 6 manual lock releases | **identical bit by bit** (11 of 11) |
| E3SM 2009, 12 monthly files | made by the campaign | **identical bit by bit** (12 of 12) |
| time of a month | 46-66 s (IMERG, 128 workers on 2 nodes), 49 s (E3SM, 256 workers on 4 nodes) | 13-15 s (first month 30 s: cold file cache) |
| the 12 months | IMERG hung in 2 of 2 attempts; E3SM 9.8 min | IMERG 3.0 min, E3SM 2.8 min (the step of the unified run, outputs verified) |
| the 12 months on 4 nodes (256 workers) | | IMERG 2.2 min (9 - 10 s a month, the first month 29 s with cold files), E3SM 2.1 min: the files equal the earlier ones bit by bit (IMERG 12 of 12, E3SM 12 of 12) |
| hangs | 2 of 2 IMERG attempts; 5 of the 11 months finished only because a lock was released by hand | none in 72 months (24 in the tests and 24 more on one node, 12 + 12 on 4 nodes in Slurm jobs) |
| locks on the workers after the run | 5 of 128 workers had the main process's locks | no lock locked, 2 locks on every worker (their own) |

**Open.** `Analysis/calc_tbpf_mcs_monthly_rainmap.py` still has the old way: it is safe with the threaded scheduler it
uses, not with a distributed client. The same pattern (a lazily opened dataset of the main process used by the workers of a distributed client, with a write by the workers) is in a few other places of the package (`idfeature_driver` for the native
multi-file reading, `convert_to_zarr`, `remap_healpix_zarr`); they were not examined here.

## Dask health

The messages of the logs of all jobs (the job logs, which hold the `LocalCluster` of a track job, and the logs of the scheduler and the workers of the stats jobs), counted by `collect_campaign_performance.py`
(the import error with `grep`):

| message | 2020: track jobs (12) | 2020: stats job | 2019: track jobs (12) | 2019: stats job (cancelled) | 2019: debug job (my diagnostics ran in it) | 2019: post job (4 nodes) |
|---|---|---|---|---|---|---|
| `Event loop was unresponsive` (INFO) | 0 | 466 | 0 | 368 | 198 | 486 |
| `Refreshing an unknown lease ID` (CRITICAL) | 4 | 0 | 13 | 0 | 0 | 0 |
| `Removing worker` | 0 | 0 | 0 | 0 | 0 | 0 |
| `KilledWorker` | 0 | 0 | 0 | 0 | 0 | 0 |
| memory 95 % / `memory use is high` | 0 | 0 | 0 | 0 | 0 | 0 |
| `Couldn't gather` | 0 | 0 | 0 | 0 | 0 | 0 |
| other `unresponsive` | 0 | 0 | 0 | 0 | 0 | 0 |
| `TimeoutError` / `timed out` | 0 | 0 | 0 | 0 | 0 | 0 |
| `CommClosedError` | 0 | 0 | 0 | 0 | 28 | 0 |
| `ImportError: ... partially initialized module 'dask.array.core'` | 0 (the first 2020 run, before the fix: in 7 of the 12) | 0 | 0 | 0 | 0 | 0 |
| traceback after `Dask client shutdown complete` (teardown noise) | 2 | 0 | 6 | 0 | 0 | 0 |

No worker was removed or killed, no worker reached its memory limit, no gather failed (the E3SM jobs show the same picture). The `Event loop was unresponsive` lines are tasks that hold the GIL for a few seconds (the event loop of the worker is then not answering); they are common in the stats
jobs. The `lease` lines name `cloudid_*.nc` files (idfeature) and `mcstrack_*.nc` files (mapfeature): each file is written under a distributed lock of its own (one lock per file, nobody waits for it) whose lease was not renewed in time because the worker's event loop was blocked: harmless. The
`CommClosedError` lines of the debug job are those of my diagnostics (I connected to the cluster as a client to read the stacks and to release locks). The import error of the first 2020 run is described in
[the Dask import fix](#the-dask-import-fix-and-the-first-2020-run).

**A hung step is silent.** The stuck rain maps of 2019 wrote no warning at all, neither in the job log nor in the Dask logs; the only signs were that the log did not grow, the scheduler had two tasks in `processing` for hours and all nodes were idle (the CPU of the nodes
and `client.processing()` showed it). A watch of a long run should therefore also look at the age of the last log line, not only at the state of the jobs and the output checks.

## What follows for the settings

Measured for a year of hourly files of 1200 x 3600 (IMERG 2020: 8,785) on Perlmutter CPU nodes (the settings are options of [generate_tbpf_mcstracking_scripts.py](../config/generate_tbpf_mcstracking_scripts.py) or keys of the template):

| setting | recommended | measured (IMERG 2020, unless 2019 is named) |
|---|---|---|
| `nprocesses` / workers per node | 128 on a one-node job, 64 per node of a multi-node stats job (the templates) | the largest worker of a track job needs 2.0 GB, the stats job's largest worker 3.2 GB (`sacct` MaxRSS of the worker step), the 7 GB limit was never reached |
| `--layout` | `split` (the default, measured here; `single` is one job of all steps per year on one node, measured only for the [MCS-IDC tracking](tbradar_mcs_idc.md#performance)) | the 12 track jobs and the 4-node stats job of this page |
| `--track-time` | `01:00:00` (the default) | 14.9 - 16.4 min: the default leaves a factor of 3.7 |
| `--stats-nodes` | 4 for a year | the stats steps up to speed: 36.4 min on 4 nodes (2.4 node-hours); 2019 against a projected 118.6 min on one node: 3.1 times faster for 1.3 times the node-hours. trackstats, identifymcs, robustmcs, the dense file and trackpcp gain little from nodes (serial parts), mapfeature, speed and matchpf gain most. The stats job waited 19 min for its 4 nodes (2019: 53 min): one node starts earlier |
| `--stats-time` | **`02:00:00`** on 4 nodes (the default `06:00:00` is for one node) | the stats job with all its steps (up to speed, the dense file, the rain maps, trackpcp): **60.8 min**; 2 h leaves a factor of 2.0; a shorter request would also be scheduled sooner but leaves little for a slow node or a year with more MCS (trackpcp grows with the rows) |
| `--chunk-months` | 12 | one stats job per year |
| `run_dense_netcdf` | on (the template; always on by default for `stats_format: rows`) | 2.3 min of one core, 0.43 GB; inside the 4-node stats job the other nodes wait for it (0.15 node-hours); memory 6.9 GB with `dense_netcdf_block_tracks: 4000` |
| `run_rainmap` | on (the template) | the 12 months take 2.1 min on 4 nodes, about 3 min on one node (2019: 13 - 15 s a month) |
| `run_trackpcp` | off (the template); on for a study of the rain of the tracks | 19.6 min on 4 nodes (2019: 20.8 on 4 nodes, 20.1 on one), 2.2 GB Parquet; the main process of the step holds the rows (34 GB) |
| `skip_completed_steps` | `True` for a job that is submitted again | 2019: it skipped the six finished steps of the IMERG stats job in 0.3 s (their outputs were checked) |
| `step_profile_dir` | one folder per job (the generator's `--profile-dir`) | the ledgers of this campaign are the source of the step times above |
| output checks | on (the default) | the checks of all steps cost 0.2 s per track job and 0.9 s in the stats job |

The output of a year is 253 GB on `$SCRATCH`, which is purged: copy what you keep.

## Repeating a campaign

```bash
# a checkout of a commit that no later change can reach (see the method), and the files of the campaign (nothing is submitted without --submit)
git worktree add --detach /path/to/code HEAD
python /path/to/code/config/generate_tbpf_mcstracking_scripts.py -s 2020-01 -e 2020-12 -c /path/to/code/config/config_mcs_tbpf_imergv7_global_template.yml -o campaign_2020 \
    --input-dir /path/to/IR_IMERG_Combined_V07B/ --root-path /path/to/mcs_tbpf/2020 --account <account> --track-time 01:00:00 --stats-nodes 4 --stats-time 02:00:00 --trackpcp on --profile-dir /path/to/mcs_tbpf/2020/profile --pin-code --submit
# when all jobs have ended: the numbers and figures 3 - 5
python Analysis/collect_campaign_performance.py --campaign-dir campaign_2020 --root /path/to/mcs_tbpf/2020 -o campaign.json --tag "IMERG V07B 2020" --save-sacct sacct.txt
python Analysis/make_performance_tbpf_figures.py --data campaign.json --outdir figures --name imerg_2020
```

The previous workflow on the same year, and figures 1 and 2:

```bash
# a checkout of public main, then the configs and Slurm scripts of the two layouts (nothing is submitted)
git worktree add --detach /path/to/code_public_main <public main commit>
python Analysis/perf_baseline/make_baseline_jobs.py --code /path/to/code_public_main --new-config campaign_2020/config_mcs_tbpf_imergv7_global_template_stats202001_202012.yml \
    --input-root /path/to/IR_IMERG_Combined_V07B --year 2020 --base-root /path/to/mcs_tbpf_baseline --account <account> --pyenv /path/to/conda/env --outdir baseline_2020
sbatch baseline_2020/slurm_a2.sh
jid=$(sbatch --parsable baseline_2020/slurm_a1_track.sh)
sbatch --dependency=afterok:$jid baseline_2020/slurm_a1_stats.sh
# when all jobs have ended: the comparison of the three runs
python Analysis/compare_workflow_performance.py collect --new campaign.json --previous one_job=baseline_2020/ledger_a2.jsonl \
    --previous split=baseline_2020/ledger_a1_track.jsonl,baseline_2020/ledger_a1_stats.jsonl --tag "IMERG V07B 2020" -o compare.json --save-sacct compare_sacct.txt
python Analysis/compare_workflow_performance.py figures --data compare.json --outdir figures --name imerg_2020
```

`--save-sacct` keeps the text of `sacct`, so that the collection can be repeated (`--sacct-file`) after the job records have aged out. The figures are not committed (the images of the documentation are assets of the
`docs-assets` release, [docs_assets.md](docs_assets.md)).

## E3SM ne120, 2009: where it differs from IMERG

The same workflow and the same settings (the template [config_mcs_tbpf_e3sm_0p1deg_template.yml](../config/config_mcs_tbpf_e3sm_0p1deg_template.yml) differs from the IMERG one only in the data keys; a test pins that) on a year of E3SM ne120 (`ne120_olr_pcp_YYYYMMDDHH.nc`,
8,760 hourly files of 5.4 MB with FLUT and PRECT, regridded to the same 1200 x 3600 grid), run on 2026-11-14/15 beside the IMERG 2019 campaign (the 12 track jobs of both started at the same time, and the E3SM months that ran alone took the same time as those that shared the file system), so it is compared with that year.
All 14 jobs completed at the first attempt and every step passed its output check. **The model year is cheaper because it has less to track**: this E3SM run produces far fewer robust MCS than observed (7,608 against 41,501), with fewer tracks (1,271,383 against 2,237,492) and much
smaller input files. Only the measurements that differ substantially from IMERG are listed here; tracksingle, gettracks, matchpf, mapfeature and the rain maps took about the same time (within 20 %), and identifymcs (1.8 against 1.3 min) and robustmcs (under 0.1 min) are too short to matter.

| | E3SM ne120, 2009 | IMERG V07B, 2019 | E3SM / IMERG |
|---|---|---|---|
| a year: node-hours of work | 4.6 (1.7 track jobs, 2.1 stats up to speed, 0.8 post-processing and dense file) | 7.0 | 0.66 |
| a year: compute time | 0.95 h (12 + 31 + 13 + 0.4 min) | 1.36 h | 0.70 |
| tracks / robust MCS (MCSMIP) | 1,271,383 / 7,608 | 2,237,492 / 41,501 | 0.57 / 0.18 |
| idfeature, one month job | 6.93 min | 12.72 min | 0.54 (input files of 5.4 MB against 24 MB) |
| a track job | 10.06 min (8.9 - 11.8) | 15.86 min | 0.63 |
| trackstats, stats job on 4 nodes | 10.8 min | 16.3 min | 0.66 |
| speed, stats job on 4 nodes | 1.8 min | 4.1 min | 0.43 |
| trackpcp, 4 nodes | 10.0 min (103 million rows) | 20.8 min (243 million rows) | 0.48 |
| dense netCDF file, 1 node | 0.43 min (0.10 GB, 4.4 GB of memory) | 2.14 min (0.43 GB) | 0.20 (the same time per track) |
| output | 211 GB | 251 GB | 0.84 |
| queue wait of the 4-node stats job | 56 min | 53 min | |

- **Where the node-hours go**, E3SM (IMERG): idfeature 30 % (37 %), trackstats 16 % (16 %), matchpf 15 % (8 %), trackpcp 15 % (20 %), mapfeature 7 % (6 %).
- **Projection.** The track job was projected from 3 days within 3 % (IMERG 16 %), and the 4-node stats job with all its steps (51.4 min, 3.4 node-hours) was 2.5 times faster than the projected one node (2.11 h) for 1.6 times the node-hours.
- **The rain maps did not hang** in the E3SM stats job (9.8 min with the old reading, 2.1 min on 4 nodes after the fix, the files identical), and trackpcp is bit-stable on the model rain rates: no threshold-based column changed between runs (0 of 7,608 MCSs), unlike IMERG.
- Numbers and figures of this campaign: `e3sm_2009_campaign_v4.json` of the collector, and the figures `perf_tbpf_e3sm_2009_{campaign,timeline,steps}.png` of the `docs-assets` release.
