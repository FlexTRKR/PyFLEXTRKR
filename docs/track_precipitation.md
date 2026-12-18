# Track-matched precipitation (trackpcp)

Post-processing of a finished tracking with a gridded variable that was **not** part of the tracking: precipitation statistics inside
the tracked features, accumulated precipitation at every pixel of every track, and monthly precipitation maps by feature class.
Written for hourly MRMS QPE and 5-minute radar-based tracks; the data may have its own files, naming, time axis (NetCDF files or a Zarr
store) and any time resolution, but must be on the tracking grid (checked; the step aborts otherwise).
The Parquet tables are written and read with `pyarrow` (a requirement of the package: `requirements.txt`, `environment.yml`).

| step | function | output |
|---|---|---|
| 1 | `trackpcp_driver.compute_track_precip` | the same rows as a Parquet table; if the statistics of the run are a dense netCDF file also a **new copy of that file** with the new variables appended (dense `tracks x times`, NaN where there is no record); with `stats_format: rows` (a row folder only) the Parquet table is the output |
| 2 | `trackpcp_driver.compute_track_pixel_accum` | `trackpcp_pixels_START_END.parquet` (one row per track and pixel: accumulated depth, rate in mm/day, largest hourly depth, number of windows), `trackpcp_metrics_START_END.parquet` (one row per track), `trackpcp_grid.nc` |
| 3 | `trackpcp_driver.compute_class_maps` | `trackpcp_classmaps_START_END.nc` (or `trackpcp_classmaps_YYYYMM.nc` per calendar month): `precip`, `cloud_count`, `precip_count` (and the convective / stratiform split) per class on the grid, `total_precip` |

```bash
python runscripts/run_trackpcp.py tracking_config.yml config/config_mrms_trackpcp_example.yml --steps 1 2 3 [--year 2025 --month 5]
python Analysis/calc_monthly_rainmap_by_class.py tracking_config.yml config/config_mrms_trackpcp_example.yml   # step 3 only
```

`tracking_config.yml` supplies the paths and dates of the tracking run; the second YAML holds the `trackpcp_*` keys (override the first).
`run_parallel` / `nprocesses` as in the tracking run scripts (0 serial, 1 LocalCluster, 2 existing scheduler).

### As a step of the tracking run

`run_trackpcp: True` in the config of `runscripts/run_mcs_radar3d.py` runs the three steps after `speed` (`trackpcp_driver.trackpcp_driver`), with the `trackpcp_*` keys of the same config
and the Dask client of the run; the default is `False`, a run without the flag is unchanged. It takes part in the output checks and in `skip_completed_steps` like the other steps
(`step_outputs.py`: the files that the steps asked for must exist and not be empty). Keys of the step:

| key | default | meaning |
|---|---|---|
| `trackpcp_steps` | `[1, 2, 3]` | the steps to run, e.g. `[3]` for the class maps only |
| `trackpcp_classmaps_by` | `period` | step 3: `period` = one `trackpcp_classmaps_START_END.nc` for the tracking period; `month` = one `trackpcp_classmaps_YYYYMM.nc` for every calendar month the period touches (the tracks are read once; the part of the month inside the period is used) |
| `trackpcp_outdir` | the stats folder (`stats_outpath`) | where the outputs go, so a run keeps its own maps |

Two days of the radar_feature MCS tracking (19,849 tracks, row-format statistics, QPE from the combined files): the step takes 0.54 min on one node with 32 workers and writes 5 files.

**Tb+PF tracking.** `runscripts/run_mcs_tbpf_unified.py` has the same optional step (`run_trackpcp: True`, off by default) for the robust MCSs of the Tb+PF pipeline: step 2 only (`trackpcp_steps: [2]`), with the cloud-shield mask `cloudtracknumber` and the precipitation of the pixel-level files of the run itself as the data (`trackpcp_data_path: null`, `trackpcp_data_varname: precipitation`; hourly data and hourly tracks: `trackpcp_time_match: nearest`, `trackpcp_window_sec: 3600`; no class variable: `trackpcp_class_varname: null`, `trackpcp_convective_varname: null`). The accumulated rain of all the MCSs at a pixel equals `mcs_precipitation` of the monthly rain map of the same period. The Tb+PF workflow guide (`docs/tbpf_mcs_workflow.md`, section Rain maps and the accumulation along the tracks) has the details.

### The data source

`trackpcp_data_path` / `_filebase` / `_time_format` / `_varname` describe the files as for the tracking inputs. Two options for inputs that are not one file per record in one folder
(`trackvar_io.NetCDFFileSource`, both default null = as before, and not combined with `trackpcp_data_time_varname`):

- `trackpcp_data_subdir_format` (strftime, e.g. `'%Y%m%d'`): one folder per day below the path; only the folders of the period are listed;
- `trackpcp_data_every_sec` (e.g. `3600`): only the files whose time is a multiple of it are records (the sharp-hour files of a 5-minute series).

The MRMS case: the hourly QPE is the variable `QPE1h` of the sharp-hour files of the combined 5-minute input (`MRMS_HRRR_YYYYMMDD_hhmmss.nc` in day folders; the other 11 files of an hour do
not have it), so no extra QPE copy is needed (`config/config_mrms_trackpcp_example.yml`). **The combined files store QPE1h as int16 with a scale of 0.1 mm**: a value of 0.95 to 0.999 mm
in the one-file-per-hour product (float) is 1.0 here and passes `trackpcp_pcp_thresh: 1`. May 2025, new run, against the float files: the amounts agree (sum of `precip` 0.04 %, of
`total_precip` 0.05 %; mean difference -0.00004 mm, largest 0.05 mm in the 3 hours compared), the counts at the 1 mm/h threshold are 3.6 % higher with the combined files
(`precip_count`; 3.4 % in the pixels around the threshold of one hour); `cloud_count` is identical. Use the same source for runs that are compared.

## How data records and tracks are matched

A data record valid at time T represents a window of tracking times (`trackpcp_time_match`, `trackpcp_window_sec`):

| mode | window | use |
|---|---|---|
| `prior` | (T - W, T] | accumulation that ends at T (MRMS QPE: the file stamp is the end of the hour) |
| `after` | [T, T + W) | accumulation that starts at T |
| `nearest` | [T - tol, T + tol) | instantaneous data matched to the nearest track time (5-min rain rates with 5-min tracks; tol defaults to W / 2) |

`ft_utilities.match_pairs_to_windows` assigns all (track, time) pairs of a month to windows in one sorted pass.
The data time is parsed from the file name (`trackpcp_data_time_format`, as for the tracking inputs), or read from a time variable / Zarr coordinate.

Definitions (`trackpcp_func.py`)
- **swath**: union over the steps of a window of a track's mask (`cloudtracknumber`, merge/split fragments included);
- **convective swath**: pixels of the swath that are convective (`convsf == 4`) in at least one step of the window, inside the track's mask at that step; all data in it is
  convective, the rest of the swath is stratiform (so the convective mask takes precedence over stratiform for a data record that is coarser than the tracking);
- **owner**: a pixel claimed by more than one track in a window belongs to one track only: the best class (ascending class value, or `trackpcp_class_priority`), then the track
  that covers it in most steps, then the lowest track number. All three steps use the same rule, so per-track sums add up to the class maps and never exceed the total.
  The number of contested pixels is logged and stored (`n_pixels_contested`).

## Where a record is stored (step 1)

The output keeps the tracking time axis. The value of a data record is stored at **one** step of each track: the step nearest the data time inside the window
(the last step for `prior`, the first for `after`); the other steps stay NaN. This was chosen over repeating the value in all steps of the window (a sum over the lifetime
would count it 12 times) and over a separate hourly axis (no direct join with area, class or lifecycle). Companion variables: `pcp_time` (valid time of the record),
`pcp_nsteps` (steps of the track in the window; fewer than a full window means the track covers only part of the hour), per-track totals `track_total_rainvolume`,
`track_conv_rainvolume`, `track_strat_rainvolume`, `track_pcp_nwindows`, `track_max_window_rainvolume`. Use nan-aware reductions for sums over time. NaN compresses to nothing
(zlib), and the Parquet table has only the rows that exist.

Variables (precipitation module, `trackpcp_precip: true`): `total_rain` (sum of the rain rates of the swath, mm/h), `total_volrain` (mm/h km2), `total_rainvolume` (10^6 m3 that fell on
the swath during the window), `conv_*` and `strat_*` of the same, `pcp_area`, `pcp_conv_area`, `pcp_strat_area`, `total_heavyrain`, `total_heavyvolrain`, `rainrate_heavyrain`
(above `trackpcp_heavy_thresh`), `pcp_valid_frac`, and up to `trackpcp_nmaxpf` precipitation features (connected swath pixels above `trackpcp_rain_thresh`, largest first):
`pf_npf, pf_lon, pf_lat, pf_area, pf_rainrate, pf_maxrainrate, pf_skewness, pf_majoraxis, pf_minoraxis, pf_aspectratio, pf_orientation, pf_eccentricity, pf_perimeter,
pf_lon/lat_centroid, pf_lon/lat_weightedcentroid, pf_lon/lat_maxrainrate, pf_accumrain, pf_accumrainheavy, pf_ccarea, pf_sfarea, pf_ccrainrate, pf_sfrainrate, pf_ccrainamount,
pf_sfrainamount` (the names of `matchtbradar_func.py`). Generic statistics of the data variable in the swath, in the convective part and in the stratiform part:
`trackpcp_stats` (count, area, mean, median, min, max, sum, std, `pNN` percentiles), named `<prefix>_<stat>`, `<prefix>_conv_<stat>`, `<prefix>_strat_<stat>`.

## Pixel accumulation and flood metrics (step 2)

`accum_mm` is the depth at the pixel over the track's life (rate x window length, one owner per pixel and window), `rate_mm_day` = accum / lifetime in days,
`max_1h_mm` the largest single-window depth, `pix_index` the flat index `iy * nx + ix` of the tracking grid. The table is sorted by track, so one track is read with
`pq.read_table(file, filters=[("track_number", "==", k)])`, and `trackpcp_driver.track_pixels_to_map(df, k, ny, nx)` returns the 2-D map.
Parquet is used (not a padded NetCDF array) because the number of pixels differs by orders of magnitude between tracks; a ragged NetCDF would need manual
slicing by offsets in xarray, a padded one would be mostly NaN.

Metrics per track: `accum_max_mm`, `accum_vol_1e6m3`, `swath_area_km2`, `area_ge<T>mm_km2`, `cluster_area_km2` / `cluster_vol_1e6m3` (largest connected region at or above
`trackpcp_cluster_thresh_mm`), `local_depth_mm_<L>km` (largest mean depth in an L x L km box over the whole track: concentrated high volume), `local_rate_mm_h_<L>km`
(largest box-mean hourly rain over time: high volume in a short time). Dry pixels count as 0 in the box mean.

With `area_method: latlon` the box of L km has `round(L / y step)` x `round(L / x step)` pixels (odd numbers), with the grid-step lengths
at the centre of the track's swath, so it is L km wide in both directions at every latitude; `cluster_area_km2` / `cluster_vol_1e6m3` sum
the area of the cluster's own pixels; the PF statistics (`pf_majoraxis`, `pf_minoraxis`, `pf_orientation`, `pf_eccentricity`,
`pf_perimeter`) are measured in km from the local grid steps (orientation from true north), and the minimum PF size
(`trackpcp_pf_min_area`) uses the mean pixel area of each PF (see [area_method_latlon.md](area_method_latlon.md)). With `area_method: fixed`
the box is `round(L / pixel_radius)` pixels square, as before.

## Class maps (step 3)

`trackpcp_coverage_varname` (e.g. `dbz_comp`) names a pixel variable that is missing where the tracking input has no data; precipitation of the data set at such pixels (in all steps
of the window) is accumulated in `precip_uncovered` instead of being counted as "outside tracked features" (MRMS QPE has values offshore and over Mexico where the composite reflectivity has none:
14-15 % of the August and September precipitation of the domain, 3-4 % in the other months).

Classes (values and names) are read from the class variable of the statistics file (`trackpcp_class_varname`, default `track_class`; its `long_name` lists `value=name`).
`trackpcp_classes` selects values; without a class variable all tracked features form one class. A month (`--year --month` of `Analysis/calc_monthly_rainmap_by_class.py`, or `trackpcp_classmaps_by: month`) is cut to the tracking period of the config: two days of May give 48 windows, a month outside the period is an error. `precip_count` counts windows with the class present and a value of at
least `trackpcp_pcp_thresh` (default 1 mm/h); frequency = count / `ntimes`.

## Parallel processing

Windows are tasks of a bounded Dask run (`parallel_utils.run_bounded`): at most 2 x threads submitted at a time, read-only inputs scattered once, `gc` + `malloc_trim`
after every task (the memory glibc keeps from freed work arrays otherwise grows every task), a failed task is retried once, then counted (abort above 5 %). Results are small
arrays per window; step 3 reduces one block of windows per worker and sums the blocks as they arrive.

## Cost: run time, memory, and a continuous March-September run

Measured on one Perlmutter CPU node (512 GB, 128 cores), May 2025: 239,846 tracks, 1.68 million (track, time) pairs, 744 hourly windows, 5-minute MRMS tracking and QPE,
monitored by a psutil sampler every 5 s (`perf/monitor_run.py` of the validation directory; peak memory = largest sum of resident sets seen).

| step | workers | wall (min) | CPU (core-h) | peak memory, main process (GB) | peak memory, all workers (GB) | peak node used (GB) | written (GB) |
|---|---|---|---|---|---|---|---|
| 1 statistics + dense variables | 64 | 7.2 | 1.01 | 14.1 | 33.4 | 72 | 1.5 |
| 2 pixel accumulation + metrics | 64 | 1.4 | 0.69 | 7.9 | 27.6 | 69 | 0.33 (Parquet) |
| 3 class maps | 64 | 1.2 | 0.63 | 3.5 | 38.9 | 79 | 0.01 |
| 1 / 2 / 3 | 32 | 7.1 / 1.8 / 1.4 | 0.81 / 0.61 / 0.54 | 14.4 / 6.9 / 3.5 | 15.2 / 11.5 / 21.7 | 18 / 12 / 19 | same |

All three steps take about 10 min wall and 2.3 core-hours per month with 64 workers (1.95 core-hours and 10.3 min with 32 workers: the run is not CPU-limited, 32 workers are as fast).
The largest single worker never exceeded 0.9 GB. Step 1 reads about 170 GB of tracking pixel files and QPE (all windows, cold cache); steps 2 and 3 read the same
files again. The node peak includes the file cache that the readers cause (the workers themselves are 15-39 GB).

**What dominates**: step 1 is 1.5 min of window work and 4-5 min of writing the dense `tracks x times` variables of the statistics file (about 118 variables, one at a time, in
the main process), step 2 and 3 are the window loops. Memory is set by the main process (dense arrays of the statistics file, merged pixel table) and by one 245 MB class-map
accumulator per worker in step 3.

**Continuous March-September (estimate)**: about 214 days, 1.4-1.5 million tracks, 5,100 windows, about 280 million (track, pixel) rows (June and July have 38-46 million each).
Measured pieces at that size (synthetic arrays of the right shape, `perf/scale_test.py`):

| part | measured at the 7-month size | note |
|---|---|---|
| dense `base_time` 1.45 M x 900, window selection and matching of 4.8 M pairs | 8 s, 22 GB peak | dense array 10.4 GB |
| merge of 5,100 window blocks (280 M rows) in one go | 40 s, 33 GB peak | |
| incremental merge every 48 results (what step 2 does), 1,500 windows | 63 s, 11 GB peak | merge time grows with the table: about 10 min for 5,100 windows |
| Parquet write of 280 M rows | 34 s, 8 GB peak, 4.7 GB file | |
| writing one dense variable (1.45 M x 900) | 28 s, 3.4 GB peak | x about 118 variables: up to 55 min |

Estimated for one run with 64 workers: step 1 about 50-70 min (10 min windows, 30-55 min dense write), step 2 about 20 min, step 3 about 8 min, **1.5-2 h in total, peak
about 90 GB in the main process (14 GB for May scaled with the number of tracks) and about 130 GB on the node**: it fits on one node. The part that grows faster than linearly is the
incremental merge of step 2 (about 10 min at this size); it is not a limit. If a longer period or a larger domain is run, the options are (not implemented): skip the
dense variables (the Parquet table has the same rows), merge in blocks of tracks.

## Cell tracking: rain rate matched to the cells (cellpcp)

`run_cellpcp: True` in the config of `runscripts/run_celltracking.py` runs `cellpcp_driver.cellpcp_driver` after the track statistics (default `False`, a run without the flag is
unchanged). It matches a rain rate with the time step of the tracking (e.g. the 5-minute MRMS `PrecipRate`) to every cell at every time: one data record per pixel file, no window and no
owner rule, because the cell masks of one time do not overlap. Output: `stats/trackstats_rain_START_END.rows`, the row statistics (`rowstats.load_trackstats`) with all variables of
`trackstats_START_END.nc` (which is not changed) and `rain_mean`, `rain_max`, `rain_p95`, `rain_p99` [mm/h], `rain_volume` (sum of rain rate x pixel area [mm/h km2]), `rain_area`, `rain_mask_area` [km2],
`rain_valid_frac`, and per track `track_rain_volume` [10^6 m3]. The statistics are over all valid pixels of the mask, the dry ones included.

| key | default | meaning |
|---|---|---|
| `cellpcp_mask_varname` | `conv_mask_inflated` | mask: the expanded cell of the tracking; `conv_mask` = the cell before the expansion |
| `cellpcp_rain_thresh` | `0.1` | rain rate [mm/h] above which a pixel counts for `rain_area` |
| `cellpcp_stats` | `[mean, max, p95, p99]` | also `median`, `min`, `std`, any `pNN` |
| `cellpcp_data_*` | the input files of the tracking | path, file name base, time format and variable of the rain rate |

Test: `tests/test_cellpcp_synthetic.py`. Example: the configs in `scream/conus200/config`.

## Checks that were made (Apr-Sep 2025, MRMS)

- brute-force reference on a synthetic grid (`tests/test_trackpcp_synthetic.py`, `tests/test_match_pairs_to_windows.py`): window matching, swath, convective swath, owner rule,
  statistics incl. percentiles, NetCDF and Zarr sources, a run without a class variable, 5-minute data, pixel table -> map, class maps against pixel accumulations;
- real data, all six months: per-class sums of the pixel accumulations (step 2) equal the class maps (step 3), and per-track volumes of step 1 equal those of step 2, to float
  precision (relative differences below 1e-6);
- the owner rule: 12-15 % of the owner pixel-windows were claimed by more than one track (ID hand-overs inside an hour and overlapping features).

## Limits

Same grid as the tracking (no remapping yet); periodic boundaries are not handled; a track's class is `track_class` (whole lifetime) unless a per-time class variable
(2-D) is given; the owner rule trades some swath area of overlapping tracks for sums that add up; the dense step-1 variables are `tracks x times` like the existing statistics
files (the PF variables add `nmaxpf` columns), so a month adds 0.15-0.18 GB to the file (1.1-1.3 GB for the MRMS months); use the Parquet table for analysis of the records themselves.
