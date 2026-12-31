# Smooth trajectories of tracked features

The goal of the trajectory step is to show the path of a tracked feature as a smooth line on maps and in animations. The shape of a feature often changes irregularly: it merges with another one, splits, or grows on one side. Its center (`meanlat`, `meanlon`) then jumps, and a line through the centers is erratic. The step calculates positions that move smoothly and stay close to the feature.

The trajectories are only for better visualization. They do not affect the tracking: the track numbers, the masks, and all other statistics stay the same.

## Use

For new runs, we recommend to turn on the speed and the trajectory steps, and to draw the trajectories in the maps:

```yaml
run_speed: True         # movement by cross-correlation
run_trajectory: True    # smooth trajectories, which use the movement if there is one
speed_ccs: True         # optional, MCS with rain or radar: also the movement of the cold cloud shield
```

Both steps run after the pixel files are written, because they need the track numbers of the pixels. They are on in the configs in `config/`, except `run_trajectory` where the grid has x / y coordinates (see the [limits](#limits)) and both steps for cold pools. A config without `run_trajectory` runs without this step, so add the key to your own older configs.

For a finished run of any feature type (it needs the pixel files and the statistics, and adds the variables to the statistics):

```bash
python runscripts/run_trajectory.py config.yml                  # the format of the run (stats_format)
python runscripts/run_trajectory.py config.yml --output both    # the .rows folder and the dense netCDF file; also: rows, dense
```

The script calculates a movement that the statistics do not have yet, and adds `movement_u` and `movement_v` to statistics of older versions. `--statistics`, `--stats_path`, and `--pixel_path` are for files with other names than those of the config (Tb-only MCS: `--pixel_path .../mcstracking_tb/<dates>/`).

### Is it safe for existing files?

The steps never change a statistics file directly:

1. They calculate everything first. Nothing is written until then.
2. They write a complete new copy next to the file, with the ending `.adding_tmp`.
3. They check that the copy can be read, and that no variable, track, or time is missing.
4. Only then the copy takes the place of the old file.

If a step stops before 4, the old file is as it was, and the next run deletes the unfinished copy. The dense netCDF file is replaced in one operation. The `.rows` folder needs two renames: if the step stops exactly between them, the old folder is there as `.adding_old`, and the next run of the step puts it back.

A second run replaces the trajectory variables and keeps all the others. The disk needs space for one more copy while the step runs. There is no backup after a successful run, so keep one of an archived data set.

## Plot the trajectories

The map scripts draw the trajectories without any option:

```bash
python visualization/plot_mcs_tracks.py -s 2019-01-25T00 -e 2019-01-27T00 -c config.yml -p 1 --output quicklooks/        # MCS
python visualization/plot_cell_tracks.py -s 2014-08-07T12 -e 2014-08-07T15 -c config.yml -p 1 --output quicklooks/       # convective cells
python visualization/plot_generic_tracks.py -s 1979-06-01 -e 1979-08-31 -c config.yml -p 1 --output quicklooks/          # other features
```

They take the first of these positions that the statistics file has, and print which one they draw:

1. The smooth trajectory: `ccs_lon_track` and `ccs_lat_track` for MCS, `feature_lon_track` and `feature_lat_track` for cells and other features.
2. The smoothed center, `meanlon_smooth` and `meanlat_smooth`. Only the MCS statistics have it. It replaces the points that need a speed above a limit, so most jumps stay.
3. The mean center, `meanlon` and `meanlat` (cells: `cell_meanlon` and `cell_meanlat`).

So the scripts also work with files from older versions. To draw the trajectories for such a run, add them first with `runscripts/run_trajectory.py` (see above).

Choose the positions with `--track_center`:

| `--track_center` | Positions |
| --- | --- |
| `auto` (default) | The first one of the list above |
| `ccs`, `pf` | MCS: the trajectory of the cold cloud shield, or of the rain or radar feature |
| `feature` | Cells and other features: their trajectory |
| `smooth` | The smoothed center |
| `mean` | The mean center |

With a name other than `auto`, the script stops with an error if the file does not have these positions. For example, to compare the trajectories with the mean centers:

```bash
python visualization/plot_mcs_tracks.py -s 2019-01-25T00 -e 2019-01-27T00 -c config.yml -p 1 --output quicklooks_mean/ --track_center mean
```

The animation scripts in `visualization/examples/` and the lifecycle figure (`plot_tbradar_mcs_lifecycle.py`) choose in the same way. In the animation scripts the option is `--set track_center=mean`. The maps of x / y domains (`plot_cartesian_tracks.py`) always draw the mean center.

In your own Python script, read the variables like any other statistics:

```python
from pyflextrkr.rowstats import load_trackstats
ds = load_trackstats("stats/mcs_tracks_final_20190125.0000_20190127.0000.nc", variables=["ccs_lon_track", "ccs_lat_track"])
lon, lat = ds["ccs_lon_track"].isel(tracks=0), ds["ccs_lat_track"].isel(tracks=0)      # path of the first MCS, NaN after its last time
```

All options of the map scripts: [options.md](visualization/options.md).

## Example

![Synthetic MCS: masks at some hours, centers of the masks, and smooth trajectories of cloud and rain](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/trajectory_synthetic.png)

A synthetic MCS of 22 hours with a known path. The edges of its masks change every hour, and at some hours the masks are wrong as in real data: another cloud merges, or only a part of the cloud is found. The filled areas are the masks at some hours, from light (early) to dark (late). The centers of the masks (gray) jump, and the trajectories of the cloud (red) and of the rain (green) stay smooth. The dotted lines connect the two positions of the same hour. At the hours with a black circle, the trajectory is outside of the mask, because only a part of the cloud or of the rain was found.

The path is known here, so the error can be measured. The mean distance from it is 58 km for the mask centers of the cloud and 30 km for its trajectory (rain: 30 km and 18 km). To make the figure again:

```bash
python tests/plot_trajectory_synthetic.py --outdir /path/to/output    # makes the data with tests/trajectory_synthetic.py
```

## Method

The step looks for one position per time, $p_1 \dots p_n$, between the first and the last mask of a track. It uses three inputs for every time $k$:

| Symbol | Meaning | Source |
| --- | --- | --- |
| $x_k$ | Center of the mask, east and north | Pixel files |
| $r_k$ | Circular equivalent radius of the mask, $\sqrt{A_k / \pi}$ with the mask area $A_k$ | Pixel files |
| $d_k$ | Movement from time $k$ to $k+1$ | Statistics: `ccs_movement_distance_x` and `_y`, or `movement_distance_x` and `_y` |

The trajectory is the $p$ that makes this sum smallest:

```math
J(p) =
\underbrace{\sum_{k=1}^{n} \Delta t \; \rho\!\left(\frac{\lVert p_k - x_k \rVert}{\sigma_{x,k}}\right)}_{\text{1. stay close to the mask}}
+ \underbrace{\sum_{k=1}^{n-1} \Delta t \; \rho\!\left(\frac{\lVert (p_{k+1} - p_k) - d_k \rVert}{\sigma_v \, \Delta t}\right)}_{\text{2. move like the cross-correlation}}
+ \underbrace{\sum_{k=2}^{n-1} \Delta t \left(\frac{\lVert p_{k+1} - 2 p_k + p_{k-1} \rVert}{\sigma_a \, \Delta t^2}\right)^{2}}_{\text{3. change the velocity slowly}}
```

$\Delta t$ is the time step of the data. The method has no fixed units: any unit of length and time gives the same trajectory. Term 1 is left out at times without a mask, and term 2 where there is no movement.

Term 3 uses only the unknown positions, not a variable of the statistics. The velocity of the trajectory between two times is $v_k = (p_{k+1} - p_k) / \Delta t$, and its change with time is the acceleration:

```math
a_k = \frac{v_k - v_{k-1}}{\Delta t} = \frac{p_{k+1} - 2 p_k + p_{k-1}}{\Delta t^2}
```

It is zero on a straight path with constant speed, and large where the trajectory turns or jumps.

### Uncertainties

Each $\sigma$ says how large a difference is normal. A smaller $\sigma$ makes its term stronger.

```math
\sigma_{x,k} = \max\left(s_x \, e_k \, r_k,\; L\right) \qquad
\sigma_v = s_v \, V \qquad
\sigma_a = \frac{s_a \, V}{T} \qquad
T = \max\left(\frac{R}{V},\; 3 \, \Delta t\right)
```

| Symbol | Meaning | Setting (default) |
| --- | --- | --- |
| $s_x$ | Uncertainty of the mask center, as a fraction of $r_k$ | `trajectory_position_sigma` (0.35) |
| $s_v$ | Uncertainty of the movement, as a fraction of $V$ | `trajectory_movement_sigma` (1.0) |
| $s_a$ | Normal change of the velocity within the time $T$, as a fraction of $V$ | `trajectory_acceleration_sigma` (1.0) |
| $R$ | Circular equivalent radius of the track: median of $r_k$ | |
| $V$ | Typical speed of the track: median of $\lVert d_k \rVert / \Delta t$ | |
| $T$ | Time in which the feature moves by its radius $R$, at least 3 time steps | |
| $L$ | Length of a pixel | `pixel_radius` |
| $e_k$ | Stronger pull at the ends: 0.35 at the first and last mask, rising to 1 within 3 time steps | `trajectory_end_sigma` (0.35) |

With fewer than 3 measured movements, $V$ comes from the displacement of the mask center over a quarter of the track. $V$ is at least one pixel per time step.

All the uncertainties are fractions of the size and the speed of the track itself, so the same settings serve small convective cells and planetary waves. The factors $\Delta t$ make the result independent of the time step, as long as the data resolve the changes of the track.

### Jumps and wrong movements

Terms 1 and 2 use the Huber function. A normal difference counts with its square, as in a least-squares fit. A difference of more than $c = 1.5$ uncertainties counts only linearly, so a jump of the mask or a wrong movement pulls with a limited force:

```math
\rho(u) = \begin{cases} u^2 & u \le c \\ 2 c u - c^2 & u > c \end{cases}
```

The sum is minimized by repeated weighted least-squares fits, each with the weights $\min(1, c/u)$ of the fit before, until no position changes by more than 1 % of a pixel (30 fits at most).

### Largest distance from the mask

The trajectory must stay within $m \, r_k$ of the mask center, where $m$ is `trajectory_max_offset` (1 radius). Where it is farther away, $\sigma_{x,k}$ is multiplied by 0.7 and the fit is repeated, until no time is left (with a tolerance of 2 %; after 60 repeats, the position is moved to the limit). A mask can be irregular, so a position within this distance can still be outside of the mask.

### Why the step reads the masks

The movement is in the statistics, but the mask centers $x_k$ and the radii $r_k$ are not:

- `meanlat` and `meanlon` are the center of the main feature only. The final mask also includes the features that merged into the track or split from it. For example, for the MCS of 2024 (MRMS), the two centers are more than 10 km apart at 51 % of the times, and more than 50 km at 27 %.
- For MCS, the PF positions in the statistics are those of the single largest PFs, not the center of all the rain of the track.

The step saves the centers that it used (`<mask>_lat_mask`, `<mask>_lon_mask`).

### Why the movement is not added up

The sum of the movements drifts: for example, for the MCS of 2024 (MRMS) it was a median of 238 km away from the center of the cloud mask. The pattern inside the feature does not move like the center of the mask, and the errors add up. The movement is optional: without it (`trajectory_use_movement: False`, or no speed step) the trajectory stays as close to the masks, but it is less smooth, and its steps follow the motion of the feature less closely.

### Positions between the times

There are none: the trajectory has one position per time of the data. The plots connect them with straight lines. The lines look curved because term 3 lets the direction change only a little from one step to the next. For the MCS of 2024 (MRMS), the median change is 3 degrees for the trajectories of the cloud shield and 28 degrees for its mask centers.

## Settings

All of these keys are optional, and the config files in `config/` do not list them. The defaults are in the code (`trajectory_driver` and `trajectory_masks` in [trajectory.py](../pyflextrkr/trajectory.py)). To change one, add it to the config file, for example:

```yaml
run_trajectory: True
trajectory_max_offset: 1.5      # allow a larger distance from the mask center
```

| Key | Default | Meaning |
| --- | --- | --- |
| `trajectory_masks` | `ccs` and `pf` for MCS, otherwise `feature` | `{name: mask variable of the pixel files}` |
| `trajectory_use_movement` | `True` | `False`: smooth the mask centers without the movement |
| `trajectory_max_offset` | `1.0` | Largest distance from the mask center, as a fraction of the circular equivalent radius ($r_k$); `null`: no limit. Smaller: closer to the mask, less smooth |
| `trajectory_position_sigma` | `0.35` | Uncertainty of the mask center, as a fraction of the circular equivalent radius ($r_k$) |
| `trajectory_movement_sigma` | `1.0` | Uncertainty of the movement, as a fraction of the typical speed ($V$) |
| `trajectory_acceleration_sigma` | `1.0` | Normal change of the velocity within the time $T$, as a fraction of the typical speed ($V$). Smaller: smoother |
| `trajectory_end_sigma` | `0.35` | Factor of the uncertainty of the mask center at the first and last mask; `1`: no stronger pull at the ends |

The defaults were chosen with hourly 4-km MCS data and tested without changes on the demo data: convective cells (NEXRAD, 0.5 km, 5 minutes), MCS (Himawari, WRF, IMERG), and daily Z500 anomalies (ERA5).

## Variables in the statistics files

All the variables have the dimensions `[tracks, times]` (one value per track and time in the row tables). `<mask>` is `ccs` or `pf` for MCS tracking, and `feature` for all other feature types. `ccs` is the cold cloud shield (`cloudtracknumber`), and `pf` is the rain or reflectivity (`track_number_for_speed`).

**Trajectory step** (`run_trajectory`):

| Variable | Units | Meaning |
| --- | --- | --- |
| `<mask>_lat_track`, `<mask>_lon_track` | degrees | Smooth trajectory, $p_k$ |
| `<mask>_lat_mask`, `<mask>_lon_mask` | degrees | Center of the final mask, $x_k$ |
| `<mask>_track_offset` | km | Distance between the two |

The trajectory is missing (NaN) before the first and after the last mask. At times without a mask in between, it is there, and the center and the distance are missing.

**Speed step** (`run_speed`): with `speed_ccs: True`, the same variables with the prefix `ccs_` are the movement of the cloud shield, and the ones without a prefix do not change.

| Variable | Units | Meaning |
| --- | --- | --- |
| `movement_distance` | km per time step | Distance of the movement to the next time |
| `movement_distance_x`, `movement_distance_y` | km per time step | Its eastward and northward components, $d_k$ |
| `movement_speed` | m/s | Speed |
| `movement_theta` | degrees | Direction, 0: northward, 90: eastward |
| `movement_u`, `movement_v` | m/s | Eastward and northward components of the speed |

In wind shear, rain and anvil move differently: for the MCS of January and July 2020 (IMERG, 6896 tracks), the two movements differ by more than 20 km/h in 37 % of the tracks, and in 4 % they have opposite directions.

## Test with one year of MCS

MRMS 2024, 422 MCS, hourly. Roughness is the mean change of the hourly step; a reversal is a turn of more than 90 degrees between two steps longer than 20 km.

| Track center | Roughness, median [km] | Tracks with a reversal | Inside the cloud mask |
| --- | --- | --- | --- |
| `meanlat` | 92 | 94 % | 95 % |
| `meanlat_smooth` | 69 | 92 % | 95 % |
| `ccs_lat_mask` | 64 | 89 % | 90 % |
| `ccs_lat_track` (`speed_ccs: True`) | 6 | 3 % | 89 % |

## Run time

Global MCS of 2020 (IMERG, 0.1 degree, 8784 hourly files, 41,307 tracks), one Perlmutter CPU node with 100 workers:

| Step | Rain (`pf`) | Cloud shield (`ccs`) | Both |
| --- | --- | --- | --- |
| Movement (`run_speed`) | 13 min | 15 min | 28 min |
| Trajectory (`run_trajectory`) | 1.7 min | 1.5 min | 2.2 min |

The files of different times are independent, and so are the tracks, so the workers share both. Only the reading and writing of the statistics is done by one process. With a Dask scheduler (`run_parallel: 2`, as in the stats jobs of a campaign with `--stats-nodes`), more nodes make the parallel parts faster. MRMS 2024 (8755 hourly files, 84,647 tracks, dense file of 1 GB), median of 3 runs for the trajectory:

| Workers | Trajectory, cloud and PF | of this, reading the masks | Movement of the cloud shield |
| --- | --- | --- | --- |
| 32 (1 node) | 83 s | 64 s | 185 s |
| 64 (1 node) | 54 s | 36 s | 115 s |
| 100 (1 node) | 46 s | 27 s | 100 s |
| 200 (2 nodes) | 38 s | 21 s | 73 s |

One node is enough for the trajectory step: the fits take 2 to 5 s and the writing 11 s, however many nodes there are. More nodes help the speed step more.

Radar MCS tracking with 5-minute data (MRMS on the 3-km HRRR grid, June 2025, 8641 files, 243,224 tracks, row tables), 64 workers: 2.0 min for the trajectory step with one mask, of this 31 s for reading the masks.

Statistics made before December 2026 with `area_method: latlon` have movement distances and speeds from a mean pixel length. The current code uses the east-west and north-south grid steps, so its values are different away from the equator. `run_trajectory.py` keeps the movement that is in the file.

## Limits

- The step needs longitudes and latitudes in degrees. It does not work for domains in x / y (idealized simulations), periodic or not.
- The trajectory uses later times too, so it cannot be made in real time.
- Features are identified in every frame on its own, so what is one feature at one time can be several at the next, for example a large cloud shield. The feature that continues the track can then be many times larger or smaller, and its center jumps. The trajectory follows within the limit, so a kink can stay. A larger `trajectory_max_offset` removes it.
- With `area_method: fixed`, the movement components are along the grid axes. On a grid that is not aligned with north they are slightly rotated.
- Use `movement_speed` for the propagation speed, not the steps of the trajectory.
