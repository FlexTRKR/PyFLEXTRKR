# Smooth trajectories that stay close to the feature masks

The center of a feature mask (`meanlat`, `meanlon`) jumps when the feature merges, splits, or grows on one side. `meanlat_smooth` and `meanlon_smooth` replace only the points that need a speed above a limit, so most jumps stay. The optional trajectory step adds positions that move smoothly and stay close to the mask, for maps, animations, and composites that follow the feature.

## Use

Every run script has two optional steps after the pixel files are written, because both need the track numbers of the pixels:

```yaml
run_speed: True         # movement by cross-correlation
run_trajectory: True    # smooth trajectories, which use the movement if there is one
speed_ccs: True         # MCS with rain or radar: also the movement of the cold cloud shield
```

For a finished run of any feature type (it needs the pixel files and the statistics, and adds the variables to the statistics):

```bash
python runscripts/run_trajectory.py config.yml                  # the format of the run (stats_format)
python runscripts/run_trajectory.py config.yml --output both    # the .rows folder and the dense netCDF file; also: rows, dense
```

The script calculates a movement that the statistics do not have yet, and adds `movement_u` and `movement_v` to statistics of older versions. `--statistics`, `--stats_path`, and `--pixel_path` are for files with other names than those of the config (Tb-only MCS: `--pixel_path .../mcstracking_tb/<dates>/`).

Draw the new track center on the MCS maps with `--track_center ccs` (or `pf`) in `plot_mcs_tracks.py`, or `--set track_center=ccs` in the animation scripts.

## Variables

Each mask gets five variables `[tracks, times]`. For MCS tracking the masks are `ccs` (`cloudtracknumber`, the cold cloud shield) and `pf` (`track_number_for_speed`: rain or reflectivity). Other feature types have one mask, `feature` (`tracknumber`).

| Variable | Meaning |
| --- | --- |
| `ccs_lat_mask`, `ccs_lon_mask` | Center of the final mask, merged and split clouds included |
| `ccs_lat_track`, `ccs_lon_track` | Smooth trajectory |
| `ccs_track_offset` | Distance between the two [km] |

`meanlat` is the center of the main cloud only, so it differs from `ccs_lat_mask` where other clouds were added to the track.

The speed step writes `movement_speed` [m/s], `movement_theta` (direction), `movement_u` and `movement_v` [m/s], and the distances `movement_distance`, `movement_distance_x`, and `movement_distance_y` [km per time step]. With `speed_ccs: True`, the same variables with the prefix `ccs_` are the movement of the cloud shield, and the others do not change. In wind shear, rain and anvil move differently: for the MCS of January and July 2020 (IMERG, 6896 tracks), the two differ by more than 20 km/h in 37 % of the tracks, and in 4 % they have opposite directions.

## Method

The trajectory of a track is a least-squares fit over all its times with three terms:

1. It stays close to the mask center. The uncertainty of the center is a fraction of the feature radius.
2. Its steps follow the movement from the cross-correlation of the speed step: that of the mask itself (`ccs_movement_distance_x`, `ccs_movement_distance_y`) if there is one, otherwise `movement_distance_x` and `movement_distance_y`.
3. Its velocity changes slowly.

The first two terms are robust: a jump of the mask or a wrong movement pulls with a limited force. Where the trajectory is farther from the mask center than `trajectory_max_offset` radii, the fit is repeated with a stronger pull until it is not. Times without a mask (no PF) or without a movement are bridged; nothing is extrapolated before the first or after the last mask. The pull to the mask center is stronger at the first and last 3 masks, because nothing beyond them pulls the fit outward.

The uncertainties are fractions of the scales of the track itself, so the same settings serve cells of a few km and waves of thousands of km:

- R: median radius of the mask (a circle with the same area).
- V: typical speed, the median of the measured movement. Without a movement, it comes from the displacement of the mask center over a quarter of the track.
- R / V: the time in which the feature moves by its radius, at least 3 time steps.

The movement is optional: without it (`trajectory_use_movement: False`, or no speed step) the trajectory stays as close to the masks, but it is less smooth, and its steps follow the motion of the feature less closely.

The movement is not added up to a position, because the sum drifts: for the MCS of 2024 (MRMS) it was a median of 238 km away from the cloud center. The echo pattern does not move like the center of the mask, and the errors add up.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `trajectory_masks` | see above | `{name: mask variable of the pixel files}` |
| `trajectory_use_movement` | `True` | `False`: smooth the mask centers without the movement |
| `trajectory_max_offset` | `1.0` | Largest distance from the mask center [feature radius]; `null`: no limit. Smaller: closer to the mask, less smooth |
| `trajectory_position_sigma` | `0.35` | Uncertainty of the mask center [feature radius] |
| `trajectory_movement_sigma` | `1.0` | Uncertainty of the movement [typical speed V] |
| `trajectory_acceleration_sigma` | `1.0` | Normal change of the velocity in the time R / V [typical speed V]. Smaller: smoother |
| `trajectory_end_sigma` | `0.35` | Factor of the uncertainty of the mask center at the first and last mask; `1`: no stronger pull at the ends |

The defaults were chosen with hourly 4-km MCS data and tested without changes on the demo data: convective cells (NEXRAD, 0.5 km, 5 minutes), MCS (Himawari, WRF, IMERG), and daily Z500 anomalies (ERA5).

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

Statistics made before December 2026 with `area_method: latlon` have movement distances and speeds from a mean pixel length. The current code uses the east-west and north-south grid steps, so its values are different away from the equator. `run_trajectory.py` keeps the movement that is in the file.

## Limits

- The trajectory uses later times too, so it cannot be made in real time.
- Features are identified in every frame on its own, so a cloud shield can be one feature at one time and several at the next. The feature that continues the track can then be many times larger or smaller, and its center moves by hundreds of km. The trajectory follows within the limit, so a kink can stay. A larger `trajectory_max_offset` removes it.
- With `area_method: fixed`, the movement components are along the grid axes. On a grid that is not aligned with north they are slightly rotated.
- Use `movement_speed` for the propagation speed, not the steps of the trajectory.
