# Latitude-Dependent Area Calculation (`area_method: 'latlon'`)

## Overview

This feature adds support for latitude-dependent pixel area calculation in PyFLEXTRKR.
Instead of using a fixed `pixel_radius` (uniform grid assumption), the code can now
compute per-pixel areas from the lat/lon coordinates, producing a 2D array of pixel
areas (km²) that accounts for the convergence of meridians at higher latitudes and for
the map factor and rotation of curvilinear (projected) grids.

This is controlled by a single config parameter:

```yaml
area_method: 'latlon'   # Use latitude-dependent area (new)
# area_method: 'fixed'  # Use uniform pixel_radius² (default, backward compatible)
```

When `area_method` is not specified, it defaults to `'fixed'`, preserving full
backward compatibility.

## Config Parameter

| Parameter     | Type   | Default   | Description |
|---------------|--------|-----------|-------------|
| `area_method` | string | `'fixed'` | `'fixed'`: use `pixel_radius²` for all areas. `'latlon'`: compute per-pixel area from lat/lon (cross product of the x and y grid-step vectors). |

When `area_method: 'latlon'`, a standalone grid area file is pre-computed and saved to:
```
{stats_outpath}/grid_area_from_latlon.nc
```
This file is computed once at the start of tracking and reused by all downstream steps.

**Coordinates stored with low precision.** The area is computed from differences of neighbouring coordinates, so it
inherits their rounding. The 3 km MRMS files on the HRRR grid store latitude/longitude as float32 with coarse rounding:
the area computed from them reaches 9.079 km² (+0.9 %), where the exact Lambert-conformal area is at most 8.9994 km².
That noise matters for thresholds that are exact multiples of the nominal pixel area (`min_cellarea: 81` = 9 pixels of
9 km²: a cell of 8 pixels passes where the computed area exceeds 9 km²). For such grids compute the area once from accurate
coordinates (e.g. the float64 latitude/longitude of the HRRR files) and give it with `grid_area_file` (variables
`grid_area`, `latitude`, `longitude` on the tracking grid; the latitude/longitude are also used by the movement speed).

## Modified Files

### Utility Functions — `pyflextrkr/ft_utilities.py`

New functions added:

- **`compute_grid_area(lat, lon)`** — Computes a 2D pixel area array (km²) from lat/lon
  coordinates: the cross product |x_east·y_north − x_north·y_east| of the grid-step vectors
  (`compute_grid_step_vectors`). Correct on regular lat/lon grids, curvilinear grids
  (e.g. HRRR, WRF Lambert conformal) and across the date line (-180/180 or 0/360).
  Handles single-row/column edge cases. Areas computed before this change (grid x/y step
  lengths multiplied, rotation ignored) were too small on rotated curvilinear grids
  (3 % median, up to 15–20 % at the sides of HRRR/CONUS404) and wrong at the date line:
  delete an existing `grid_area_file` to recompute it.
- **`save_grid_area(grid_area, outfile)`** — Saves grid area to a NetCDF file.
- **`load_grid_area(grid_area_file)`** — Loads grid area from a NetCDF file.
- **`load_grid_latlon(grid_area_file)`** — Loads the 2D latitude and longitude from the same file.
- **`compute_grid_step_vectors(lat2d, lon2d)`** — East and north distance (km) of one grid step in x
  and in y at every pixel, for any lat/lon grid.
- **`get_pixel_area(config)`** — Returns the 2D pixel area array (cached via
  `load_grid_area`) or `None` if `area_method != 'latlon'`.
- **`get_feature_area(pixel_area, feature_mask, feature_labels)`** — Computes area of
  labeled features using per-pixel areas.
- **`get_mean_pixel_length(pixel_area, feature_mask_indices=None)`** — Returns mean
  pixel side length (km), optionally restricted to specific indices.
- **`precompute_grid_area(config, first_file=None)`** — Pre-computes and saves the
  grid area file at the start of tracking. Reads lat/lon from the first data file
  (NetCDF) or landmask file (Zarr).

Updated functions:
- **`load_config()`** — Reads `area_method` from config, sets `grid_area_file` path.
- **`get_mean_pixel_length()`** — Updated to support domain-wide mean: when
  `feature_mask_indices` is `None` and `pixel_area` is 2D, returns
  `sqrt(nanmean(pixel_area))` instead of raising an error.

### Feature Identification — Driver & Cloud ID

- **`pyflextrkr/idfeature_driver.py`** — Calls `precompute_grid_area()` before
  parallel feature identification loops.
- **`pyflextrkr/idclouds_tbpf.py`** — Loads `pixel_area` via `get_pixel_area()`.
  Passes it to `sort_renumber2vars()`, `label_and_grow_cold_clouds()`, and
  `futyan3()`.
- **`pyflextrkr/idclouds_sat.py`** — Same pattern as `idclouds_tbpf.py`. Passes
  `pixel_area` to `futyan3()`.
- **`pyflextrkr/ftfunctions.py`** — `sort_renumber2vars()` accepts optional
  `grid_area` parameter. When provided, `min_cellpix` is treated as an area
  threshold and converted to pixel count using mean pixel area. `adjust_axis()`
  updated to use `get_pixel_area()` and `get_mean_pixel_length()` instead of
  `pixel_radius` for computing `width_thresh`.

### Alternative Cloud ID — `pyflextrkr/futyan3.py`

- Accepts optional `pixel_area` parameter (scalar or 2D array).
- When `pixel_area` is provided, uses it directly instead of computing
  `pixel_radius ** 2`.
- Feature area calculation handles 2D `pixel_area` by summing per-pixel areas
  via `np.sum(pixel_area[feature_idx])` instead of `feature_pixels * pixel_area`.

### Cloud Labeling — `pyflextrkr/label_and_grow_cold_clouds.py`

- Accepts optional `pixel_area` parameter.
- Uses area-based thresholding for `sort_renumber` and the no-core branch.
- Handles periodic boundary conditions (PBC) by extending `pixel_area` via
  `pad_and_extend`.

### Track Statistics — `pyflextrkr/trackstats_func.py`

- Loads `pixel_area` from the grid area file.
- Five area calculations updated (corecold area, core area, cold area for Tb;
  core area, cell area for radar) to use `np.nansum(pixel_area[indices])` when
  `area_method == 'latlon'`.

### Track Statistics Driver — `pyflextrkr/trackstats_driver.py`

- Computes `pixel_length_km_stats` — a 4-element array `[mean, median, min, max]`
  of pixel side lengths (km) across the domain.
- Saves `pixel_length_km_stats` and `pixel_length_km_stats_description` as global
  attributes in both sparse and dense trackstats output files.
- For `area_method: 'fixed'`, all four values equal `pixel_radius`.

### Track Statistics I/O (deprecated) — `pyflextrkr/netcdf_io_trackstats.py`

- `write_trackstats_tb()` and `write_trackstats_radar()` add
  `pixel_length_km_stats` (scalar `pixel_radius` repeated as `[pl, pl, pl, pl]`)
  and `pixel_length_km_stats_description` global attributes for consistency.

### Track Statistics (deprecated) — `pyflextrkr/trackstats_single.py`

- Accepts optional `config` parameter.
- Uses per-pixel area for equivalent radius and regionprops scaling.

### Tb+PF Matching — `pyflextrkr/matchtbpf_func.py`

- Loads `pixel_area` once before the cloud loop (efficiency improvement).
- Subsets to `sub_pixel_area` per cloud for PF area calculations.
- Measures the shape statistics of the PFs (major/minor axis, aspect ratio, orientation,
  eccentricity, perimeter) in km from the local grid steps (`feature_shape.py`, see
  "Shape statistics in km" below); `area_method: 'fixed'` keeps regionprops × `pixel_radius`.
- PF area computed via `np.nansum(sub_pixel_area[pf_indices])`.
- Minimum PF size (`pf_link_area_thresh`): the minimum number of pixels of each PF is
  `ceil(pf_link_area_thresh / mean pixel area of that PF)` (`ft_utilities.remove_features_below_local_min`),
  so the threshold follows the latitude of the PF. Before, one count from the mean pixel area of the
  cloud's bounding box was used for all PFs of the cloud. With a uniform pixel area both are the same.
- Computes `total_volrain` and `total_heavyvolrain` as per-pixel area-weighted
  sums: `np.nansum(rainrate * pixel_area)`.

### Tb+Radar Matching — `pyflextrkr/matchtbradar_func.py`

- Same pattern as `matchtbpf_func.py`: loads `pixel_area` once, subsets per cloud.
- Convective core stats (`calc_cc_stats`) and PF stats (`calc_pf_stats`) updated
  with per-pixel area arrays.
- All area-related outputs (ccarea, pfarea, sfarea, echotop areas) use per-pixel
  summation.
- Minimum sizes of the convective cores (`mcs_core_min_area`) and PFs (`pf_link_area_thresh`)
  per feature from its own mean pixel area, as in `matchtbpf_func.py`.
- Computes `total_volrain` and `total_heavyvolrain`.

### Steiner Classification — `pyflextrkr/steiner_func.py`, `idfeature_radar3d.py`, `idcells_reflectivity.py`

- `mod_steiner_classification(..., pixel_area=None)`: with the 2D pixel area (`area_method: 'latlon'`) the
  minimum core and cell areas (`min_corearea`, `min_cellarea`) are converted to pixels per core / cell with
  its own mean pixel area: `int(min_area / mean area)`, the same truncation as `int(min_area / (dx*dy))`
  before. `idfeature_radar3d.py` and `idcells_reflectivity.py` pass it under `latlon`.
- Not changed: the background radius, the convective radius step function, `conv_dilate_radius_km`,
  `radii_expand` and `conv_dilate_overwrite_radius_km` are kernels in pixels from the config `dx` / `dy`.
  They are radar algorithms on (nearly) equal-distance grids; on the HRRR grid the true grid step is
  2.87–3.00 km for `dx: 3000`, i.e. these radii are up to 4.4 % too small in the south of CONUS.

### Precipitation by Feature Class — `pyflextrkr/trackpcp_driver.py`, `trackpcp_func.py`

- PF shape statistics in km (`feature_shape.py`, see below).
- Local boxes (`trackpcp_box_km`, e.g. 15/45/99 km): under `latlon` a box of L km has
  `round(L / y step)` × `round(L / x step)` pixels (odd), with the grid-step lengths at the centre of the
  track's swath (`local_box_sizes`). Before, one square size `round(L / sqrt(mean pixel area))` was used
  everywhere (a 99 km box was 70 km wide in x at 45° N on a 0.1° grid).
- `cluster_area_km2` / `cluster_vol_1e6m3`: sum of the area of the cluster's own pixels instead of the
  pixel count × the mean area of the swath.
- Minimum PF area (`trackpcp_pf_min_area`): per PF from its own mean pixel area.
- Fixed: step 1 (`reduce_by_track`) indexed the 2D pixel area with flat pixel indices and stopped with an
  `IndexError`, so `run_trackpcp` did not run with `area_method: 'latlon'` before.
- `area_method: 'fixed'`: unchanged (square boxes, pixel count × area).

### Movement Speed — `pyflextrkr/movement_speed.py`

- The movement is measured in grid steps. Each feature gets the **distance towards the east and
  north of one grid step in x and one grid step in y**, averaged over its pixels (union of both time
  steps): `get_feature_grid_step()`, from the latitude/longitude in `grid_area_from_latlon.nc` with
  `compute_grid_step_vectors()` (`ft_utilities.py`). `pixel_movement_to_km()` adds the two vectors.
- Works for regular lat/lon grids (latitudes in either order, any longitude convention, features
  across the date line) and curvilinear / projected grids (e.g. HRRR).
- **Components**: `movement_distance_x` / `movement_distance_y` are zonal (+ eastward) and meridional
  (+ northward), `movement_theta` is the compass direction, on every grid. With
  `area_method: 'fixed'` they are along the grid x and y directions, as before.
- Final statistics made this way have the global attribute `movement_components`. Files made with
  `area_method: 'latlon'` **without** this attribute used one length for x and y,
  `sqrt(mean pixel area)`: on a regular lat/lon grid with equal spacing in degrees the zonal component is
  too large by `1/sqrt(cos(lat))` (14 % at 40°, 32 % at 55°) and the meridional one too small by
  `sqrt(cos(lat))` (12 % at 40°, 24 % at 55°); see issue FlexTRKR/PyFLEXTRKR#155.

### Robust MCS Classification (SAAG & MCSMIP) — `pyflextrkr/robustmcspf_saag.py`

- Uses pre-computed `total_volrain` directly from the stats file instead of
  `total_rain * pixel_radius²`.
- Removed `pixel_radius` config extraction (no longer needed).

### Advection — `pyflextrkr/advection_tiles.py`

- Uses `get_pixel_area()` and `get_mean_pixel_length()` to compute `dx` and `dy`
  instead of reading `pixel_radius` directly from config.
- Not changed for `latlon`: the advection is measured in pixels and given back in pixels, so the
  domain-mean length only enters the speed in m/s (output and `advection_max_movement_mps`), on the small
  radar domains where the advection is used.

### Cold Pool Identification — `pyflextrkr/idcoldpool.py`

- Uses `get_pixel_area(config, latitude=lat2d, longitude=lon2d)` for grid cell
  area instead of `pixel_radius**2`.
- Removed unused `pixel_radius` extraction.

### 3D Storm Labeling — `pyflextrkr/sl3d_func.py`

- WRF branch uses `get_pixel_area()` and `get_mean_pixel_length()` to compute
  `ngrids` instead of dividing by `pixel_radius`.

### Robust MCS Radar — `pyflextrkr/robustmcs_radar.py`

- Removed dead code: `pixel_radius = config["pixel_radius"]` was extracted but
  never used.

## New Output Variables / Attributes

Two new variables are added to the Tb+PF and Tb+Radar matching output files:

| Variable            | Units       | Description |
|---------------------|-------------|-------------|
| `total_volrain`     | mm/h km²   | Total volumetric precipitation under cold cloud shield |
| `total_heavyvolrain`| mm/h km²   | Total heavy volumetric precipitation under cold cloud shield |

These are computed as `sum(rainrate_i × area_i)` per pixel, which is physically
correct for non-uniform grids. For `area_method: 'fixed'`, they equal
`total_rain × pixel_radius²` (backward compatible).

New global attributes added to trackstats output files:

| Attribute                         | Type        | Description |
|-----------------------------------|-------------|-------------|
| `pixel_length_km_stats`           | float[4]    | Pixel side length `[mean, median, min, max]` in km |
| `pixel_length_km_stats_description` | string    | Description of the stats array |

## Usage Patterns Addressed

| Pattern | Description | Example | Solution |
|---------|-------------|---------|----------|
| A | `npix × pixel_radius²` → area | Cloud/PF area | `np.nansum(pixel_area[indices])` |
| B | `area_thresh / pixel_radius²` → min pixels | Min feature size | `area_thresh / np.nanmean(sub_pixel_area)` |
| C | `regionprops × pixel_radius` → km | Major axis, perimeter | `regionprops × mean_pixelength` |
| D | Movement displacement × pixel_radius | Speed calculation | Per-feature east/north distance of the x and y grid steps |
| E | Rain rate sum × pixel_radius² → vol rain | Volumetric rain | `sum(rainrate × pixel_area)` per pixel |

## Shape statistics in km — `pyflextrkr/feature_shape.py`

Before, with `area_method: 'latlon'`, the major/minor axis and perimeter from regionprops (in pixels) were multiplied by one
length, `sqrt(nanmean(pixel_area))` of the whole domain (10.11 km on the 0.1° 60S–60N grid). One grid step is
`R cos(lat) dlon` in x and `R dlat` in y, so lengths along x were too long by `L / (R cos(lat) dlon)` (+41 % at 50°) and
lengths along y too short by `L / (R dlat)` (−9 %). Now (`area_method: 'latlon'` only):

- every pixel of the feature is placed on the local east/north plane in km: its offset from the feature centroid in grid
  steps times the grid-step vectors of that pixel (`ft_utilities.compute_grid_step_vectors`, east/north km of one step in
  x and y, also on curvilinear grids such as HRRR). The major/minor axis (4·sqrt of the eigenvalues), orientation and
  eccentricity follow with the formulas of regionprops;
- the orientation is the angle between north and the major axis, positive towards east (−90 to 90°); on a regular grid with
  latitude increasing along y this is the regionprops convention;
- the perimeter keeps the regionprops definition and is converted with the mean km per pixel unit along the boundary
  (ratio of Cauchy-Crofton lengths on 8 lattice directions with the local and with unit grid steps); with square pixels it
  is exactly regionprops × pixel length.

Used by `matchtbpf_func.calc_pf_stats`, `matchtbradar_func.calc_pf_stats` / `calc_cc_stats`, `trackstats_func`
(radar_feature: majoraxis, minoraxis, orientation, eccentricity, conv_majoraxis), `regionprops_func` and
`trackpcp_func.precip_features`. Tests: `tests/test_feature_shape_latlon.py`.

