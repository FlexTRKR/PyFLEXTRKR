# **PyFLEXTRKR User Guide**

**Prepared by Zhe Feng** ([zhe.feng@pnnl.gov](mailto:zhe.feng@pnnl.gov))

**Pacific Northwest National Laboratory**

# **1. Running PyFLEXTRKR**

---
All tracking parameters are set in a config file (*config.yml*). Each tracking step writes output files and can be run separately if the output of the previous steps is available. Time-consuming steps therefore run only once. For example, once Steps 1 and 2 (feature identification and linking, see [Section 2](#2-algorithm-and-workflow)) are done for a period, tracking any part of that period only needs Step 3 and later steps.

This guide covers all kinds of tracking. For more detail on one topic, see the [list of documents](docs/README.md).

## 1.1. Preparing input data

PyFLEXTRKR reads gridded data from netCDF files, or from HEALPix Zarr stores for MCS tracking, with Xarray. It supports tracking:

1. Individual convective cells using radar reflectivity data [[Feng et al. (2022), MWR](https://doi.org/10.1175/MWR-D-21-0237.1)]; 
2. MCSs using infrared brightness temperature (Tb) data from geostationary satellites, or outgoing longwave radiation (OLR) data from model simulations, with optional collocated precipitation data [[Feng et al. (2021), JGR](https://doi.org/10.1029/2020JD034202)] or 3D radar reflectivity data [[Feng et al. (2018) JAMES](https://doi.org/10.1029/2018MS001305); [Feng et al. (2019), JCLI](https://doi.org/10.1175/JCLI-D-19-0137.1)] to identify robust MCSs;
3. MCSs together with isolated deep convection (MCS-IDC), using Tb, 3D radar reflectivity and precipitation data [[Li et al. (2021), ESSD](https://doi.org/10.5194/essd-13-827-2021)];
4. Generic 2D objects defined by customizable feature identification functions.

The input data must contain at least 3 dimensions: *time, y, x*, with corresponding coordinates of *time, latitude, longitude*. The *latitude* and *longitude* coordinates can  be either 1D or 2D. But the data must be on a fixed 2D grid (any projection is fine) since PyFLEXTRKR only supports tracking data on 2D arrays. Irregular grids such as those in E3SM or MPAS model must first be regridded to a regular grid before tracking. For MCS tracking from Tb and precipitation, an optional [remap step](docs/tbpf_mcs_workflow.md#the-remap-step) regrids E3SM and SCREAM output as part of the run. Additional variable names and coordinate names are specified in the config file.

The dimension order in the input data does not need to be in *time, y, x*, as the dimensions are internally reordered when the data are read in. 

### Example input data and demos

Each demo script downloads the sample data, runs the tracking and makes quicklook maps and an animation. It works from any folder:

```bash
bash demos/demo_mcs_imergv7_sahel.sh
```

The output goes to a folder below `~/data/demo/`; to use another one, change `dir_demo` at the top of the script. The maps are in the sub-folder `quicklooks_trackpaths`.

| Tracking | Data | Demo | Config | Sample data |
|---|---|---|---|---|
| MCS-IDC | MRMS radar, MergedIR Tb and Stage IV precipitation over the US, 13-15 June 2025 | [demo_mcs_idc_mrms.sh](demos/demo_mcs_idc_mrms.sh) | [config_mcs_idc_mrms_example.yml](config/config_mcs_idc_mrms_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_radar/mrms_mergedir_mcs_idc.tar.gz) |
| MCS, Tb + precipitation | GPM IMERG V07B over the Sahel, August 2025 | [demo_mcs_imergv7_sahel.sh](demos/demo_mcs_imergv7_sahel.sh) | [config_imergv7_mcs_tbpf_sahel.yml](config/config_imergv7_mcs_tbpf_sahel.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/gpm_tb_imergv7_sahel.tar.gz) |
| MCS, Tb + precipitation | GPM IMERG over South America, January 2019 | [demo_mcs_imerg.sh](demos/demo_mcs_imerg.sh) | [config_imerg_mcs_tbpf_example.yml](config/config_imerg_mcs_tbpf_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/gpm_tb_imerg.tar.gz) |
| MCS, Tb + precipitation | Global GPM IMERG V07B, January 2020 | [run_demo_tests.py](tests/run_demo_tests.py) `--demos demo_mcs_imerg_mcsmip` | [config_mcs_tbpf_imergv7_mcsmip_demo.yml](config/config_mcs_tbpf_imergv7_mcsmip_demo.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/gpm_tb_imergv7_global_202001.tar.gz) |
| MCS, Tb + precipitation | WRF 4 km, Tb and rain rate already calculated | [demo_mcs_wrf_tbpf.sh](demos/demo_mcs_wrf_tbpf.sh) | [config_wrf4km_mcs_tbpf_example.yml](config/config_wrf4km_mcs_tbpf_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/wrf_tbpcp.tar.gz) |
| MCS, Tb + precipitation | WRF output files (includes the preprocessing) | [demo_mcs_wrf_tbpf_regrid.sh](demos/demo_mcs_wrf_tbpf_regrid.sh) | [config_wrfregrid_mcs_tbpf_example.yml](config/config_wrfregrid_mcs_tbpf_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/wrfout.tar.gz) |
| MCS, OLR + precipitation | E3SM at 25 km | [demo_mcs_model25km.sh](demos/demo_mcs_model25km.sh) | [config_model25km_mcs_tbpf_example.yml](config/config_model25km_mcs_tbpf_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/e3sm_tbpcp.tar.gz) |
| MCS, OLR + precipitation | NICAM (DYAMOND) | [demo_mcs_dyamond_nicam.sh](demos/demo_mcs_dyamond_nicam.sh) | [config_dyamond_nicam_example.yml](config/config_dyamond_nicam_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/dyamond_nicam_tbpcp.tar.gz) |
| MCS, Tb + precipitation | Idealized clouds | [demo_mcs_tbpf_idealized.sh](demos/demo_mcs_tbpf_idealized.sh) | [config_mcs_idealized.yml](config/config_mcs_idealized.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/idealized_tbpcp.tar.gz) |
| MCS, Tb + precipitation | Idealized clouds, periodic boundaries | [demo_mcs_tbpf_pbc_idealized.sh](demos/demo_mcs_tbpf_pbc_idealized.sh) | [config_mcs_pbc_idealized.yml](config/config_mcs_pbc_idealized.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/MCS_idealized_periodic_2020-01-01_00-00-00.nc) |
| MCS, Tb + 3D radar | WRF 4 km | [demo_mcs_wrf_tbradar.sh](demos/demo_mcs_wrf_tbradar.sh) | [config_wrf_mcs_tbradar_example.yml](config/config_wrf_mcs_tbradar_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_radar/wrf_tbradar.tar.gz) |
| MCS, Tb + 3D radar | GridRad over the US | [demo_mcs_gridrad.sh](demos/demo_mcs_gridrad.sh) | [config_gridrad_mcs_example.yml](config/config_gridrad_mcs_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_radar/gridrad_tbradar.tar.gz) |
| MCS, Tb only | Himawari | [demo_mcs_himawari.sh](demos/demo_mcs_himawari.sh) | [config_himawari_mcs_example.yml](config/config_himawari_mcs_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/himawari_tb.tar.gz) |
| Convective cells | NEXRAD radar, Houston | [demo_cell_nexrad.sh](demos/demo_cell_nexrad.sh) | [config_nexrad500m_example.yml](config/config_nexrad500m_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/radar/nexrad_reflectivity1.tar.gz) |
| Convective cells | ARM C-SAPR2 radar, Argentina | [demo_cell_csapr.sh](demos/demo_cell_csapr.sh) | [config_csapr500m_example.yml](config/config_csapr500m_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/radar/taranis_corcsapr2.tar.gz) |
| Generic features | ERA5 500 hPa geopotential height anomalies | [demo_generic_tracking.sh](demos/demo_generic_tracking.sh) | [config_era5_z500_example.yml](config/config_era5_z500_example.yml) | [download](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/generic/ERA5_z500_anom.tar.gz) |

The other scripts in [`demos/`](demos) use data that are not available for download. They show the commands for other data sets.

### Convective cell data

One reader handles all radar and model data for cell tracking: reflectivity in 2D or 3D, on height or pressure levels, on any fixed grid. Give the names and the grid spacing of your data in the config file:

| Parameter | Explanation |
| --- | --- |
| `reflectivity_varname` | Reflectivity variable |
| `x_dimname`, `y_dimname`, `z_dimname`, `time_dimname` | Dimension names |
| `x_coordname`, `y_coordname`, `z_coordname`, `lon_coordname`, `lat_coordname` | Coordinate variable names |
| `dx`, `dy` | Grid spacing [m] |
| `z_coord_type` | `height` or `pressure`. If not set, it is detected from the data |

The parameter `input_source` of older config files is no longer needed.

### Example code to produce Cartesian gridded radar data

An example Python script to map NEXRAD Level 2 data to a Cartesian grid netCDF file using [PyART](https://github.com/ARM-DOE/pyart) is provided in [`/pyflextrkr/grid_radar_pyart.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/grid_radar_pyart.py).

The gridded radar data produced by the example script can be used for convective cell tracking. An example of the data can be downloaded from: [sample NEXRAD radar data](https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/radar/nexrad_reflectivity1.tar.gz).

Note that the `terrain_file` in the [example radar cell tracking config file](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/config/config_nexrad500m_example.yml) is **optional**. If `terrain_file` is provided, radar reflectivity data below `surface_elevation + sfc_dz_min` is filtered before calculating composite reflectivity to identify convective cells. This helps to minimize ground clutter and anomalous propagation effects on convective cell identification.

**Generating the Terrain_Masking.nc netcdf file:** Use the [`/pyflextrkr/make_terrain_rangemask.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/make_terrain_rangemask.py) script to generate the terrain masking file suited for the radar grids being used for cell tracking. Before running this script, you will need to download the topography (elevation data) file `ETOPO1_Ice_g_gmt4.grd.gz` from [NOAA](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO1/data/ice_surface/grid_registered/netcdf/). Rename the file as `ETOPO1_Ice_g_gmt4.nc` after downloading and then run the python script to obtain the mask terrain output file.


### Example MCS tracking code for WRF

MCSs can be tracked directly from WRF output files with the unified run script, [`run_mcs_tbpf_unified.py`](runscripts/run_mcs_tbpf_unified.py). Set `run_preprocess: True` in the config file to first calculate Tb and rain rate with the pre-processing function for WRF data:
[`/pyflextrkr/preprocess_wrf_tb_rainrate.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/preprocess_wrf_tb_rainrate.py)

The pre-processing function works with standard WRF output data that contains OLR, RAINNC and RAINC. It converts OLR to Tb using a simple empirical relationship and calculates rain rates between consecutive times. An example config file is [`config_wrfregrid_mcs_tbpf_example.yml`](config/config_wrfregrid_mcs_tbpf_example.yml).

For model simulation outputs that contains OLR and rain rate (unlike accumulated precipitation in WRF), set `olr2tb : True` to convert OLR [W/m^2] to Tb [K], and provide `pcp_convert_factor` to convert rain rate to the unit of [mm/hour] in the config file. See example config file: [`config_model25km_mcs_tbpf_example.yml`](config/config_model25km_mcs_tbpf_example.yml).


### Generic feature tracking input data requirement

For tracking generic features, a reader code is needed to produce the variables listed in **Table 1**.

**Table 1. Variables required for generic feature tracking**

| Variable Name in config file | Example Generic Name | Explanation |
| ---------------------------- | -------------------- | -------------- |
| feature_varname              | feature_mask         | A 2D array with features of interest labeled by unique numbers. A simple example is labeling contiguous features with values larger than a threshold, using the SciPy function: [scipy.ndimage.label](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html). |
| nfeature_varname             |	nfeatures            | Number of features in the file.
| featuresize_varname          |	npix_feature         | A 1D array with the number of pixels (i.e., size) for each labeled feature |
| |	time |	Epoch time of the file |

An example of labeling generic features is provided in [`/pyflextrkr/idfeature_generic.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/idfeature_generic.py). The function contains two different methods for labeling features:

* Simple thresholds and connectivity (using [ndimage.label](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) function)
* Watershed segmentation (using [skimage.watershed](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html) function)

After providing the reader code, add it to the [`idfeature_driver.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/idfeature_driver.py), and specify the `feature_type` in the config file (see example [`/config/config_era5_z500_example.yml`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/config/config_era5_z500_example.yml)). Here’s an example for generic feature identification:

```python
if feature_type == "generic":
    from pyflextrkr.idfeature_generic import idfeature_generic as id_feature
```

With this reader code, PyFLEXTRKR will run for any generic feature tracking and produce track statistics and labeled tracked numbers on the native grid (see [Section 2](#2-algorithm-and-workflow) and **Figure 1**). The track statistics contains basic statistics such as *track_duration*, *base_time*, *meanlat*, *meanlon*, *area*, etc. If more feature-specific statistics is desired, they can be added in [`/pyflextrkr/trackstats_func.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/trackstats_func.py). All added track statistics variables in that function will be written in the output track statistics files automatically by the [`/pyflextrkr/trackstats_driver.py`](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/trackstats_driver.py). Refer to the examples from `feature_type == ‘tb_pf’` or `‘radar_cells’` in that function.

## 1.2. Running the tracking code

Activate the PyFLEXTRKR environment (see [Install](README.md#install)), then run the script for your kind of tracking with a config file:

```bash
mamba activate flextrkr
python runscripts/run_mcs_tbpf_unified.py config.yml
```

**Table 2. Run scripts.**

| Tracking | Run script | Details |
| --- | --- | --- |
| MCS from Tb or OLR + precipitation | [run_mcs_tbpf_unified.py](runscripts/run_mcs_tbpf_unified.py) | [MCS workflow](docs/tbpf_mcs_workflow.md) |
| MCS from Tb + 3D radar, with or without isolated deep convection | [run_mcs_tbpf_unified.py](runscripts/run_mcs_tbpf_unified.py) | [MCS-IDC tracking](docs/tbradar_mcs_idc.md) |
| MCS from Tb only | [run_mcs_tb.py](runscripts/run_mcs_tb.py) | |
| MCS from radar features | [run_mcs_radar3d.py](runscripts/run_mcs_radar3d.py) | |
| Convective cells | [run_celltracking.py](runscripts/run_celltracking.py) | [Cell data](#convective-cell-data) |
| Any 2D feature | [run_generic_tracking.py](runscripts/run_generic_tracking.py) | [Generic features](#generic-feature-tracking-input-data-requirement) |

The unified MCS script needs the key `robustmcs_definition` in the config file. It selects how a robust MCS is defined:

| Value | Definition |
| --- | --- |
| `mcsmip` | Simple thresholds of precipitation feature (PF) size, rain rate and rain volume, as used in MCSMIP. Good for models and for comparing data sets |
| `feng21` | PF characteristics that depend on the lifetime, fitted to observations, from Feng et al. (2021) |
| `radar` | PF size with strong convective echo in 3D radar data, from Feng et al. (2019) |

The older `run_mcs_tbpf*.py` scripts are in [`runscripts/legacy/`](runscripts/legacy). [This table](docs/tbpf_mcs_workflow.md#which-script-which-mcs-definition) shows how to replace each one.

## 1.3. Key parameters in the config file

Start from the example in [`config/`](config) that is closest to your data. The flags in **Table 3** and **Table 4** turn the steps on (`True`) or off (`False`). The steps are explained in [Section 2](#2-algorithm-and-workflow) and [Section 3](#3-mcs-tracking-algorithm).

**Table 3. Steps for all feature tracking.**

| Parameter       | Explanation |
| -----------     | ----------- |
| run_idfeature   | Step 1: Identify features from input data |
| run_tracksingle | Step 2: Link features between consecutive pairs of times |
| run_gettracks   | Step 3: Assign track numbers to linked features during the tracking period |
| run_trackstats  | Step 4: Calculate track statistics |
| run_mapfeature  | Step 5: Map tracked feature numbers to native pixel files |

**Table 4. Steps for MCS tracking.**

| Parameter       | Explanation |
| -----------     | ----------- |
| run_idfeature   | Step 1: Identify features from input data |
| run_tracksingle | Step 2: Link features between consecutive pairs of times |
| run_gettracks   | Step 3: Assign track numbers to linked features during the tracking period |
| run_trackstats  | Step 4: Calculate track statistics |
| run_identifymcs | Step 5: Identify MCS based on Tb data |
| run_matchpf     | Step 6: Calculate PF statistics within tracked MCS |
| run_robustmcs   | Step 7: Identify robust MCS based on PF characteristics |
| run_mapfeature  | Step 8: Map tracked MCS numbers to native pixel files |
| run_speed       | Step 9: Calculate MCS movement statistics |
| run_trajectory  | Step 10: Calculate [smooth trajectories](docs/trajectory.md) that stay close to the masks (needs longitudes and latitudes) |

**Optional steps of the unified MCS script:**

| Parameter | Explanation |
| --- | --- |
| run_preprocess | Before Step 1: calculate Tb and rain rate from WRF output files |
| run_remap | Before Step 1: [remap](docs/tbpf_mcs_workflow.md#the-remap-step) raw model output to a regular grid |
| run_dense_netcdf | Write the final statistics as a netCDF file when `stats_format: rows` |
| run_rainmap | Monthly maps of total and MCS precipitation |
| run_monthly_stats | Monthly maps of precipitation and track statistics. Needs `stats_format: rows` |
| run_trackpcp | [Precipitation accumulated along each MCS track](docs/tbpf_mcs_workflow.md#rain-maps-and-the-accumulation-along-the-tracks) |
| run_remap_healpix | Remap the MCS masks to a HEALPix grid |

The parameters in **Table 5** must be set for your data.

**Table 5. Key parameters in the config file.**

| Parameter          | Explanation |
| ------------------ | ----------- |
| startdate          | Start date/time of tracking. E.g., '20200101.0000' |
| enddate            | End date/time of tracking. E.g., '20200901.0000' |
| time_format        | Time format of the input data file name. E.g., `wrf_tb_rainrate_2020-01-01_00:00:00.nc` <br> `time_format` should be `'yyyy-mo-dd_hh:mm:ss'` |
| databasename       | String before the time string in the input data file name. E.g., `wrf_tb_rainrate_2020-01-01_00:00:00.nc`, `databasename` should be `'wrf_tb_rainrate_'` |
| clouddata_path     | Input data file directory |
| root_path          | Tracking output files root directory. All files generated by the tracking will be written in this directory |
| pixel_radius       | Spatial resolution of input data [km]. This is an approximate grid size |
| area_method        | How feature areas are calculated. `fixed` (default): every pixel has the area `pixel_radius`². `latlon`: the [true area of each pixel](docs/area_method_latlon.md) from its latitude and longitude. Use `latlon` for global and other wide latitude-longitude grids |
| datatimeresolution | Temporal resolution of input data [hour] |
| landmask_filename  | Land mask netCDF file name (optional). If provided, then tracked MCS statistics will have a pf_landfrac variable that can be used to distinguish MCS over land or ocean. Set this to an empty string "" if no land mask file is available |
| landmask_varname   | Land mask variable name (optional) |

The parameters in **Table 6** are optional, but useful for many data sets.

**Table 6. Other useful parameters.**

| Parameter | Explanation |
| --- | --- |
| robustmcs_definition | Definition of a robust MCS: `mcsmip`, `feng21` or `radar` ([Section 1.2](#12-running-the-tracking-code)) |
| track_idc | `True`: also keep isolated deep convection. For Tb + 3D radar tracking |
| stats_format | `dense` (default): track statistics in netCDF files. `rows`: compact [row tables](docs/rowstats.md), recommended for months or years of data |
| verify_step_outputs | `True` (default): check the output of each step, and stop if it is incomplete. Only in `run_mcs_tbpf_unified.py` and `run_mcs_radar3d.py` |
| skip_completed_steps | `True`: when a run is started again, skip the steps that are complete. The same scripts only |
| step_profile_dir | Folder for a record of the time, CPU and memory of each step. The same scripts only |
| clouddata_subdir_format | Sub-folders of the input data by date, e.g. `'%Y'` for one folder per year |
| input_sources | Read variables from [separate files](docs/tbradar_mcs_idc.md#input-data), e.g. Tb and precipitation. For Tb + 3D radar tracking |
| input_format, healpix_path, healpix_basename | Read a [HEALPix Zarr store](docs/tbpf_campaign_quickstart.md#example-a-healpix-zarr-store) instead of netCDF files |
| pbc_direction | Periodic boundaries: `none` (default), `x` (global grids), `y` or `both` |
| calendar | `noleap` for model data without 29 February |

All keys of MCS tracking are explained in the [MCS workflow](docs/tbpf_mcs_workflow.md#config-keys-of-this-work) and the [MCS-IDC document](docs/tbradar_mcs_idc.md#config-parameters).

## 1.4. Parallel options and performance

Running in parallel is much faster. Set `run_parallel` in the config file:

**Table 7. Parallel processing options.**

| Parameter          | Explanation |
| ------------------ | ----------- |
| run_parallel       | 0: run in serial. <br> 1: use several processors on one computer or one HPC node (Dask LocalCluster) <br> 2: use several HPC nodes (Dask distributed) |
| nprocesses         | Number of processors to use. Only applicable if run_parallel=1 |
| timeout            | Dask distributed timeout limit [second]. Only applicable if run_parallel=2 |

**On one computer**, 16 processors make a one-month run about 10 times faster than one processor: ~3 min instead of ~30 min for a domain of 690 x 480 pixels with 744 times.

![Time and speedup of a one-month run against the number of processors](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/performance_test_small.png)

The processors share the memory of the computer. If a large data set runs out of memory, use fewer processors, or `stats_format: rows`, which needs much less memory for the statistics.

**On several nodes**, start a Dask scheduler and workers in the Slurm job, and give the scheduler file to the run script:

```bash
python runscripts/run_mcs_tbpf_unified.py config.yml scheduler.json
```

Examples are in [`slurm/`](slurm): [one node](slurm/slurm_dask_example.sh), [several nodes](slurm/slurm_dask_multinode_example.sh) and [Perlmutter at NERSC](slurm/slurm_dask_perlmutter.sh).

**For months or years of MCS tracking**, use a campaign ([Section 1.6](#16-months-or-years-of-data)). A year of global hourly IMERG data at 0.1 degree took 0.93 hours of compute time and 5.7 node-hours. The previous workflow took 4.9 hours and 39 node-hours, or 5.9 hours and 12.8 node-hours, depending on how the jobs were split.

![Node-hours of each step for one year of global tracking, previous and new workflow](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/perf_tbpf_imerg_2020_compare_steps.png)

*Node-hours of each step for the year 2020, on Perlmutter CPU nodes. More figures and the details are in the [performance document](docs/performance_tbpf.md).*

To see where the time goes in your own runs, set `step_profile_dir`, then make the same figures with [collect_campaign_performance.py](Analysis/collect_campaign_performance.py) and [make_performance_tbpf_figures.py](Analysis/make_performance_tbpf_figures.py).

## 1.5. Expected output data

**Table 8. Output files of all feature tracking.**

| Directory         | File Names           | Explanation      |
| ----------------- | -------------------- | ----------------------- |
| `tracking_path_name` | `cloudid_datetime.nc`, `track_datetime.nc` | Identified features and their links between two times, from Steps 1 and 2 |
| `stats_path_name` <br> (Track Statistics) | `tracknumbers_startdate_enddate.nc` | Track numbers output file from Step 3 |
| `stats_path_name` <br> (Track Statistics) | `trackstats_sparse_startdate_enddate.nc` | Track statistics output file from Step 4 (default sparse format) |
| `stats_path_name` <br> (Track Statistics) | `trackstats_startdate_enddate.nc` | Track statistics output file from Step 4 (optional dense format) |
| `pixel_path_name` <br> (Track mask pixel files) | `[pixeltracking_filebase]datetime.nc` | Individual pixel files containing track number masks from Step 5 (Step 8 for MCS) |

**Table 9. More output files of MCS tracking.** With `stats_format: rows`, the statistics are folders with the ending `.rows` instead of `.nc`.

| Directory | File names | Explanation |
| --- | --- | --- |
| `stats_path_name` | `mcs_tracks_*` | MCS from Tb (Step 5) |
| `stats_path_name` | `mcs_tracks_pf_*` | The same, with PF statistics (Step 6) |
| `stats_path_name` | `mcs_tracks_robust_*` | Robust MCS (Step 7) |
| `stats_path_name` | **`mcs_tracks_final_*`** | **Final statistics**, with the movement (Step 9). With `stats_format: rows`, also written as a netCDF file |
| `stats_path_name/monthly` | `mcs_rainmap_YYYYMM.nc` | Monthly rain maps (`run_rainmap`) |
| `stats_path_name/monthly` | `mcs_statsmap_YYYYMM.nc` | Monthly maps of precipitation and track statistics (`run_monthly_stats`) |
| `stats_path_name` | `trackpcp_*` | Precipitation accumulated along the tracks (`run_trackpcp`) |

**Read the statistics.** This works for netCDF files and row tables, and returns an Xarray Dataset:

```python
from pyflextrkr.rowstats import load_trackstats
ds = load_trackstats("stats/mcs_tracks_final_20200101.0000_20210101.0000.rows")
```

To see which variables a row table has, without opening it in Python, use `rowsdump`. It works like `ncdump -h` for netCDF files:

```bash
rowsdump stats/mcs_tracks_final_20200101.0000_20210101.0000.rows
rowsdump config.yml                # choose from the statistics files of a tracking run
```

If you installed PyFLEXTRKR from source before `rowsdump` was added, run `pip install --no-deps --no-build-isolation -e .` once to get the command. See [row tables](docs/rowstats.md) for the format and conversion to netCDF, and [Xarray to Pandas](docs/rowstats_pandas.md) for analysis recipes.

## 1.6. Months or years of data

For MCS tracking, [generate_tbpf_mcstracking_scripts.py](config/generate_tbpf_mcstracking_scripts.py) writes the config files and Slurm jobs of a long run from one template:

1. **Track jobs**, one per month, all at the same time: Steps 1 to 3.
2. **One stats job per year**: [stitches](docs/stitching.md) the track numbers of the months together, then runs the other steps.

A track that crosses a month boundary stays one track.

```bash
cd config
python generate_tbpf_mcstracking_scripts.py -s 2009-01 -e 2009-12 -c my_template.yml -o campaign_2009 \
    --input-dir /path/to/olr_pcp --root-path /path/to/output --account <account> --stats-nodes 4
```

This writes the jobs for you to check. Run the same command with `--submit` to submit them. The [campaign quick start](docs/tbpf_campaign_quickstart.md) explains how to fill in the template for your data. For MCS-IDC tracking, see [these settings](docs/tbradar_mcs_idc.md#many-months-a-campaign).

For other kinds of tracking, [this example script](config/make_tgw_config_slurm_scripts.sh) shows how to make a config file and a Slurm script for each year from templates.

## 1.7. Monthly maps and further analysis

- **During the tracking**: the optional steps `run_rainmap` and `run_monthly_stats` ([Section 1.3](#13-key-parameters-in-the-config-file)) write monthly maps.
- **After the tracking**: the scripts `calc_tbpf_mcs_monthly_*.py` in [`Analysis/`](Analysis) calculate monthly rain maps, statistics maps and Hovmöller diagrams from the output of an earlier run.
- **Maps and animations of the tracks**: see the [visualization guide](visualization/README.md).
- **Statistics and figures**: see the [gallery of statistical analysis](AnalysisGallery.md).

# 2. Algorithm and Workflow

---
**Tracking** in PyFLEXTRKR primarily uses object overlap technique, with an option to use advection estimates (2D cross-correlation) to increase overlap probability. Largest overlap objects are tracked continuously, and smaller overlap objects are marked as merging/splitting.

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/tracking_merging_splitting.gif)


The main workflow of PyFLEXTRKR is illustrated in **Figure 1**. Explanation on the purpose for each of the steps are provided below.

## Step 1. Identify features (parallel)

Identify and label features of interest from individual time frames (**Figure 1a**). 

**Output:** `tracking_path_name/cloudid_yyyymmdd_hhmmss.nc`

## Step 2. Link features in pairs (parallel)

Link features between two consecutive time steps by checking their spatial overlap. If two features from consecutive timesteps (e.g., Feature #3 in Time 1 and feature #4 in Time 2) have an overlap fraction of more than X (*othresh* in config), they are connected in time and their numbers are recorded in pairs (`[3]:[4]`). If more than one feature at a time overlaps with a single feature at an adjacent time, they are all recorded (**Figure 1b**).

**Output:** `tracking_path_name/track_yyyymmdd_hhmmss.nc`

## Step 3. Assign track numbers (serial)

Extend the linked feature pairs between two consecutive time steps from Step 2 to the entire tracking period and assign track numbers. For example, these pairs of feature numbers are linked from time 1 through time 8: `[2]:[2] (time 1-2)`, `[2]:[1] (time 2-3)`, `[1]:[1] (time 3-4)`, `[1]:[2] (time 4-5)`, `[2]:[3] (time 5-6)`, `[3]:[3] (time 6-7)`, `[3]:[4] (time 7-8)`, these features are assigned Track #1 (red color track in **Figure 1c**). Track numbers are incremented with time as each pair of consecutively linked features are processed. To consider situations when two or more features in one timestep are linked to the same feature in another timestep, the largest feature that overlaps is labeled as the continuation of the same track, and those smaller features are labeled as merging and/or splitting of the main track. For example, Track #4 merges with Track #1 at time 4 (light blue color track in **Figure 1c**), and Track 5 splits from Track #2 at time 5 (dark blue color track in **Figure 1c**).

**Output:** `stats_path_name/tracknumbers_startdate_enddate.nc`

## Step 4. Calculate track statistics (parallel)

Reorganize tracks to a format *[tracks, times]*. The *“tracks”* dimension contains the track number, and the *“times”* dimension is the relative time for each track. That is, *times=0* is the initiation time for each track. Square dense arrays are created to store various statistics for the tracks, if a track duration is shorter than the *“times”* dimension, they are filled with missing values (hatched color showing “No Data” in **Figure 1d**). With `stats_format: rows`, the MCS steps after this one store only the entries that exist, as [row tables](docs/rowstats.md). 

For features at the same time, the feature identification file created in Step-1 is processed to calculate various statistics and put back to the *[tracks, times]* format (denoted by color arrows and color blocks in **Figure 1d**), such as location, size, etc. 

In parallel processing, each feature identification file is handled by a task, after the statistics are collected when all the tasks are completed, a single netCDF file containing the track statistics is written. By default, a sparse array format netCDF is written for 2D variables (those that change by *[tracks, times]*, e.g., *base_time*, *area*, etc.) to reduce memory usage and output file size. Optional dense (square) array format can be written by setting `trackstats_dense_netcdf=1` in the config file. A function is also provided in [ft_functions.py](https://github.com/FlexTRKR/PyFLEXTRKR/blob/main/pyflextrkr/ftfunctions.py) `(convert_trackstats_sparse2dense)` to convert sparse track statistics file to dense format.

**Output:** `stats_path_name/trackstats_startdate_enddate.nc`

## Step 5. Map track numbers to native grid (parallel)

Writes the track numbers back to the labeled feature masks on the native pixel-level files at each time. Each labeled feature from Step-1 is written with a unique track number during the tracking period, so that they are the same for the same track across different times (e.g., same color patches denote the same tracked feature in **Figure 1e**).

In parallel processing, the track numbers belonging to the same time are first read from the trackstats file from Step-4, then they are sent to a task to match the feature identification file from Step-1, and a netCDF file is written by the task. 

**Output:** `pixel_path_name/pixeltracking_filebase_yyyymmdd_hhmmss.nc`


![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/PyFLEXTRKR_workflow_illustration_combine1.gif)
**Figure 1.** PyFLEXTRKR key workflow illustration.


# 3. MCS Tracking Algorithm

---
Tracking of MCS consists of a total of ten steps. The first four steps are the same as that shown in **Figure 1**, and the next 5 steps are shown in **Figure 2**. The last step calculates smooth trajectories. Tracking is performed primarily on infrared brightness temperature (Tb) defined cold cloud systems (CCSs, which include cold cloud cores and cold anvils), with optional information provided by precipitation data to improve the identification of robust MCSs.

Since the first 4 steps are the same as tracking any features, the additional steps 5-9 specifically designed for MCSs are explained below:

## Step 5. Identify MCS using Tb area and duration (serial)

Identify MCSs based on the CCS area and duration criteria. A track with CCS area > x km2 and persists for longer than x hour, and contains a cold core is defined as an MCS (**Figure 2a**). Tracks that meet MCS criteria are kept in the track statistics file. Smaller CCSs that merge with or split from those MCSs are also kept. Other tracks that are not associated with MCSs are removed. The CCS thresholds are set in the config file.

If there is no precipitation data available with the Tb data, this step is considered the final step of the MCS identification. The run script [`run_mcs_tb.py`](runscripts/run_mcs_tb.py) then maps the tracked MCS numbers to the pixel-level files.

**Output:** `stats_outpath/mcs_tracks_startdate_enddate.nc`

## Step 6. Calculate PF statistics within tracked MCS (parallel)

Match the collocated precipitation data within MCS cloud masks (including merges and splits) and calculate associated PF statistics, such as PF area, PF major axis length, mean rain rate, rain rate skewness, etc., and record to the track statistics file (**Figure 2b**). Providing an optional land mask input file in this step will yield PF land fraction in the output that can be used to separate land vs. ocean MCSs.
In parallel processing, each cloudid file containing precipitation (produced in Step 1) is handled by a task, after all the PF statistics are collected after the tasks are completed, a single netCDF file containing the original CCS track statistics and the new PF statistics is written.

**Output:** `stats_path_name/mcs_tracks_pf_startdate_enddate.nc`

## Step 7. Identify robust MCS using PF characteristics (serial)

Identify robust MCSs based on the PF statistics and only keep the tracks that are robust MCSs. There are three definitions, selected with `robustmcs_definition` ([Section 1.2](#12-running-the-tracking-code)). **Figure 2c** shows the one of Feng et al. (2021), `feng21`: a track with PF major axis length > 100 km, with PF area, PF mean rain rate, PF rain rate skewness, and heavy rain ratio larger than lifetime dependent thresholds is defined as a robust MCS (**Figure 2c**). The PF thresholds are set in the config file.

**Output:** `stats_path_name/mcs_tracks_robust_startdate_enddate.nc`

## Step 8. Map track MCS numbers to native grid (parallel)

Map the robust MCS track numbers back to original pixel-level domain at each time step (**Figure 2d**). The original pixel-level IR and precipitation data are also stored in the output.

**Output:** `pixel_path_name/startdate_enddate/mcstrack_yyyymmdd_hhmmss.nc`

## Step 9. Calculate MCS movement (parallel)

Calculate robust MCS movement statistics such as movement speed, direction, and add it to the MCS track statistics file (**Figure 2e**).

**Output:** `stats_path_name/mcs_tracks_final_startdate_enddate.nc`

## Step 10. Calculate smooth trajectories (parallel)

Add positions that move smoothly and stay close to the cloud and precipitation masks to the MCS track statistics file ([Smooth trajectories](docs/trajectory.md)). This step is not in **Figure 2**.

**Output:** `stats_path_name/mcs_tracks_final_startdate_enddate.nc`

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/PyFLEXTRKR_workflow_illustration_combine2.gif)
**Figure 2.** PyFLEXTRKR MCS tracking workflow. The first four steps are the same as in Figure 1. Panel (c) shows the `feng21` definition of a robust MCS; `mcsmip` and `radar` use other criteria.