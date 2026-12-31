# **PyFLEXTRKR: a Flexible Feature Tracking Python Software for Convective Cloud Analysis**

[![Conda](https://img.shields.io/conda/vn/conda-forge/pyflextrkr)](https://anaconda.org/conda-forge/pyflextrkr) [![Documentation](https://img.shields.io/badge/docs-website-blue)](https://flextrkr.github.io/PyFLEXTRKR/) [![DOI](https://img.shields.io/badge/DOI-10.5194%2Fgmd--16--2753--2023-blue)](https://doi.org/10.5194/gmd-16-2753-2023)

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/cover_image.png)

The Python FLEXible object TRacKeR (PyFLEXTRKR) tracks **any 2D objects** in gridded data and handles merging and splitting explicitly. It has specific capabilities to track convective clouds from radar, satellite and model data. It runs on a laptop or on many nodes of an HPC system, for data sets up to years of global kilometer-scale output.

**[Documentation website](https://flextrkr.github.io/PyFLEXTRKR/)** · **[User guide](UserGuide.md)** · **[All documents](docs/README.md)** · **[Analysis gallery](AnalysisGallery.md)**

## What it can track

| Feature | Input data | Start here |
|---|---|---|
| **Convective cells** | Radar reflectivity, observed or simulated | [NEXRAD demo](demos/demo_cell_nexrad.sh) |
| **Mesoscale convective systems (MCS)** | Infrared brightness temperature (Tb) or outgoing longwave radiation (OLR), with precipitation | [MCS workflow](docs/tbpf_mcs_workflow.md) |
| **MCS and isolated deep convection (MCS-IDC)** | Tb, 3D radar reflectivity and precipitation | [MCS-IDC tracking](docs/tbradar_mcs_idc.md) |
| **Any 2D feature** | Geopotential height anomalies, vorticity, cold pools, ... | [Generic tracking demo](demos/demo_generic_tracking.sh) |

The data must be on a fixed 2D grid with the dimensions *time, y, x*. MCS tracking also reads **HEALPix** data in Zarr stores ([example](docs/tbpf_campaign_quickstart.md#example-a-healpix-zarr-store)). Unstructured model output must be regridded first; for MCS tracking from Tb and precipitation, an [optional step](docs/tbpf_mcs_workflow.md#the-remap-step) does this. Details are in the [user guide](UserGuide.md#11-preparing-input-data).

## Install

Use [mamba](https://github.com/conda-forge/miniforge) (included in Miniforge). It resolves the dependencies much faster than conda. The released package needs Python 3.12 or later; an installation from source works with Python 3.11 or later.

**The released package:**

```bash
mamba create -n flextrkr -c conda-forge pyflextrkr
mamba activate flextrkr
```

**The latest source code**, with the demos, the example configs and the packages for maps and animations:

```bash
git clone https://github.com/FlexTRKR/PyFLEXTRKR.git
cd PyFLEXTRKR
mamba env create -n flextrkr -f environment.yml
mamba activate flextrkr
pip install -e .
```

## Quick start

With the source code installed, this demo downloads sample data, tracks convective cells and makes an animation:

```bash
bash demos/demo_cell_nexrad.sh
```

The output goes to `~/data/demo/`. To use another folder, change `dir_demo` at the top of the script.

To track your own data, copy the example config closest to your data from [`config/`](config), edit the paths, dates and variable names, and run:

```bash
python runscripts/run_mcs_tbpf_unified.py my_config.yml     # MCS, from Tb + precipitation or Tb + radar
python runscripts/run_celltracking.py my_config.yml         # convective cells
python runscripts/run_generic_tracking.py my_config.yml     # any 2D feature
```

## Examples

### MCS and isolated deep convection over the US

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_idc_mrms_20250613_3days_trajectory.gif)

*Tb (left) and radar reflectivity (right), 13-15 June 2025. MCSs have purple tracks and numbers; isolated deep convection has thin yellow outlines. [Method and settings](docs/tbradar_mcs_idc.md)*

### Global MCSs from satellite Tb and precipitation

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_global_imerg_2days.gif)

*GPM Tb (top) and IMERG precipitation with the tracked MCSs shaded (bottom), 1-2 January 2025. [How to make this map](docs/visualization/global_mcs_animation.md)*

### Convective cells from a NEXRAD radar

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/cell_nexrad_20140807_trajectory.gif)

*Composite reflectivity near Houston, 7 August 2014, with cell outlines, and tracks colored by lifetime. [Demo](demos/demo_cell_nexrad.sh)*

### Regional MCSs over the Sahel

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_sahel_2days_trajectory.gif)

*Tb (top) and IMERG V07B precipitation (bottom), 22-23 August 2025. [Demo](demos/demo_mcs_imergv7_sahel.sh)*

### MCSs in a WRF simulation

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_wrf_tbze_2days_trajectory.gif)

*Simulated Tb (left) and radar reflectivity (right), 7-8 May 2015. [Demo](demos/demo_mcs_wrf_tbradar.sh)*

### 500 hPa geopotential height anomalies

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/generic_z500_1979_trajectory.gif)

*ERA5, June to August 1979, one frame per day. [Demo](demos/demo_generic_tracking.sh)*

More demos, including Himawari Tb, 25-km climate model output and idealized data, are in [`demos/`](demos) and listed in the [user guide](UserGuide.md#example-input-data-and-demos). The projection, region, colors and track style of the maps can be changed: see the [visualization guide](visualization/README.md).

## Months to years of data

- **Campaigns**: a generator writes the Slurm jobs of a long run from one config file. Months are tracked at the same time and then [stitched](docs/stitching.md), so tracks continue across month boundaries. [Quick start](docs/tbpf_campaign_quickstart.md)
- **Speed**: a year of global hourly 0.1 degree data takes about 1 hour of compute time and 6 node-hours on Perlmutter CPU nodes, 5 to 6 times faster than the previous workflow. [Measurements](docs/performance_tbpf.md)
- **Compact statistics**: track statistics can be stored as [row tables](docs/rowstats.md) that open directly in [Pandas](docs/rowstats_pandas.md), next to the usual netCDF file.
- **Ready-made products**: optional steps write [monthly rain maps](docs/tbpf_mcs_workflow.md#rain-maps-and-the-accumulation-along-the-tracks) and the [precipitation along each track](docs/track_precipitation.md).

## Analyze the results

The [gallery of statistical analysis](AnalysisGallery.md) shows what can be done with the tracking output, with the notebooks that make the figures.

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/imerg_wrf_mcs_rainmap_annual_2018-2019.gif)

![](https://github.com/FlexTRKR/PyFLEXTRKR/releases/download/docs-assets/mcs_composite_evolution_Amazon_land_crop.png)

## Get help

Report problems and ask questions in the [GitHub issues](https://github.com/FlexTRKR/PyFLEXTRKR/issues).

## References

If you use PyFLEXTRKR, please cite:

Feng, Z., Hardin, J., Barnes, H. C., Li, J., Leung, L. R., Varble, A., & Zhang, Z. (2023). PyFLEXTRKR: a flexible feature tracking Python software for convective cloud analysis. *Geosci. Model Dev.*, 16(10), 2753-2776. [https://doi.org/10.5194/gmd-16-2753-2023](https://doi.org/10.5194/gmd-16-2753-2023)

Papers on the tracking methods:

- **Convective cells**: Feng, Z., Varble, A., Hardin, J., Marquis, J., Hunzinger, A., Zhang, Z., & Thieman, M. (2022). Deep Convection Initiation, Growth, and Environments in the Complex Terrain of Central Argentina during CACTI. *Monthly Weather Review*, 150(5), 1135-1155. [https://doi.org/10.1175/MWR-D-21-0237.1](https://doi.org/10.1175/MWR-D-21-0237.1)
- **MCS, Tb and precipitation**: Feng, Z., Leung, L. R., Liu, N., Wang, J., Houze, R. A., Li, J., et al. (2021). A Global High-Resolution Mesoscale Convective System Database Using Satellite-Derived Cloud Tops, Surface Precipitation, and Tracking. *Journal of Geophysical Research: Atmospheres*, 126(8). [https://doi.org/10.1029/2020JD034202](https://doi.org/10.1029/2020JD034202)
- **MCS, Tb and radar**:
  - Feng, Z., Leung, L. R., Houze, R. A., Hagos, S., Hardin, J., Yang, Q., et al. (2018). Structure and Evolution of Mesoscale Convective Systems: Sensitivity to Cloud Microphysics in Convection-Permitting Simulations Over the United States. *Journal of Advances in Modeling Earth Systems*, 10(7), 1470-1494. [https://doi.org/10.1029/2018MS001305](https://doi.org/10.1029/2018MS001305)
  - Feng, Z., Houze, R. A., Leung, L. R., Song, F., Hardin, J. C., Wang, J., et al. (2019). Spatiotemporal Characteristics and Large-scale Environments of Mesoscale Convective Systems East of the Rocky Mountains. *Journal of Climate*, 32(21), 7303-7328. [https://doi.org/10.1175/JCLI-D-19-0137.1](https://doi.org/10.1175/JCLI-D-19-0137.1)
  - Feng, Z., Chen, X., & Leung, L. R. (2024). How Might the May 2015 Flood in the U.S. Southern Great Plains Induced by Clustered MCSs Unfold in the Future? *Journal of Geophysical Research: Atmospheres*, 129(8), e2023JD039605. [https://doi.org/10.1029/2023JD039605](https://doi.org/10.1029/2023JD039605)
- **MCS and isolated deep convection**: Li, J., Feng, Z., Qian, Y., & Leung, L. R. (2021). A high-resolution unified observational data product of mesoscale convective systems and isolated deep convection in the United States for 2004-2017. *Earth Syst. Sci. Data*, 13, 827-856. [https://doi.org/10.5194/essd-13-827-2021](https://doi.org/10.5194/essd-13-827-2021)
