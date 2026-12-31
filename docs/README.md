# PyFLEXTRKR documentation

New here? Start with the [README](../README.md) to install PyFLEXTRKR and run a demo, then read the [user guide](../UserGuide.md). The same pages, with a search box and a reference of all functions, are on the [documentation website](https://flextrkr.github.io/PyFLEXTRKR/).

## Start

| Document | What it is for |
|---|---|
| [User guide](../UserGuide.md) | Prepare input data, set up the config file, run the tracking, understand the algorithm and the output |
| [Analysis gallery](../AnalysisGallery.md) | Examples of statistical analysis of the tracking output, with notebooks |

## MCS tracking

| Document | What it is for |
|---|---|
| [MCS campaign quick start](tbpf_campaign_quickstart.md) | Track months or years of Tb (or OLR) and precipitation: what to fill in, how to submit the jobs, how to check the results |
| [Tb + precipitation MCS workflow](tbpf_mcs_workflow.md) | Full reference: MCS definitions, config keys, campaigns, remapping of model output, rain maps, troubleshooting |
| [Tb + 3D radar MCS and isolated deep convection](tbradar_mcs_idc.md) | Method, input data, settings and output of MCS-IDC tracking, lifecycle stages, comparison with the IDL version |
| [Performance of a year of tracking](performance_tbpf.md) | Measured time, node-hours and disk space, step by step |

## General options

| Document | What it is for |
|---|---|
| [Row-based track statistics](rowstats.md) | The compact table format (`stats_format: rows`), how to read and convert it, the `rowsdump` command |
| [Smooth trajectories](trajectory.md) | Smooth paths of the tracked features for maps and animations: use, plots, variables, method, settings |
| [From Xarray to Pandas](rowstats_pandas.md) | Recipes to analyze the row tables with Pandas |
| [Stitching](stitching.md) | Track periods separately and join their track numbers |
| [True pixel areas](area_method_latlon.md) | Areas from latitude and longitude (`area_method: latlon`) for global and other wide grids |
| [Precipitation along the tracks](track_precipitation.md) | Match precipitation data to tracked features |

## Maps

| Document | What it is for |
|---|---|
| [Visualization guide](../visualization/README.md) | Overview of all plot scripts, with examples |
| [MCS maps](visualization/mcs_maps.md) | Tb with precipitation or radar reflectivity, or Tb only |
| [MCS-IDC maps](visualization/mcs_idc_maps.md) | MCS and isolated deep convection on one map |
| [Global MCS animation](visualization/global_mcs_animation.md) | The global Robinson map |
| [Convective cell maps](visualization/cell_maps.md) | Radar reflectivity with cell tracks |
| [Generic feature maps](visualization/generic_maps.md) | Any 2D field with its tracks |
| [x / y domain maps](visualization/cartesian_maps.md) | Idealized simulations and periodic domains, without a map |
| [Shared options](visualization/options.md) | Projection, region, colors, track style, halo |
| [Animations](visualization/animations.md) | Playback speed, video quality and file size |
| [IDL FLEXTRKR MCS-IDC maps](visualization/idl_flextrkr_mcsidc_maps.md) | Maps of the older IDL data set |

## For developers

| Document | What it is for |
|---|---|
| [Image analysis functions](image_analysis_functions.md), [Where image analysis is used](image_analysis_usage.md) | The image analysis library calls behind the feature identification |
| [Structure of the visualization code](visualization/structure.md) | Which module does what, and where to change it |
| [Old plot scripts and their new commands](visualization/inventory.md) | For scripts that use the old names in `Analysis/` |
| [Tests](../tests/README.md), [Visualization tests](visualization/testing.md) | How to run the tests, and what they check |
| [Documentation images](docs_assets.md) | Where images are stored, and how to add one |
| [Documentation website](website/README.md) | How the website is built and updated |
