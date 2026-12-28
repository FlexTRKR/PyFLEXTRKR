# CONUS MCS-IDC production, 2002-2026

Everything needed to make the hourly data set of mesoscale convective systems (MCS) and isolated deep convection (IDC) over the US again: the tracking from three radar data sets, the copies on CFS and HPSS, and the monthly animations. The method, the input and the variables are in [tbradar_mcs_idc.md](../../docs/tbradar_mcs_idc.md).

The scripts are for Perlmutter at NERSC, with the paths of the production as defaults. For another system or folder, change [settings.sh](settings.sh) and give the options of the Python scripts.

| Step | Script | What it does |
|---|---|---|
| 1 | [generate_mcs_idc_year_jobs.py](generate_mcs_idc_year_jobs.py) | Writes the config and the job of every radar data set and year, and submits them with `--submit` |
| | [regrid_mrms_linearz.py](regrid_mrms_linearz.py) | MRMS only: regrids the native 3D reflectivity to the 4-km grid in linear Z. Runs inside the job (`--regrid-mrms`) |
| 2 | [backup_to_hpss.sh](backup_to_hpss.sh) | One checked HPSS tar for each radar data set: all output, configs, jobs and code |
| 3 | [copy_to_cfs.sh](copy_to_cfs.sh) | Copies the output without `tracking/` to CFS, compares checksums, and writes the configs with the CFS folder as `root_path` |
| 4 | [submit_animations.sh](submit_animations.sh) | Submits two jobs for each year: `render_year.sh`, then `archive_frames_year.sh` |
| | [render_year.sh](render_year.sh) | Hourly frames ([plot_mcs-idc_tracks.py](../../visualization/examples/plot_mcs-idc_tracks.py)) and one mp4 a month |
| | [archive_frames_year.sh](archive_frames_year.sh) | One checked HPSS tar of the frames of the year, then **deletes the frames from scratch** |

## 1. Tracking

These commands write the 36 configs of the production (GridRad v3.1: 16 years, GridRad v4.2: 14, MRMS: 6). Look at the files, then add `--submit`.

```bash
cd workflows/mcs_idc_conus
ROOT=/path/to/output
python generate_mcs_idc_year_jobs.py --sources gridrad_v3 --years 2002-2017 --root $ROOT --account <account> --nodes 2 --time 02:00:00
python generate_mcs_idc_year_jobs.py --sources gridrad_v4 --years 2008-2021 --root $ROOT --account <account> --nodes 2 --time 02:00:00
python generate_mcs_idc_year_jobs.py --sources mrms --years 2021-2026 --root $ROOT --account <account> --nodes 2 --time 02:00:00 \
    --radar-dir /path/to/linearz/MRMS_radar --regrid-mrms
```

- **Code version**: the jobs run the code of this repository folder. Do not change it while jobs wait or run.
- **MRMS input**: the files in `<input-dir>/MRMS_radar/` are averaged in dBZ. The production uses files averaged in linear Z ([why](../../docs/tbradar_mcs_idc.md#no-echo--99-dbz-in-sl3d)), which `--regrid-mrms` makes from the native 0.01-degree data. Hours that exist are skipped. If the files are there already (they are in HPSS, `MRMS_radar_linearZ_input.tar`), leave out `--regrid-mrms` and keep `--radar-dir`.
- **MRMS 2026** ends on September 30, the last month with input. With more months in `<input-dir>/MRMS_radar/` the same command makes a longer period.

### MRMS regridding: input and weights

`regrid_mrms_linearz.py` reads three things (defaults in the script, or the option):

| Input | Option | Default |
|---|---|---|
| Native 5-minute 3D reflectivity, 0.01 degree | `--native` | `/pscratch/sd/i/iclas2/MRMS/mrms_5min/netcdf/CONUS/MergedReflectivityQC_L33/` |
| Combined hourly files, which name the native scan of every hour | `--combined` | `/global/cfs/cdirs/m2637/zfeng/MergedIR_MRMS_combined/%Y/MRMS_MergedIR_%Y%m%d_%H0000.nc` |
| Bilinear weights from the MRMS to the MergedIR grid (2.6 GB) | `--weights` | `/global/cfs/cdirs/m2637/zfeng/MCS_IDC_PyFLEXTRKR/regrid_weights/MRMS_to_MergedIR_bilinear.nc` |

The native files are on scratch and can be purged. The regridded files are in HPSS (`MRMS_radar_linearZ_input.tar`), so the tracking does not depend on them.

**To make the weights again**, use NCO and ESMF (`ncks`, `ncremap`; here from the conda environment). The folder of the weights has the latitudes and longitudes of the two grids: `mrms_latlon.nc` (3500 x 7000) and `mergir_latlon_conus.nc` (714 x 1621). `ncks` makes a SCRIP file of each grid (about 15 s), and `ncremap` the weights. That took 5 minutes and about 20 GB of memory, so run it on a compute node:

```bash
export PATH=/global/common/software/m1867/python/py312/bin:$PATH
G=/global/cfs/cdirs/m2637/zfeng/MCS_IDC_PyFLEXTRKR/regrid_weights
cd /path/to/new/folder
ncks -O --rgr infer --rgr scrip=SCRIP_MRMS.nc     $G/mrms_latlon.nc         tmp.nc
ncks -O --rgr infer --rgr scrip=SCRIP_MergedIR.nc $G/mergir_latlon_conus.nc tmp.nc
ncremap --no_stdin -a bilinear -s SCRIP_MRMS.nc -g SCRIP_MergedIR.nc -m MRMS_to_MergedIR_bilinear.nc --devnull=No \
    -W "--no_log --ignore_unmapped --src_regional --dst_regional --netcdf4"
```

The file must have 4,629,576 weights (`n_s`). `mrms_latlon.nc` has the rows in the order of the native files, which the weights depend on. The original file was made in November 2026 with the same `ncremap` command, in the repository `AIRSCAPE-PNNL/MRMS_Processing` (`docs/guide_other_grid.md`, section 2).

## 2. HPSS and 3. CFS

Set `RUN` (the `--root` of step 1), `PROD`, `HPSS`, `WORK` and `ACCOUNT` in [settings.sh](settings.sh), or in the environment. An HPSS tar or a config on CFS that exists is not replaced.

```bash
source settings.sh; mkdir -p $WORK/log
for s in gridrad_v3 gridrad_v4 mrms; do
    sbatch -A $ACCOUNT -J hpss_$s -o $WORK/log/%x_%j.log --export=ALL,WF=$WF backup_to_hpss.sh $s
    bash copy_to_cfs.sh $s
done
```

## 4. Animations

```bash
bash submit_animations.sh list        # what would be submitted
bash submit_animations.sh submit
```

The mp4 files go to `$PROD/animations/<source>/<year>/`. Years in `$WORK/submitted.txt` and months that have an mp4 are skipped: remove the line, or the mp4, to make them again.

## What was different in the production

- The GridRad jobs let Dask choose the ports of the workers. Two workers once got the same port, so the jobs now have fixed ports, as the MRMS jobs had.
- The animations of December 2026 were drawn before two changes of the maps: the shading of the MCS has no curved lines any more, and the number of an MCS is at the end of its track.
