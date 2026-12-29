#!/usr/bin/env python
r"""
Make the sample data of the MCS-IDC demo (demos/demo_mcs_idc_mrms.sh, tar file mrms_mergedir_mcs_idc.tar.gz): hourly combined files of MergedIR
brightness temperature, MRMS 3D radar reflectivity, Stage IV precipitation and the ERA5 melting level over the contiguous US, on the MergedIR grid.

The files are copies of the combined files MRMS_MergedIR_YYYYMMDD_HHMMSS.nc with two changes that make them smaller: only the height levels that the
tracking uses are kept (sl3d_heights of config/config_mcs_idc_mrms_example.yml: 1, 2, ..., 19 km), and the compression is stronger. The stored values
do not change (the packed integers are copied, not unpacked).

The default period, 13 June 2025 06 UTC to 15 June 2025 05 UTC (48 hours), was chosen because most of its MCS and isolated deep convection (IDC) start
and end inside it.

Usage (48 files, a few minutes with one process):
    python make_mrms_mcs_idc_sample.py /path/to/work/mcs_idc_sample --tar /path/to/mrms_mergedir_mcs_idc.tar.gz
The output folder gets one sub-folder per year (clouddata_subdir_format '%Y' of the config), and the tar file has the same structure.
"""
import argparse
import datetime
import os
import tarfile

import numpy as np
import pandas as pd
import xarray as xr

INPUT_DIR = '/global/cfs/cdirs/m2637/zfeng/MergedIR_MRMS_combined/'
SCRIPT = 'preprocess/make_mrms_mcs_idc_sample.py (PyFLEXTRKR)'


def make_file(input_file, output_file, heights, complevel):
    """
    Copy one combined file with fewer height levels and a stronger compression.

    Args:
        input_file: string
            Combined file MRMS_MergedIR_YYYYMMDD_HHMMSS.nc.
        output_file: string
            File to write (replaced if it exists).
        heights: array-like of float
            Height levels to keep [m].
        complevel: int
            zlib compression level, 1-9.

    Returns:
        None

    Raises:
        KeyError: if a height is not a level of the input file.
    """
    # mask_and_scale=False: the packed integers and their attributes (scale_factor, _FillValue) are copied as they are
    with xr.open_dataset(input_file, mask_and_scale=False, decode_times=False) as ds:
        ds = ds.sel(heightAboveSea=np.asarray(heights, dtype=float)).load()
    ds.attrs['sample_data'] = (f'Sample data of the PyFLEXTRKR demo demo_mcs_idc_mrms.sh: {len(heights)} of the height levels of '
                               f'{os.path.basename(input_file)}, made {datetime.datetime.now():%Y-%m-%d} by {SCRIPT}')
    # One chunk per horizontal field: the whole field is read by the tracking, and it compresses better than small tiles
    encoding = {}
    for name, var in ds.data_vars.items():
        if var.ndim >= 3:
            chunks = (1,) * (var.ndim - 2) + var.shape[-2:]
            encoding[name] = dict(zlib=True, complevel=complevel, shuffle=True, chunksizes=chunks)
        # No new _FillValue for a variable that has none
        if '_FillValue' not in var.attrs:
            encoding.setdefault(name, {})['_FillValue'] = None
    for name in ds.coords:
        if '_FillValue' not in ds[name].attrs:
            encoding[name] = {'_FillValue': None}
    ds.to_netcdf(output_file, encoding=encoding, unlimited_dims=['time'])


def main(argv=None):
    """
    Make the hourly files and, with --tar, the tar file.

    Args:
        argv: list of strings (default: None = sys.argv[1:])
            Command-line arguments.

    Returns:
        None
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('output_dir', help='folder for the files (made if needed)')
    ap.add_argument('--start', default='2025-06-13T06', help='first hour (default 2025-06-13T06)')
    ap.add_argument('--end', default='2025-06-15T05', help='last hour (default 2025-06-15T05)')
    ap.add_argument('--input_dir', default=INPUT_DIR, help='folder of the combined files, with one sub-folder per year')
    ap.add_argument('--heights', type=float, nargs='+', default=[1000. * k for k in range(1, 20)], help='height levels to keep [m] (default 1000 ... 19000)')
    ap.add_argument('--complevel', type=int, default=6, help='zlib compression level (default 6)')
    ap.add_argument('--tar', default=None, help='also make this tar.gz file')
    args = ap.parse_args(argv)

    # One file per hour of the period
    names = []
    for hour in pd.date_range(args.start, args.end, freq='h'):
        name = f'{hour:%Y}/MRMS_MergedIR_{hour:%Y%m%d_%H%M%S}.nc'
        output_file = os.path.join(args.output_dir, name)
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        make_file(os.path.join(args.input_dir, name), output_file, args.heights, args.complevel)
        names.append(name)
        print(output_file, f'{os.path.getsize(output_file) / 1e6:.2f} MB', flush=True)

    # The tar file, with the paths relative to the output folder
    if args.tar:
        with tarfile.open(args.tar, 'w:gz') as tar:
            for name in names:
                tar.add(os.path.join(args.output_dir, name), arcname=name)
        print(f'{args.tar}: {len(names)} files, {os.path.getsize(args.tar) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
