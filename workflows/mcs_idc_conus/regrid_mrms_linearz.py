"""
Regrid the native MRMS 3D reflectivity (0.01 deg) to the 4-km MergedIR grid in linear Z, one file per hour.

The files have the names, the grid, the levels and the flags of the MRMS_3d_*.nc files that the MCS-IDC tracking reads, so that only the
folder of the radar data changes in the tracking config. The scan of an hour, the bilinear weights and the rounding to 0.1 dB are those of
the current files; the only difference is the unit in which the values are averaged:
    current files: average of dBZ, with no echo (-99) taken as a number
    this script:   average of Z = 10^(dBZ/10) [mm6 m-3], with no echo as Z = 0, then back to dBZ

Usage:
    python regrid_mrms_linearz.py <start YYYYmmddHH> <end YYYYmmddHH, included> <output folder> [--mode linear|dbz] [--processes 4]
        [--combined PATTERN] [--native FOLDER] [--weights FILE]
    --mode dbz averages dBZ as the current files do (only to check this script against them)
In a Slurm job with several tasks, every task takes its share of the hours. Hours that have an output file already are skipped.
The exit code is 1 if an hour has no file at the end, also if its input does not exist (the job then decides by the number of files).
"""
import argparse
import datetime as dt
import multiprocessing as mp
import os
import sys
import time
import netCDF4
import numpy as np
from scipy.sparse import csr_matrix

# ---- Input data (read only) of the production at NERSC: the defaults of --combined, --native and --weights
COMBINED = "/global/cfs/cdirs/m2637/zfeng/MergedIR_MRMS_combined/%Y/MRMS_MergedIR_%Y%m%d_%H0000.nc"      # has the name of the native file of the hour
NATIVE = "/pscratch/sd/i/iclas2/MRMS/mrms_5min/netcdf/CONUS/MergedReflectivityQC_L33/"
WEIGHTS = "/global/cfs/cdirs/m2637/zfeng/MCS_IDC_PyFLEXTRKR/regrid_weights/MRMS_to_MergedIR_bilinear.nc"     # how to make it: README.md
# ---- Values of the files
NATIVE_FILL, NATIVE_NOECHO = -9990, -990       # int16 values (0.1 dBZ) of "not observed" and "observed, no echo"
NOECHO, FILL = -9999., 9.96921e36              # the same two flags in the output files
HEIGHTS = np.arange(1, 25, dtype="f8")         # [km] levels of the output; those above 19 km do not exist in MRMS and stay missing
NROWS = 875                                    # native rows that are read at once (a multiple of the 125 rows of a chunk)
PATHS = {"combined": COMBINED, "native": NATIVE, "weights": WEIGHTS}      # replaced by the command line
W = {}                                         # weights, shared by the worker processes


def load_weights():
    """
    Read the bilinear weights and split them in blocks of native rows.

    Returns: nothing; fills W with `blocks` (first native row, sparse matrix [target cell, native cell of the block]), `nlat`, `nlon`,
        `lat`, `lon` (axes of the target grid, degrees).
    """
    with netCDF4.Dataset(PATHS["weights"]) as d:
        nx, ny = (int(n) for n in d["src_grid_dims"][:])
        W["nlon"], W["nlat"] = (int(n) for n in d["dst_grid_dims"][:])
        col, row, s = d["col"][:].data - 1, d["row"][:].data - 1, d["S"][:].data
        W["lat"] = d["yc_b"][:].data.reshape(W["nlat"], W["nlon"])
        W["lon"] = d["xc_b"][:].data.reshape(W["nlat"], W["nlon"])
    W["blocks"] = []
    # One sparse matrix per block of native rows, so that a process never holds the full native volume
    for r0 in range(0, ny, NROWS):
        k = (col >= r0 * nx) & (col < (r0 + NROWS) * nx)
        shape = (W["nlat"] * W["nlon"], min(NROWS, ny - r0) * nx)
        W["blocks"].append((r0, csr_matrix((s[k], (row[k], col[k] - r0 * nx)), shape=shape)))


def regrid(native_file, mode):
    """
    Regrid the levels 1-19 km (every 1 km) of one native file.

    Inputs:
        native_file: str, path of the native file
        mode: str, "linear" (average of Z) or "dbz" (average of dBZ, no echo = -99, as in the current files)
    Returns:
        float32 array [level, lat, lon] in dBZ, with NOECHO and FILL as flags
    """
    # Table from the int16 value to the quantity that is averaged (index = value + 32768)
    values = np.arange(-32768, 32768) / 10.
    if mode == "linear":
        table = 10. ** (np.clip(values, -990., 300.) / 10.)
        table[NATIVE_NOECHO + 32768] = 0.
    else:
        table = values.copy()
    table[NATIVE_FILL + 32768] = 0.            # not observed: no contribution, its weight is left out below
    with netCDF4.Dataset(native_file) as d:
        v = d["MergedReflectivityQC"]
        v.set_auto_maskandscale(False)
        z = d["heightAboveSea"][:].data / 1000.
        # Output levels that the file has, and their index in the file
        found = [(k, int(np.flatnonzero(z == h)[0])) for k, h in enumerate(HEIGHTS) if (z == h).any()]
        total = np.zeros((HEIGHTS.size, W["nlat"] * W["nlon"]))        # sum of weight x value
        weight = np.zeros_like(total)                                  # sum of the weights of the observed native cells
        full = np.zeros(total.shape[1])                                # sum of all the weights (0: outside the MRMS domain)
        # Loop over the blocks of native rows
        for r0, m in W["blocks"]:
            full += np.asarray(m.sum(axis=1)).ravel()
            data = v[0, :, r0:r0 + NROWS, :]
            # Add the weighted sum of this block at every output level
            for k, iz in found:
                raw = data[iz].ravel()
                total[k] += m @ table[raw.astype("i4") + 32768]
                weight[k] += m @ (raw != NATIVE_FILL).astype("f8")
    seen = weight > 1e-9                       # at least one of the four native cells is observed
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "linear":
            # Mean of the observed cells, back to dBZ; Z = 0 (none of the four cells has echo) is no echo
            zmean = total / weight
            out = np.where(zmean > 0, np.round(10. * np.log10(zmean), 1), NOECHO)
        else:
            # As NCO does by default: the weighted sum is not divided by the weight of the observed cells
            out = np.round(total, 1)
            out[np.isclose(out, -99.)] = NOECHO
    out[~seen] = FILL
    return out.astype("f4").reshape(HEIGHTS.size, W["nlat"], W["nlon"]), weight, full


def write(path, refl, when, source, mode):
    """
    Write one hourly file (compressed netCDF-4; variables as in the current MRMS_3d files).

    Inputs: path: str, output file; refl: float32 [level, lat, lon] in dBZ; when: datetime of the hour (UTC); source: str, name of the native
        file; mode: str, see regrid
    Returns: nothing. The file gets its name only when it is complete.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path + ".tmp", "w") as d:
        for name, size in (("time", None), ("height", HEIGHTS.size), ("lat", W["nlat"]), ("lon", W["nlon"])):
            d.createDimension(name, size)
        v = d.createVariable("Reflectivity", "f4", ("time", "height", "lat", "lon"), zlib=True, complevel=1, shuffle=True,
                             chunksizes=(1, 1, W["nlat"], W["nlon"]), fill_value=FILL)
        v.setncatts({"long_name": "Radar Reflectivity", "units": "dBZ", "coordinates": "latitude longitude base_time",
                     "comment": "-9999: observed, no echo; _FillValue: not observed", "source_file": source,
                     "regrid_method": f"bilinear, averaged in {'linear Z (no echo = 0)' if mode == 'linear' else 'dBZ (no echo = -99)'}"})
        v[0] = refl
        # Coordinates
        for name, data, long_name, units in (("longitude", W["lon"], "Longitude", "degree East"),
                                             ("latitude", W["lat"], "Latitude", "degree North")):
            v = d.createVariable(name, "f4", ("lat", "lon"), zlib=True, complevel=1)
            v.setncatts({"long_name": long_name, "units": units})
            v[:] = data
        v = d.createVariable("height", "f8", ("height",))
        v.setncatts({"long_name": "height", "units": "km"})
        v[:] = HEIGHTS
        v = d.createVariable("base_time", "i4", ("time",))
        v.setncatts({"long_name": "Base time in Epoch (seconds since 01/01/1970 00:00)", "units": "seconds"})
        v[0] = int(when.replace(tzinfo=dt.timezone.utc).timestamp())
    os.replace(path + ".tmp", path)


def native_path(source, when):
    """
    Path of a native file. The folders are the nominal days, so a scan just before midnight is in the folder of the next day.

    Inputs: source: str, name of the native file; when: datetime, the output hour. Returns: str (the folder of the scan's date if both miss it).
    """
    path = f"{PATHS['native']}{when:%Y%m%d}/{source}"
    return path if os.path.exists(path) else f"{PATHS['native']}{source.split('_')[-1][:8]}/{source}"


def one_hour(task):
    """
    Make the file of one hour. Input: task = (datetime, output folder, mode). Returns: (datetime, str: "written", "exists", or the problem).
    """
    when, outdir, mode = task
    path = when.strftime(f"{outdir}/%Y%m/MRMS_3d_%Y%m%dT%H0000Z.nc")
    if os.path.exists(path):
        return when, "exists"
    try:
        # The combined file of the hour names the native scan that the current files used
        with netCDF4.Dataset(when.strftime(PATHS["combined"])) as d:
            source = d["Reflectivity3D"].source_file
        refl = regrid(native_path(source, when), mode)[0]
        write(path, refl, when, source, mode)
        return when, "written"
    except (OSError, IndexError, AttributeError) as e:
        return when, f"{type(e).__name__}: {e}"


def main():
    """Read the command line, take this task's share of the hours and make their files."""
    p = argparse.ArgumentParser(description="Regrid the native MRMS 3D reflectivity to the 4-km MergedIR grid in linear Z, one file per hour.")
    p.add_argument("start", help="first hour, YYYYmmddHH")
    p.add_argument("end", help="last hour (included), YYYYmmddHH")
    p.add_argument("outdir", help="output folder; the files go to its folders YYYYmm")
    p.add_argument("--combined", default=COMBINED,
                   help="strftime pattern of the combined hourly files, which name the native scan of the hour")
    p.add_argument("--native", default=NATIVE, help="folder of the native MRMS files, with one folder per day (YYYYmmdd)")
    p.add_argument("--weights", default=WEIGHTS, help="bilinear weights from the native to the MergedIR grid (ESMF format)")
    p.add_argument("--mode", choices=("linear", "dbz"), default="linear")
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args()
    # The worker processes (fork) inherit the paths
    PATHS.update(combined=a.combined, native=a.native.rstrip("/") + "/", weights=a.weights)
    t0 = time.time()
    first, last = (dt.datetime.strptime(s, "%Y%m%d%H") for s in (a.start, a.end))
    hours = [first + dt.timedelta(hours=h) for h in range(int((last - first).total_seconds() // 3600) + 1)]
    # Hours of this Slurm task (all of them without Slurm)
    rank, size = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    tasks = [(h, a.outdir, a.mode) for h in hours[rank::size]]
    load_weights()
    count = {}
    # Loop over the hours, in parallel; the workers inherit the weights (fork)
    with mp.get_context("fork").Pool(a.processes) as pool:
        for when, result in pool.imap_unordered(one_hour, tasks):
            count[result if result in ("written", "exists") else "failed"] = count.get(result if result in ("written", "exists") else "failed", 0) + 1
            if result not in ("written", "exists"):
                print(f"{when:%Y-%m-%d %H} {result}", flush=True)
    print(f"task {rank}: {len(tasks)} hours {count} in {time.time() - t0:.0f} s", flush=True)
    if count.get("failed", 0) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
