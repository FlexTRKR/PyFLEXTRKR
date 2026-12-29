#!/usr/bin/env python
"""
Generate (and submit) the jobs of the CONUS MCS-IDC tracking for many years: one job on one node for every year of a radar data set.

The parameters are those of config_mcs_idc_mrms_example.yml (the recommended settings, docs/tbradar_mcs_idc.md). Only the input is different:
the variables come from separate files on the MergedIR grid (input_sources), and the radar data set is one of SOURCES:

  gridrad_v3   GridRad v3.1 (from 2002), all months, east of 115 W
  gridrad_v4   GridRad v4, April to August, CONUS
  mrms         MRMS, all months, CONUS

The output of every data set and year has its own folder: <root>/<source>/<year>/. A period ends at 23:00 of its last day, so two years share no hour
and no file of the next (maybe absent) month is needed. Tracks that cross the new year are cut there.

With --nodes 2 (the 2002-2026 production) the job starts a Dask cluster on several nodes. With --regrid-mrms the job first makes the hourly MRMS files
in linear Z (regrid_mrms_linearz.py) in the folder --radar-dir, and tracks only if all the hours are there.

NOTHING IS SUBMITTED WITHOUT --submit: the files are written and the jobs are listed.

    python generate_mcs_idc_year_jobs.py --sources gridrad_v3 --years 2004-2017 --root /pscratch/.../prod --account <account> [--submit]
    python generate_mcs_idc_year_jobs.py --sources mrms --years 2021-2026 --root /pscratch/.../prod --account <account> --nodes 2 \\
        --radar-dir /pscratch/.../input/MRMS_radar --regrid-mrms
    python generate_mcs_idc_year_jobs.py --sources mrms --period 20210701.0000 20210703.2300 --root /pscratch/.../test --account <account>

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import calendar
import os
import subprocess
import sys
from datetime import datetime, timedelta

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EXAMPLE = os.path.join(REPO, "config", "config_mcs_idc_mrms_example.yml")

# The radar data sets: folder and file name of the radar files, and the first and last month of a year with data
SOURCES = {
    "gridrad_v3": {"folder": "Gridradv3.1", "filename_format": "nexrad_3d_v3_1_%Y%m%dT%H%M%SZ.nc", "months": (1, 12)},
    "gridrad_v4": {"folder": "Gridradv4.2", "filename_format": "nexrad_3d_v4_2_%Y%m%dT%H%M%SZ.nc", "months": (4, 8)},
    "mrms": {"folder": "MRMS_radar", "filename_format": "MRMS_3d_%Y%m%dT%H%M%SZ.nc", "months": (1, 12)},
}

JOB = """#!/bin/bash
#SBATCH --account={account}
#SBATCH --job-name={name}
#SBATCH --qos={qos}
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time={wallclock}
#SBATCH --output={log}
# MCS and IDC tracking of one year of one radar data set, all the steps (written by generate_mcs_idc_year_jobs.py)
export PYTHONPATH={repo} HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
ulimit -n 32000     # every Dask worker keeps about 11 files open
# The local Dask scheduler does not answer for about a minute while the results of a year are collected (the default limit is 30 s)
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=600s DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=600s
date
{python} {repo}/runscripts/run_mcs_tbpf_unified.py {config}
status=$?
date
exit $status
"""


# The same with a Dask cluster on several nodes: scheduler on the first node, workers on every node
JOB_MULTINODE = """#!/bin/bash
#SBATCH --account={account}
#SBATCH --job-name={name}
#SBATCH --qos={qos}
#SBATCH --constraint=cpu
#SBATCH --nodes={nodes}
#SBATCH --exclusive
#SBATCH --time={wallclock}
#SBATCH --output={log}
# MCS and IDC tracking of one year of one radar data set, all the steps, with a Dask cluster on {nodes} nodes
# (written by generate_mcs_idc_year_jobs.py)
export PYTHONPATH={repo} HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
ulimit -n 32000     # the scheduler has a connection to every worker, and a worker keeps some files open
# The Dask scheduler does not answer for about a minute while the results of a year are collected (the default limit is 30 s)
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=600s DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=600s
bin={bin}
workers_per_node=${{WORKERS_PER_NODE:-{workers}}}
scheduler_file={logdir}/scheduler_${{SLURM_JOB_ID}}.json
date
{regrid}# The scheduler on the first node, then the workers on all nodes (fixed ports for every worker and its nanny: random ports can clash)
$bin/dask-scheduler --scheduler-file=$scheduler_file > {logdir}/dask_scheduler_${{SLURM_JOB_ID}}.txt 2>&1 &
until [ -s $scheduler_file ]; do sleep 2; done
srun --kill-on-bad-exit=0 -N $SLURM_NNODES --ntasks-per-node=$workers_per_node --cpus-per-task=2 --cpu-bind=cores \\
    bash -c "exec $bin/dask-worker --scheduler-file=$scheduler_file --nthreads 1 --memory-limit=5GB --local-directory=/tmp \\
    --worker-class distributed.Worker --worker-port \\$((21000 + SLURM_LOCALID)) --nanny-port \\$((22000 + SLURM_LOCALID))" \\
    > {logdir}/dask_workers_${{SLURM_JOB_ID}}.txt 2>&1 &
# Start only when all the workers are there
$bin/python -c "
from dask.distributed import Client
client = Client(scheduler_file='$scheduler_file', timeout=120)
client.wait_for_workers($workers_per_node * $SLURM_NNODES, timeout=600)
client.close()" || {{ echo "the Dask workers did not connect"; exit 1; }}
$bin/python {repo}/runscripts/run_mcs_tbpf_unified.py {config} $scheduler_file
status=$?
date
exit $status
"""

# First step of a job with --regrid-mrms: 4 tasks per node with 30 processes each. Hours that have a file already are skipped, so a job can be repeated
REGRID = """# Regrid the hourly native MRMS 3D reflectivity to the MergedIR grid in linear Z
srun --kill-on-bad-exit=0 -N $SLURM_NNODES --ntasks-per-node=4 --cpus-per-task=64 --cpu-bind=cores {python} \\
    {here}/regrid_mrms_linearz.py {start} {end} {radar_dir} --processes 30
# The tracking starts only with all the hours of the period that the dBZ-averaged files have ({nfiles}). The files are counted, not the exit
# code: an hour without any MRMS data is a normal gap
n=$(ls {folders} | sed -nE 's/^MRMS_3d_([0-9]{{8}})T([0-9]{{2}}).*\\.nc$/\\1\\2/p' | awk '$1 >= {start} && $1 <= {end}' | wc -l)
echo "regridded files: $n"; date
[ $n -ge {nfiles} ] || {{ echo "files are missing, no tracking"; exit 1; }}
"""


def replace_once(text, old, new):
    """
    Replace a part of the config text that must be there exactly once.

    Args:
        text: string
            Config text.
        old, new: string
            The part and its replacement.

    Returns:
        text: string

    Raises:
        SystemExit: the example config has changed and does not have the part exactly once.
    """
    if text.count(old) != 1:
        raise SystemExit(f"ERROR: {EXAMPLE} has {text.count(old)} times: {old!r}")
    return text.replace(old, new)


def make_config(source, start, end, root_path, input_dir, nprocesses, miss_thresh=None, radar_dir=None, nodes=1):
    """
    The config text of one run: the example config with the input of one radar data set.

    Args:
        source: string
            Key of SOURCES.
        start, end: string
            First and last time, YYYYMMDD.HHMM.
        root_path: string
            Output folder of the run.
        input_dir: string
            Folder with the folders Merged_IR, StageIV, Meltinglevel and those of the radar data.
        nprocesses: int
            Number of Dask workers.
        miss_thresh: float (default: None)
            Hours with a larger fraction of missing Tb are skipped; None: the value of the example config.
        radar_dir: string (default: None)
            Folder of the radar files; None: the folder of the data set in input_dir.
        nodes: int (default: 1)
            Nodes of the job; more than 1: the run uses the Dask cluster that the job starts (run_parallel: 2).

    Returns:
        text: string
    """
    radar = SOURCES[source]
    with open(EXAMPLE) as f:
        text = f.read()
    # Loop over the changes: the period, the folders, the main files (MergedIR, half-hourly: the time at minute 0 is used), and the radar
    for old, new in (
            ("startdate: 'STARTDATE'", f"startdate: '{start}'"),
            ("enddate: 'ENDDATE'", f"enddate: '{end}'"),
            ("root_path: 'TRACK_DIR/'", f"root_path: '{root_path.rstrip('/')}/'"),
            ("nprocesses: 64", f"nprocesses: {nprocesses}"),
            ("\nclouddata_path: 'INPUT_DIR/'", f"\nclouddata_path: '{input_dir}/Merged_IR/'"),
            ("\ndatabasename: 'MRMS_MergedIR_'", "\ndatabasename: 'eus_merg_'"),
            ("\ntime_format: 'yyyymodd_hhmmss'", "\ntime_format: 'yyyymoddhh'\nidclouds_hourly: 1\nidclouds_minute: 0"),
            # The heights are in km already, and there are no additional variables
            ("\ninput_convert:\n  heightAboveSea: 0.001         # m to km (SL3D needs km; the melting level MeltingLevelERA5 is in km already)\n", "\n"),
            ("\npass_varname:\n  QPE1h: 'mrms_qpe_1h'\n  Model0degCHeight: 'mrms_0degc_height'\n  LowestAltitudeReflectivity: 'mrms_reflectivity_lowest'\n", "\npass_varname: null\n"),
            ("\nreflectivity_varname: 'Reflectivity3D'", "\nreflectivity_varname: 'Reflectivity'"),
            ("\nradardatasource: 'mrms'", f"\nradardatasource: '{source}'"),
            ("\nz_dimname: 'heightAboveSea'", "\nz_dimname: 'height'"),
            ("\nz_coordname: 'heightAboveSea'", "\nz_coordname: 'height'"),
            # -9999: observed without echo, in all three data sets (not observed is missing data)
            ("\nreflectivity_noecho_values: [-99.]", "\nreflectivity_noecho_values: [-9999.]")):
        text = replace_once(text, old, new)
    if miss_thresh is not None:
        text = replace_once(text, "\nmiss_thresh: 0.5 ", f"\nmiss_thresh: {miss_thresh} ")
    if nodes > 1:
        text = replace_once(text, "\nrun_parallel: 1 ", "\nrun_parallel: 2 ")
    # The separate files; an hour without a file is missing data
    sources = {
        "radar": {"path": f"{(radar_dir or input_dir + '/' + radar['folder']).rstrip('/')}/", "subdir_format": "%Y%m", "filename_format": radar["filename_format"],
                  "variables": ["Reflectivity"]},
        "stageiv": {"path": f"{input_dir}/StageIV/", "subdir_format": "%Y", "filename_format": "ST4.%Y%m%d%H_4km.nc",
                    "variables": ["PCP_acc1h"], "rename": {"PCP_acc1h": "StageIV"}},
        "meltinglevel": {"path": f"{input_dir}/Meltinglevel/", "subdir_format": "%Y%m", "filename_format": "erai0c_%Y%m%dT%H%M%SZ.nc",
                         "variables": ["ERAI_0C"], "rename": {"ERAI_0C": "MeltingLevelERA5"}}}
    text += "\n# Separate input files on the grid of the MergedIR files\n" + yaml.safe_dump({"input_sources": sources}, sort_keys=False)
    # The text must be a valid config with these sources
    if yaml.safe_load(text)["input_sources"] != sources:
        raise SystemExit("ERROR: the config text is not valid")
    return text


def last_month(folder, year, months):
    """
    The last month of a year that has radar data.

    Args:
        folder: string
            Folder of the radar data with one folder per month (YYYYMM).
        year: int
            Year.
        months: tuple of int
            First and last month to use.

    Returns:
        month: int

    Raises:
        SystemExit: a month before the last one has no folder, or the year has no data.
    """
    have = [m for m in range(months[0], months[1] + 1) if os.path.isdir(os.path.join(folder, f"{year}{m:02d}"))]
    if not have or have != list(range(months[0], have[-1] + 1)):
        raise SystemExit(f"ERROR: {folder}: the months of {year} with data are {have}")
    return have[-1]


def regrid_step(start, end, input_dir, radar_dir):
    """
    The commands that make the MRMS files of a period in linear Z before the tracking.

    Args:
        start, end: string
            First and last time, YYYYMMDD.HHMM.
        input_dir: string
            Folder of the source data; its MRMS_radar files tell which hours exist.
        radar_dir: string
            Output folder.

    Returns:
        text: string

    Raises:
        SystemExit: input_dir has no MRMS file in the period.
    """
    radar = SOURCES["mrms"]
    first, last = (datetime.strptime(t, "%Y%m%d.%H%M") for t in (start, end))
    hours = [first + timedelta(hours=h) for h in range(int((last - first).total_seconds() // 3600) + 1)]
    months = sorted({f"{t:%Y%m}" for t in hours})
    # Names of the files in the folders of the months
    have = set()
    for folder in (f"{input_dir}/{radar['folder']}/{m}" for m in months):
        have.update(os.listdir(folder) if os.path.isdir(folder) else [])
    nfiles = sum(t.strftime(radar["filename_format"]) in have for t in hours)
    if nfiles == 0:
        raise SystemExit(f"ERROR: {input_dir}/{radar['folder']} has no file from {start} to {end}")
    return REGRID.format(python=sys.executable, here=HERE, start=f"{first:%Y%m%d%H}", end=f"{last:%Y%m%d%H}", radar_dir=radar_dir, nfiles=nfiles,
                         folders=" ".join(f"{radar_dir}/{m}" for m in months))


def main():
    """Write the config and the job of every source and year, and submit them with --submit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", required=True, choices=list(SOURCES), help="radar data sets")
    parser.add_argument("--years", help="years, e.g. 2004-2017 or 2021")
    parser.add_argument("--period", nargs=2, metavar=("START", "END"), help="one period YYYYMMDD.HHMM instead of years (a test)")
    parser.add_argument("--root", required=True, help="output root; configs, jobs and logs go to its folders config, jobs and log")
    parser.add_argument("--input-dir", default="/global/cfs/projectdirs/m2637/jli628/MCS_IDC_sourcedata", help="folder of the source data")
    parser.add_argument("--radar-dir", help="folder of the radar files, if it is not that in --input-dir (one source only)")
    parser.add_argument("--regrid-mrms", action="store_true",
                        help="MRMS: first make the radar files in linear Z in --radar-dir (needs --nodes 2 or more)")
    parser.add_argument("--nodes", type=int, default=1, help="nodes of a job (default: 1; the 2002-2026 production: 2)")
    parser.add_argument("--account", required=True, help="Slurm account")
    parser.add_argument("--qos", default="regular", help="Slurm QOS (default: regular)")
    parser.add_argument("--time", default="04:00:00", help="wall clock limit (default: 04:00:00)")
    parser.add_argument("--nprocesses", type=int, default=100, help="Dask workers per node (default: 100)")
    parser.add_argument("--miss-thresh", type=float, help="skip the hours with a larger fraction of missing Tb (default: that of the example config)")
    parser.add_argument("--submit", action="store_true", help="submit the jobs")
    args = parser.parse_args()
    if bool(args.years) == bool(args.period):
        parser.error("give --years or --period")
    if args.radar_dir and len(args.sources) > 1:
        parser.error("--radar-dir is the folder of one radar data set: give one --sources")
    if args.regrid_mrms and (args.sources != ["mrms"] or not args.radar_dir or args.nodes < 2):
        parser.error("--regrid-mrms needs --sources mrms, --radar-dir and --nodes 2 or more")
    root, input_dir = args.root.rstrip("/"), args.input_dir.rstrip("/")
    for name in ("config", "jobs", "log"):
        os.makedirs(f"{root}/{name}", exist_ok=True)

    # The runs: source, name of the output folder, first and last time
    runs = []
    for source in args.sources:
        if args.period:
            runs.append((source, args.period[0][:8], *args.period))
            continue
        first, last = (args.years.split("-") * 2)[:2]
        # Loop over the years: from the first to the last month with radar data
        for year in range(int(first), int(last) + 1):
            months = SOURCES[source]["months"]
            month = last_month(f"{input_dir}/{SOURCES[source]['folder']}", year, months)
            runs.append((source, str(year), f"{year}{months[0]:02d}01.0000",
                         f"{year}{month:02d}{calendar.monthrange(year, month)[1]}.2300"))

    # Loop over the runs: write the config and the job, and submit the job
    for source, name, start, end in runs:
        config_file, job_file = f"{root}/config/config_{source}_{name}.yml", f"{root}/jobs/job_{source}_{name}.sh"
        with open(config_file, "w") as f:
            f.write(make_config(source, start, end, f"{root}/{source}/{name}", input_dir, args.nprocesses, args.miss_thresh,
                                args.radar_dir, args.nodes))
        regrid = regrid_step(start, end, input_dir, args.radar_dir.rstrip("/")) if args.regrid_mrms else ""
        with open(job_file, "w") as f:
            f.write((JOB if args.nodes == 1 else JOB_MULTINODE).format(
                account=args.account, name=f"{source}_{name}", qos=args.qos, wallclock=args.time, repo=REPO, python=sys.executable,
                bin=os.path.dirname(sys.executable), log=f"{root}/log/{source}_{name}_%j.log", logdir=f"{root}/log", config=config_file,
                nodes=args.nodes, workers=args.nprocesses, regrid=regrid))
        job_id = "not submitted"
        if args.submit:
            job_id = subprocess.run(["sbatch", "--parsable", job_file], check=True, capture_output=True, text=True).stdout.strip()
            with open(f"{root}/jobs/submitted.txt", "a") as f:
                f.write(f"{job_id} {source} {name} {start} {end}\n")
        print(f"{source} {name} {start} {end}: {job_id}")


if __name__ == "__main__":
    main()
