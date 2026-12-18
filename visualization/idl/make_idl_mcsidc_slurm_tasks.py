#!/usr/bin/env python
r"""
Make the task list and the Slurm job array script for MONTHLY animations (mp4) of the IDL FLEXTRKR US MCS-IDC tracking (Li et al. 2021,
doi:10.5194/essd-13-827-2021): one task (one line, one job of the array) per month, each a run of make_idl_mcsidc_animation_mrms.py for that
month. Like visualization/examples/make_mcs_quicklook_slurm_tasks.py, which does the same for the PyFLEXTRKR track maps, everything about the
cluster is an option (without --account, --qos, --constraint or --mail_user the script has no such line). Nothing is submitted unless --submit.

Usage (the periods are first and last month, both included; --periods can be given more than once):
    python make_idl_mcsidc_slurm_tasks.py $MCS_IDC_ROOT \
        --periods 2025-03 2025-09 --periods 2026-03 2026-09 --frames_root $SCRATCH/mcs_idc_mrms \
        --mp4_dir /path/to/MCS_IDC_animations --account <account> --qos regular --constraint cpu \
        --time 01:00:00 --workers 128 --output_dir slurm/idl_mcsidc_monthly
This writes tasklist_idl_mcsidc_monthly.txt and slurm.submit_idl_mcsidc_monthly.sh (and the folder logs/) to --output_dir, prints the files
found for each month, and prints the sbatch command.

The data root is the folder of the IDL FLEXTRKR run (MCS_IDC_MRMS): it holds one folder per run period, <startdate>_<enddate>/
(mcstrack_YYYYMMDD_HHMM.nc, the pixel-level files) and stats_linkpf/robust_mcs_tracks_<startdate>_<enddate>.nc (the statistics of that period).
The folder of a month is the one whose period covers the whole month (20250101_20251231 for March 2025), so a period can run over the
end of a year as long as each month is inside one run. The generator stops with a message if a month has no folder, if two folders cover it, or
if the statistics file is missing.

The task of March 2025 with the options above is (one line)
    /path/to/python /path/to/PyFLEXTRKR/visualization/idl/make_idl_mcsidc_animation_mrms.py --set start_date=2025-03-01T00
        --set end_date=2025-03-31T23 --set pixel_path=<root>/20250101_20251231 --set trackstats_file=<root>/stats_linkpf/robust_mcs_tracks_20250101_20251231.nc
        --set plot_type=2panel --set n_workers=128 --set fig_root=$SCRATCH/mcs_idc_mrms --set animation_dir=<mp4_dir> && test -s <mp4_dir>/idl_mcsidc_2025-03-01_2025-03-31.mp4
The PNG frames of a month are in {frames_root}/quicklooks_idl_mcsidc_2panel/{year}/, the mp4 in the mp4 folder (default: {frames_root}/animations_idl_mcsidc_2panel/).
The last part, test -s, makes a task fail when the mp4 was not written (the state of a Slurm job alone does not show that). The look of the maps is that of
the wrapper (its colors, levels and map): to change it for the whole array, edit the wrapper.

The jobs run the python that makes the files (--python, default: the python that runs this script), so the environment needs no activation.
"""
import argparse
import calendar
import os
import re
import shlex
import subprocess
import sys
import textwrap

# The wrapper that makes the animation of a period (next to this file)
WRAPPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'make_idl_mcsidc_animation_mrms.py')
# Name of the PNG files (idl_mcsidc_animation.DEFAULTS['fig_basename'])
FIG_BASENAME = 'idl_mcsidc_'


#-----------------------------------------------------------------------
def parse_args(argv=None):
    """
    Parse the command-line arguments.

    Args:
        argv: list of string, optional
            Arguments (default: sys.argv[1:]).

    Returns:
        args: argparse.Namespace
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_root', help='folder of the IDL FLEXTRKR run: <startdate>_<enddate>/ with the pixel-level files and stats_linkpf/')
    ap.add_argument('--periods', nargs=2, action='append', required=True, metavar=('FIRST', 'LAST'),
                    help='first and last month, YYYY-MM, both included; give it more than once for more periods')
    ap.add_argument('--frames_root', required=True,
                    help='folder of the PNG frames: {frames_root}/quicklooks_idl_mcsidc_{plot_type}/{year}/ (scratch: about 1.3 GB per month)')
    ap.add_argument('--mp4_dir', default=None,
                    help='folder of the mp4 files (default: {frames_root}/animations_idl_mcsidc_{plot_type}/)')
    ap.add_argument('--plot_type', default='2panel', choices=['1panel', '2panel'],
                    help="'2panel': Tb and reflectivity (default), '1panel': reflectivity only")
    ap.add_argument('--workers', type=int, default=128, help='Dask workers of a task, one task per node (default: 128)')
    ap.add_argument('--python', default=sys.executable, help='python of the environment that has PyFLEXTRKR (default: the python of this script)')
    ap.add_argument('--output_dir', default='.', help='folder for the task list, the Slurm script and its logs/ (default: the current folder)')
    ap.add_argument('--name', default='idl_mcsidc_monthly', help='job name and the name of the two files (default: idl_mcsidc_monthly)')
    # Slurm: only what is given is written
    ap.add_argument('--account', default=None, help='#SBATCH -A')
    ap.add_argument('--qos', default=None, help='#SBATCH -q (e.g. regular)')
    ap.add_argument('--time', default='01:00:00', help='#SBATCH -t of one task, one month (default: 01:00:00)')
    ap.add_argument('--constraint', default=None, help='#SBATCH -C (e.g. cpu on Perlmutter)')
    ap.add_argument('--mail_user', default=None, help='#SBATCH --mail-user (and --mail-type=END,FAIL)')
    ap.add_argument('--submit', action='store_true', help='run sbatch --array=1-N on the script')
    return ap.parse_args(argv)


#-----------------------------------------------------------------------
def parse_month(text):
    """
    A month given as YYYY-MM.

    Args:
        text: string
            e.g. '2025-03'.

    Returns:
        (year, month): tuple of int.
    """
    match = re.fullmatch(r'(\d{4})-(\d{2})', text)
    if not match or not 1 <= int(match.group(2)) <= 12:
        sys.exit(f"ERROR: a month is YYYY-MM (01-12), not '{text}'")
    return int(match.group(1)), int(match.group(2))


#-----------------------------------------------------------------------
def months_of(periods):
    """
    All the months of the periods, in time order.

    Args:
        periods: list of [first, last]
            Each a pair of 'YYYY-MM' strings, both months included.

    Returns:
        months: list of (year, month), sorted; a month in two periods is an error.
    """
    months = []
    for first, last in periods:
        (y0, m0), (y1, m1) = parse_month(first), parse_month(last)
        if (y0, m0) > (y1, m1):
            sys.exit(f"ERROR: the period {first} {last} ends before it starts")
        # Every month from the first to the last
        year, month = y0, m0
        while (year, month) <= (y1, m1):
            months.append((year, month))
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    if len(set(months)) != len(months):
        sys.exit("ERROR: a month is in more than one period")
    return sorted(months)


#-----------------------------------------------------------------------
def month_period(year, month):
    """
    First and last time of a month for the wrapper (hourly files: the last time is the 23 UTC of the last day).

    Args:
        year, month: int

    Returns:
        start_date, end_date: strings 'YYYY-MM-DDTHH' as the wrapper reads them, and the same days as 'YYYY-MM-DD' (day_first, day_last).
    """
    last_day = calendar.monthrange(year, month)[1]
    day_first, day_last = f'{year}-{month:02d}-01', f'{year}-{month:02d}-{last_day:02d}'
    return f'{day_first}T00', f'{day_last}T23', day_first, day_last


#-----------------------------------------------------------------------
def find_run(data_root, year, month):
    """
    The pixel-level folder and the statistics file of the run period that covers a whole month, and how many pixel-level files the month has.

    Args:
        data_root: string
            Folder with <startdate>_<enddate>/ and stats_linkpf/.
        year, month: int

    Returns:
        pixel_path, trackstats_file: strings
        n_files: int, the number of mcstrack_{YYYYMM}*.nc files of the month in the pixel-level folder.
    """
    first = f'{year}{month:02d}01'
    last = f'{year}{month:02d}{calendar.monthrange(year, month)[1]:02d}'
    # The run periods are the folders named <startdate>_<enddate>; the one that covers the whole month
    covering = [name for name in sorted(os.listdir(data_root))
                if re.fullmatch(r'\d{8}_\d{8}', name) and name[:8] <= first and last <= name[9:]]
    if len(covering) == 0:
        sys.exit(f"ERROR: no run period of {data_root} covers {year}-{month:02d} (folders named <startdate>_<enddate>)")
    if len(covering) > 1:
        sys.exit(f"ERROR: more than one run period covers {year}-{month:02d}: {', '.join(covering)}")
    run = covering[0]
    pixel_path = os.path.join(data_root, run)
    trackstats_file = os.path.join(data_root, 'stats_linkpf', f'robust_mcs_tracks_{run}.nc')
    if not os.path.isfile(trackstats_file):
        sys.exit(f"ERROR: the statistics file of {run} does not exist: {trackstats_file}")
    n_files = sum(1 for name in os.listdir(pixel_path) if name.startswith(f'mcstrack_{year}{month:02d}'))
    return pixel_path, trackstats_file, n_files


#-----------------------------------------------------------------------
def task_line(args, year, month, pixel_path, trackstats_file):
    """
    The command of one task: the animation of a month with the wrapper, and the test that its mp4 was written.

    Args:
        args: argparse.Namespace
            parse_args().
        year, month: int
        pixel_path, trackstats_file: string
            find_run().

    Returns:
        line: string, one shell line.
        mp4_file: string, the mp4 that the task makes.
    """
    start_date, end_date, day_first, day_last = month_period(year, month)
    frames_root = args.frames_root.rstrip('/')
    mp4_dir = (args.mp4_dir or f'{frames_root}/animations_idl_mcsidc_{args.plot_type}').rstrip('/')
    # The name that the wrapper gives the mp4 of a period (idl_mcsidc_animation.main)
    mp4_file = f'{mp4_dir}/{FIG_BASENAME}{day_first}_{day_last}.mp4'
    settings = [f'start_date={start_date}', f'end_date={end_date}', f'pixel_path={pixel_path}', f'trackstats_file={trackstats_file}',
                f'plot_type={args.plot_type}', f'n_workers={args.workers}', f'fig_root={frames_root}', f'animation_dir={mp4_dir}']
    command = ' '.join([shlex.quote(args.python), shlex.quote(WRAPPER)] + [f'--set {shlex.quote(s)}' for s in settings])
    return f'{command} && test -s {shlex.quote(mp4_file)}', mp4_file


#-----------------------------------------------------------------------
def slurm_script(args, task_file, ntasks, log_dir):
    """
    The text of the job array script: the job with array index i runs line i of the task file.

    Args:
        args: argparse.Namespace
            parse_args().
        task_file: string
            Absolute path of the task list.
        ntasks: int
            Number of lines of the task list.
        log_dir: string
            Absolute path of the folder of the log files.

    Returns:
        text: string, the script.
    """
    # Header: the job (one exclusive node per month) and the options that were given
    header = [f'#SBATCH -J {args.name}']
    for flag, value in (('-A', args.account), ('-q', args.qos), ('-t', args.time), ('-C', args.constraint)):
        if value:
            header.append(f'#SBATCH {flag} {value}')
    header += ['#SBATCH -N 1', '#SBATCH --exclusive', f'#SBATCH --output={log_dir}/log_%x_%A_%a.log']
    if args.mail_user:
        header += ['#SBATCH --mail-type=END,FAIL', f'#SBATCH --mail-user={args.mail_user}']
    header.append(f'#SBATCH --array=1-{ntasks}')
    # Body: many files and processes (Dask workers), one thread each, then the line of the task list of this job
    body = textwrap.dedent(f"""\

        date
        ulimit -n 32000
        export OMP_NUM_THREADS=1

        # The line of the task file with the number of this job of the array
        LINE=$(sed -n "$SLURM_ARRAY_TASK_ID"p {shlex.quote(task_file)})
        echo $LINE
        # Run it: the animation, then the test that the mp4 exists; the status of the job is its status
        eval "$LINE"
        STATUS=$?

        date
        exit $STATUS
        """)
    return '#!/bin/bash\n' + '\n'.join(header) + '\n' + body


#-----------------------------------------------------------------------
def main(argv=None):
    """
    Make the task list and the Slurm job array script of the monthly animations.

    Args:
        argv: list of string, optional
            Arguments (default: sys.argv[1:]), see parse_args.
    """
    args = parse_args(argv)
    if not os.path.isdir(args.data_root):
        sys.exit(f"ERROR: the data root {args.data_root} is not a folder")
    months = months_of(args.periods)

    # One task per month: the files of its run period and its command
    lines = []
    print(f'{"month":8s} {"run period":18s} {"files":>6s}  mp4')
    for year, month in months:
        pixel_path, trackstats_file, n_files = find_run(args.data_root, year, month)
        line, mp4_file = task_line(args, year, month, pixel_path, trackstats_file)
        lines.append(line)
        expected = calendar.monthrange(year, month)[1] * 24
        note = '' if n_files == expected else f'  ({expected - n_files} of {expected} hourly files missing)'
        print(f'{year}-{month:02d}   {os.path.basename(pixel_path):18s} {n_files:6d}  {os.path.basename(mp4_file)}{note}')

    # The files: the task list, the logs folder (a job whose log folder does not exist fails without a message) and the script
    output_dir = os.path.abspath(args.output_dir)
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    task_file = os.path.join(output_dir, f'tasklist_{args.name}.txt')
    slurm_file = os.path.join(output_dir, f'slurm.submit_{args.name}.sh')
    with open(task_file, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(slurm_file, 'w') as f:
        f.write(slurm_script(args, task_file, len(lines), log_dir))
    print(f'{len(lines)} tasks: {task_file}')
    print(f'Slurm script: {slurm_file}')
    command = ['sbatch', f'--array=1-{len(lines)}', slurm_file]
    print('Submit with: ' + ' '.join(command) + '    (add %N to the array, e.g. --array=1-14%4, to run at most N months at a time)')
    if args.submit:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
