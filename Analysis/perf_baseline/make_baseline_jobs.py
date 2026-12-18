"""
Write the configs and Slurm scripts of the baseline of docs/performance_tbpf.md: the previous Tb+PF MCS workflow (public PyFLEXTRKR
``main``, dense statistics) on one year, in the two layouts of the previous production runs:

    a2        one job on 8 nodes, all steps (a Dask scheduler and 128 workers per node, the job template of the previous runs)
    a1_track  8 nodes: idfeature, tracksingle
    a1_stats  1 node: gettracks ... speed (a LocalCluster of 64 workers); submit it with --dependency=afterok:<a1_track job id>

The tracking settings are copied from the stats config of a campaign of the new workflow (made by config/generate_tbpf_mcstracking_scripts.py),
so that only the code and the layout differ. Changed for the public code: the input is one folder (public main has no per-year sub-folders:
a folder of links to the files of the year and the first hour of the next), the run flags, the dense statistics (trackstats_dense_netcdf: 1,
as in the previous production configs), the output root. Nothing is submitted.

Usage:
    git worktree add --detach /path/to/code_public_main <public main commit>
    python make_baseline_jobs.py --code /path/to/code_public_main --new-config campaign_2020/config_..._stats202001_202012.yml \\
        --input-root /path/to/IR_IMERG_Combined_V07B --year 2020 --base-root /path/to/mcs_tbpf_baseline --account <account> \\
        --pyenv /path/to/conda/env --outdir baseline_2020

Outputs (in --outdir): config_<job>.yml, slurm_<job>.sh, logs/, a frozen copy of run_mcs_tbpf_mcsmip_timed.py (the jobs run this copy and
write ledger_<job>.jsonl here); the link folder <base-root>/input_<year>; the tracking outputs go to <base-root>/<year>_a2 and <year>_a1.
"""
import argparse
import glob
import os
import re
import shutil

# The steps of the public run script, in order
STEPS = ["idfeature", "tracksingle", "gettracks", "trackstats", "identifymcs",
         "matchpf", "robustmcs", "mapfeature", "speed"]

# The timed run script, next to this file (copied to --outdir)
RUNNER_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_mcs_tbpf_mcsmip_timed.py")


def baseline_jobs(base_root, year):
    """
    The baseline jobs: output root, steps, Dask mode, nodes, time limit, dependency.

    Args:
        base_root: str
            Root folder of the baseline outputs.
        year: int
            The tracked year (names the output folders).

    Returns:
        jobs: dict
            {job name: dict(root, steps, parallel, nodes, time, after)}; after is the name of the job to wait for, or None.
    """
    return {
        "a2":       dict(root=f"{base_root}/{year}_a2", steps=STEPS, parallel=2, nodes=8,
                         time="24:00:00", after=None),
        "a1_track": dict(root=f"{base_root}/{year}_a1", steps=STEPS[:2], parallel=2, nodes=8,
                         time="04:00:00", after=None),
        "a1_stats": dict(root=f"{base_root}/{year}_a1", steps=STEPS[2:], parallel=1, nodes=1,
                         time="30:00:00", after="a1_track"),
    }


def set_key(text, key, value):
    """
    Set a top-level key of a YAML text, keeping its comment; add the key if it is missing.

    Args:
        text: str
            The YAML text.
        key: str
            Key name (top level).
        value: str
            The value as YAML text (e.g. "True", "'20200101.0000'", "/path/").

    Returns:
        text: str
            The YAML text with the key set.
    """
    # Replace the value of an existing "key :" or "key:" line, keep what follows the "#"
    pattern = re.compile(rf"^({re.escape(key)}\s*:)[^#\n]*(#.*)?$", re.M)
    if pattern.search(text):
        return pattern.sub(lambda m: f"{m.group(1)} {value}" + (f"  {m.group(2)}" if m.group(2) else ""),
                           text, count=1)
    # Missing key: append it
    return text + f"\n{key}: {value}\n"


def drop_key(text, key):
    """
    Remove a top-level key line from a YAML text (no error if it is missing).

    Args:
        text: str
            The YAML text.
        key: str
            Key name (top level).

    Returns:
        text: str
            The YAML text without that line.
    """
    return re.sub(rf"^{re.escape(key)}\s*:.*\n", "", text, flags=re.M)


def make_link_folder(input_root, year, link_dir):
    """
    Folder of links to the input files of a year and the first hour of the next year.

    The new campaign reads the hours of the year and 00 UTC of 1 January of the next year (the end date is inclusive) from the per-year
    folders; the public code reads one folder.

    Args:
        input_root: str
            Folder of the per-year input folders (<input_root>/<year>/merg_<year>*.nc).
        year: int
            The tracked year.
        link_dir: str
            The folder of links (created if missing; existing links are kept).

    Returns:
        n: int
            Number of links in the folder.
    """
    os.makedirs(link_dir, exist_ok=True)
    # The files of the year, then the first hour of the next year
    files = sorted(glob.glob(f"{input_root}/{year}/merg_{year}*.nc"))
    files.append(f"{input_root}/{year + 1}/merg_{year + 1}010100_10km-pixel.nc")
    # Loop over the input files: one link each
    for f in files:
        link = os.path.join(link_dir, os.path.basename(f))
        if not os.path.lexists(link):
            os.symlink(f, link)
    return len(os.listdir(link_dir))


def make_config(name, job, base_text, link_dir, outdir, new_config):
    """
    Config of one baseline job from the stats config of the new campaign.

    Args:
        name: str
            Job name (a2, a1_track, a1_stats).
        job: dict
            Entry of baseline_jobs().
        base_text: str
            YAML text of the stats config of the new campaign.
        link_dir: str
            The folder of input links.
        outdir: str
            Folder of the configs and scripts.
        new_config: str
            Path of the stats config (written into the header of the config).

    Returns:
        path: str
            Path of the written config.
    """
    text = base_text
    # Run flags: the steps of this job on, all others off (also the steps of the new workflow only)
    for step in STEPS + ["rainmap", "trackpcp", "dense_netcdf", "remap_healpix", "regrid_mask"]:
        text = set_key(text, f"run_{step}", "True" if step in job["steps"] else "False")
    # Input: one folder (public main has no per-year sub-folders)
    text = set_key(text, "clouddata_path", f"{link_dir}/")
    text = drop_key(text, "clouddata_subdir_format")
    # Outputs: the root of this layout, the tracking folder of the previous workflow
    text = set_key(text, "root_path", f"{job['root']}/")
    text = set_key(text, "tracking_path_name", "tracking")
    # Dense statistics as in the previous production runs; the parallel mode of this job
    text = set_key(text, "stats_format", "dense")
    text = set_key(text, "trackstats_dense_netcdf", "1")
    text = set_key(text, "run_parallel", str(job["parallel"]))
    text = set_key(text, "nprocesses", "64")
    # Keys of the new workflow that the public code does not read
    for key in ["step_profile_dir", "skip_completed_steps", "verify_step_outputs"]:
        text = drop_key(text, key)
    # Write the config with a header that names its source
    header = (f"# Baseline {name}: public PyFLEXTRKR main, steps {', '.join(job['steps'])}; "
              f"written by {os.path.basename(__file__)} from {new_config}\n")
    path = os.path.join(outdir, f"config_{name}.yml")
    with open(path, "w") as fh:
        fh.write(header + text)
    return path


def make_slurm(name, job, config, outdir, code, account, pyenv, runner):
    """
    Slurm script of one baseline job.

    The multi-node jobs are the previous job template (8 nodes, a Dask scheduler, 128 workers per node, memory limit auto, the run 10 s
    after the workers are launched); the one-node job runs the LocalCluster of the run script.

    Args:
        name: str
            Job name.
        job: dict
            Entry of baseline_jobs().
        config: str
            Path of the job's config.
        outdir: str
            Folder of the scripts, the logs and the ledgers.
        code: str
            The pinned worktree of public main (put first in PYTHONPATH).
        account: str
            Slurm account.
        pyenv: str
            Conda environment to activate.
        runner: str
            The frozen copy of run_mcs_tbpf_mcsmip_timed.py.

    Returns:
        path: str
            Path of the written script.
    """
    ledger = os.path.join(outdir, f"ledger_{name}.jsonl")
    # Slurm header (regular QOS, whole nodes)
    head = f"""#!/bin/bash
#SBATCH -A {account}
#SBATCH -J base_{name}
#SBATCH --qos=regular
#SBATCH --nodes={job['nodes']}
#SBATCH -C cpu
#SBATCH --time={job['time']}
#SBATCH --exclusive
#SBATCH --output={outdir}/logs/log_{name}_%j.log
"""
    if job["nodes"] > 1:
        head = head.replace("#SBATCH -C cpu", "#SBATCH --ntasks-per-node=128\n#SBATCH --cpus-per-task=1\n#SBATCH -C cpu")
    # Environment: the conda env, the pinned public main first in PYTHONPATH
    env = f"""
# Baseline of the performance comparison (docs/performance_tbpf.md): previous workflow, public main
date
module load python
source activate {pyenv}
export PYTHONPATH={code}${{PYTHONPATH:+:$PYTHONPATH}}
"""
    if job["parallel"] == 2:
        # The previous multi-node template: scheduler, srun workers, a short wait, then the run
        body = f"""
ntasks=$(( $SLURM_NNODES * $SLURM_NTASKS_PER_NODE ))
echo "Total tasks: $ntasks"
scheduler_file=$SCRATCH/scheduler_${{SLURM_JOB_ID}}.json
rm -f $scheduler_file
export DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=3600s
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=3600s
dask scheduler --interface hsn0 --scheduler-file $scheduler_file &
dask_pid=$!
sleep 5
until [ -f $scheduler_file ]; do sleep 5; done
srun --ntasks=$ntasks --ntasks-per-node=$SLURM_NTASKS_PER_NODE \\
     dask worker --scheduler-file $scheduler_file --interface hsn0 --nthreads 1 --memory-limit auto &
sleep 10

python {runner} {config} {ledger} $scheduler_file
status=$?
kill -9 $dask_pid
date
exit $status
"""
    else:
        # One node: the run script starts its LocalCluster
        body = f"""
python {runner} {config} {ledger}
status=$?
date
exit $status
"""
    path = os.path.join(outdir, f"slurm_{name}.sh")
    with open(path, "w") as fh:
        fh.write(head + env + body)
    os.chmod(path, 0o755)
    return path


def parse_args():
    """
    Command-line arguments.

    Returns:
        args: argparse.Namespace
            code, new_config, input_root, year, base_root, account, pyenv, outdir (all required).
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="git worktree of public main (the folder holding pyflextrkr/)")
    p.add_argument("--new-config", required=True, help="stats config of the new campaign (the tracking settings to copy)")
    p.add_argument("--input-root", required=True, help="folder of the per-year input folders")
    p.add_argument("--year", required=True, type=int, help="the tracked year")
    p.add_argument("--base-root", required=True, help="root of the baseline outputs and of the input link folder")
    p.add_argument("--account", required=True, help="Slurm account")
    p.add_argument("--pyenv", required=True, help="conda environment to activate in the jobs")
    p.add_argument("--outdir", required=True, help="folder of the configs, scripts, logs and ledgers")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outdir = os.path.abspath(args.outdir)
    os.makedirs(os.path.join(outdir, "logs"), exist_ok=True)

    # Frozen copy of the timed run script: a queued job does not see later edits of the repository
    runner = os.path.join(outdir, os.path.basename(RUNNER_SOURCE))
    shutil.copy2(RUNNER_SOURCE, runner)

    # Input links of the year
    link_dir = f"{args.base_root}/input_{args.year}"
    print(f"input links: {make_link_folder(args.input_root, args.year, link_dir)} in {link_dir}")

    # Loop over the jobs: write the config and the Slurm script of each
    with open(args.new_config) as fh:
        base_text = fh.read()
    for name, job in baseline_jobs(args.base_root, args.year).items():
        cfg = make_config(name, job, base_text, link_dir, outdir, args.new_config)
        scr = make_slurm(name, job, cfg, outdir, args.code, args.account, args.pyenv, runner)
        after = f"  (submit with --dependency=afterok:<job id of {job['after']}>)" if job["after"] else ""
        print(f"{name}: {cfg}\n    {scr}{after}")
