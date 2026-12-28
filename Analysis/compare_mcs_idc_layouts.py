#!/usr/bin/env python
"""
Compare the two job layouts of the MCS-IDC tracking (docs/tbradar_mcs_idc.md#performance): a year as a split campaign (a track job per month,
all at once, then a stats job on 2 nodes that stitches the months) and a year as one job of all steps on one node.

Runs that are compared:

    campaign 2021    the split campaign of MRMS 2021 (performance.json of Analysis/collect_campaign_performance.py): 12 track jobs of one node
                     side by side, then the stats job on 2 nodes; the input is the combined MergedIR + MRMS files
    one job 2021     the same year and input in one job on one node with 100 Dask workers (the log of the run: step times only, the start
                     and the end of the job are not in it)
    one job, years   the production years (generate_mcs_idc_year_jobs.py: one job per year, one node, 100 workers, the separate input files of
                     the data set): the step times from the job logs, the run time and the queue wait from sacct; one group per radar data set
    2 nodes, years   the same with a Dask cluster on 2 nodes (generate_mcs_idc_year_jobs.py --nodes 2: the final production of 2002-2026). The
                     number of nodes comes from sacct. The MRMS jobs first regrid the radar data (--regrid-mrms); this part is stored apart

Compute time = the run time of the jobs one after the other (the 12 track jobs of a campaign side by side: the longest counts); queue waits are
not counted and are stored apart. Node-hours = run time x nodes of every job. The step colors and the look are those of
Analysis/make_performance_tbpf_figures.py; PNG files are not committed (docs/docs_assets.md).

    python Analysis/compare_mcs_idc_layouts.py --campaign performance.json --one-job-log year2021_rec1.log,year2021_rec1_stats.log \\
        --years mrms:log/mrms_2021_63520029.log,... --years gridrad_v3:... --sacct sacct_prod.txt,sacct_2node.txt -o compare.json --outdir figs

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_performance_tbpf_figures as F  # noqa: E402

SCHEMA = "mcs_idc_layout_comparison/1"
# The steps of the MCS-IDC tracking, in pipeline order, and the time of a job that is not a step (start of Python and Dask, stitching, shutdown)
STEPS = ("idfeature", "tracksingle", "gettracks", "trackstats", "identifymcs", "matchpf", "robustmcs", "mapfeature", "speed", "dense_netcdf",
         "monthly_stats")
OTHER = "setup"
# Run colors: the campaign in gray, the jobs on one node in blues, those on two nodes in oranges
RUN_COLOR = {"campaign": "#6f6e69", "one_job": "#2a78d6", "mrms": "#7fb3ec", "gridrad_v3": "#0b4f99", "gridrad_v4": "#a8c8ee",
             "mrms_2nodes": "#f2a65a", "gridrad_v3_2nodes": "#b8560f", "gridrad_v4_2nodes": "#f7cfa3"}
SOURCE_LABEL = {"mrms": "MRMS", "gridrad_v3": "GridRad v3.1", "gridrad_v4": "GridRad v4"}
# A step line of the job logs (pyflextrkr.step_timing)
STEP_LINE = re.compile(r"Step (\w+) finished in ([0-9.]+) min")
# The output of `date` in a job log, e.g. Wed Dec 23 10:43:40 PM PST 2026
DATE_LINE = re.compile(r"^[A-Z][a-z]{2} ([A-Z][a-z]{2} +\d+ [\d:]+ [AP]M) P[SD]T (\d{4})$")
TIME_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - ")


########################################################################################################################
# Collect
########################################################################################################################
def step_minutes(log_paths):
    """
    The minutes of every step of a run from its logs (the last line of a step wins: a step that was run again).

    Args:
        log_paths: list of strings
            Log files of the run, in order.

    Returns:
        steps: dictionary
            {step: minutes} in pipeline order.
    """
    found = {}
    # Loop over the logs and their lines: keep the time of every step
    for path in log_paths:
        with open(path, errors="replace") as f:
            for line in f:
                m = STEP_LINE.search(line)
                if m:
                    found[m.group(1)] = float(m.group(2))
    return {s: found[s] for s in STEPS if s in found}


def log_span_minutes(log_paths):
    """
    Minutes from the first to the last time stamp of the logs (the part of a job that Python logs; the start of the job before it is missing).

    Args:
        log_paths: list of strings

    Returns:
        minutes: float or None
    """
    stamps = []
    for path in log_paths:
        with open(path, errors="replace") as f:
            for line in f:
                m = TIME_LINE.match(line)
                if m:
                    stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    return (max(stamps) - min(stamps)).total_seconds() / 60 if stamps else None


def regrid_minutes(path):
    """
    Minutes of the regridding step at the start of a job (generate_mcs_idc_year_jobs.py --regrid-mrms): between the first two `date` lines of its log.

    Args:
        path: string

    Returns:
        minutes: float
            0 if the job did not regrid.
    """
    dates, regrid = [], False
    with open(path, errors="replace") as f:
        for line in f:
            regrid = regrid or line.startswith("regridded files:")
            m = DATE_LINE.match(line.strip())
            if m:
                dates.append(datetime.strptime(" ".join(m.groups()), "%b %d %I:%M:%S %p %Y"))
            if regrid and len(dates) >= 2:
                return (dates[1] - dates[0]).total_seconds() / 60
    return 0.0


def read_sacct(paths):
    """
    The jobs of sacct files (-X -n -P --format=JobID,JobName,State,Submit,Start,End,ElapsedRaw,NNodes,NodeList).

    Args:
        paths: string
            One file, or several, comma-separated.

    Returns:
        jobs: dictionary
            {job id: {name, state, wait_min, run_min, nodes}}.
    """
    jobs = {}
    # Loop over the files and their lines; a job that never started has no start time
    for path in paths.split(","):
        for line in open(path).read().splitlines():
            p = line.strip().split("|")
            if len(p) < 8 or p[4] in ("None", "Unknown"):
                continue
            submit, start = datetime.fromisoformat(p[3]), datetime.fromisoformat(p[4])
            jobs[p[0]] = {"name": p[1], "state": p[2], "wait_min": (start - submit).total_seconds() / 60, "run_min": int(p[6]) / 60, "nodes": int(p[7])}
    return jobs


def run_of_campaign(path):
    """
    The split campaign from its performance JSON: node-hours and minutes of every step, the compute time and the clock segments.

    Args:
        path: string
            performance.json of collect_campaign_performance.py.

    Returns:
        run: dictionary
            key, label, node_hours, compute_h, steps_node_hours {step: node-hours}, segments [{step, start_h, hours}], queue (text).
    """
    d = json.load(open(path))["derived"]
    track, stats = d["track_jobs"], d["stats_job"]
    nh = {}
    # Track jobs: their steps on one node each, the rest of the job is setup
    for j in track:
        for s, m in j["steps_min"].items():
            nh[s] = nh.get(s, 0.0) + m / 60 * j["nodes"]
        nh[OTHER] = nh.get(OTHER, 0.0) + (j["elapsed_min"] - sum(j["steps_min"].values())) / 60 * j["nodes"]
    # Stats job: every step on all its nodes (the other nodes wait during the serial steps)
    for s, m in stats["steps_min"].items():
        nh[s] = nh.get(s, 0.0) + m / 60 * stats["nodes"]
    nh[OTHER] += (stats["elapsed_min"] - sum(stats["steps_min"].values())) / 60 * stats["nodes"]
    # Clock: the longest track job, then the stats job
    longest = max(track, key=lambda j: j["elapsed_min"])
    segments, t = [], 0.0
    for job in (longest, stats):
        rest = job["elapsed_min"] - sum(job["steps_min"].values())
        for s, m in [(OTHER, job.get("setup_min", 0.0))] + [(s, job["steps_min"][s]) for s in STEPS if s in job["steps_min"]] + \
                    [(OTHER, max(rest - job.get("setup_min", 0.0), 0.0))]:
            segments.append({"step": s, "start_h": t, "hours": m / 60})
            t += m / 60
    return {"key": "campaign", "label": "campaign 2021, MRMS\n(12 track jobs + stats job on 2 nodes)", "n": 1, "node_hours": d["node_hours"]["total"],
            "compute_h": t, "steps_node_hours": {s: nh[s] for s in STEPS + (OTHER,) if s in nh}, "segments": segments,
            "queue": None}


def run_of_one_job(key, label, logs, run_min=None, wait_min=None, nodes=1):
    """
    One job of all steps.

    Args:
        key, label: string
        logs: list of strings
            Its log files.
        run_min: float (default: None)
            Run time from sacct; None: the time span of the logs (a run on an interactive node).
        wait_min: float (default: None)
            Queue wait from sacct.
        nodes: int (default: 1)
            Nodes of the job.

    Returns:
        run: dictionary
            As run_of_campaign, with steps_min and regrid_min (the regridding at the start of the job, in none of the other numbers).
    """
    steps = step_minutes(logs)
    run_min = run_min if run_min is not None else log_span_minutes(logs)
    regrid = regrid_minutes(logs[0])
    run_min -= regrid
    setup = max(run_min - sum(steps.values()), 0.0)
    segments, t = [{"step": OTHER, "start_h": 0.0, "hours": setup / 60}], setup / 60
    for s, m in steps.items():
        segments.append({"step": s, "start_h": t, "hours": m / 60})
        t += m / 60
    nh = {s: m / 60 * nodes for s, m in steps.items()}
    nh[OTHER] = setup / 60 * nodes
    return {"key": key, "label": label, "n": 1, "nodes": nodes, "regrid_min": regrid, "node_hours": run_min / 60 * nodes, "compute_h": run_min / 60, "steps_min": steps, "steps_node_hours": nh,
            "segments": segments, "wait_min": wait_min}


def group_of_years(source, logs_by_job, sacct):
    """
    The production years of one radar data set: every year a one-job run, all with the same number of nodes; the group has the median
    and the range of every step.

    Args:
        source: string
            gridrad_v3, gridrad_v4 or mrms.
        logs_by_job: list of (job id, log path)
        sacct: dictionary
            read_sacct output.

    Returns:
        group: dictionary
            key, label, n, node_hours (median), node_hours_range, compute_h, steps_node_hours (median), steps_range {step: [min, max]},
            segments (the median year), years [{job, name, run_min, wait_min}], wait_min_range, nodes, steps_median_min, regrid_min (median).
    """
    years = [run_of_one_job(source, job, [log], sacct[job]["run_min"], sacct[job]["wait_min"], sacct[job]["nodes"]) for job, log in logs_by_job]
    nodes = {y["nodes"] for y in years}
    if len(nodes) > 1:
        raise SystemExit(f"ERROR: {source}: jobs with different numbers of nodes in one group: {sorted(nodes)}")
    nodes = nodes.pop()
    for (job, _), y in zip(logs_by_job, years):
        y["job"], y["name"] = job, sacct[job]["name"]
    keys = [s for s in STEPS + (OTHER,) if all(s in y["steps_node_hours"] for y in years)]
    med = {s: float(np.median([y["steps_node_hours"][s] for y in years])) for s in keys}
    rng = {s: [float(min(y["steps_node_hours"][s] for y in years)), float(max(y["steps_node_hours"][s] for y in years))] for s in keys}
    nh = np.array([y["node_hours"] for y in years])
    # The median year (by run time) is drawn on the clock
    mid = years[int(np.argsort(nh)[len(nh) // 2])]
    waits = [y["wait_min"] for y in years]
    hours = np.array([y["compute_h"] for y in years])
    return {"key": source if nodes == 1 else f"{source}_{nodes}nodes", "nodes": nodes, "n": len(years),
            "label": f"{SOURCE_LABEL[source]}, {nodes} node{'s' if nodes > 1 else ''}\n({len(years)} years, separate input files)",
            "steps_median_min": {s: float(np.median([y["steps_min"][s] for y in years])) for s in keys if s != OTHER},
            "regrid_min": float(np.median([y["regrid_min"] for y in years])), "compute_h_range": [float(hours.min()), float(hours.max())],
            "node_hours": float(np.median(nh)), "node_hours_range": [float(nh.min()), float(nh.max())], "compute_h": float(np.median(hours)),
            "steps_node_hours": med, "steps_range": rng, "segments": mid["segments"], "median_year": mid["name"],
            "years": [{"job": y["job"], "name": y["name"], "run_min": y["compute_h"] * 60, "regrid_min": y["regrid_min"], "wait_min": y["wait_min"], "steps_min": y["steps_min"]} for y in years],
            "wait_min_range": [float(min(waits)), float(max(waits))], "wait_min_median": float(np.median(waits))}


########################################################################################################################
# Figures
########################################################################################################################
def times(q):
    """A factor as text: 2.5x, or 1.4x."""
    return f"{q:.1f}×"


def fig_steps(data, outdir, name):
    """
    Figure 1: node-hours of each step in every run (dots on a log axis, a whisker for the range of the production years) and the node-hours of
    a year (bars).

    Args:
        data: dictionary
            The comparison (runs, tag).
        outdir, name: string
            Output folder and the slug of the file name (perf_tbpf_<name>_compare_steps.png).

    Returns:
        path: string
    """
    runs = data["runs"]
    steps = [s for s in STEPS + (OTHER,) if any(s in r["steps_node_hours"] for r in runs)]
    F.setup()
    fig = plt.figure(figsize=(12.6, 8.2))
    F.title(fig, f"{data['tag']}: node-hours of each step, split campaign and one job per year on 1 and 2 nodes",
            "Perlmutter CPU nodes, the example config (recommended settings). Left: every step (log axis; whiskers: the range of the production "
            "years). Right: a year.")
    # Years of the same data set on one and on two nodes, for the second column of factors
    one, two = ([r for r in runs if r["key"] == k] for k in ("gridrad_v3", "gridrad_v3_2nodes"))
    # The panels end below the legend, so that the factor header above the left panel does not touch it
    ax = fig.add_axes([0.13, 0.185, 0.44, 0.585])
    axt = fig.add_axes([0.755, 0.185, 0.235, 0.585])
    fig.add_artist(Line2D([0.705, 0.705], [0.13, 0.80], transform=fig.transFigure, color=F.GRID, linewidth=1.0))
    offsets = np.linspace(-0.33, 0.33, len(runs))
    # Left panel: one row per step, a dot per run (shifted a little, so that the runs do not hide each other)
    for i, step in enumerate(steps):
        for k, r in enumerate(runs):
            v = r["steps_node_hours"].get(step)
            if not v:
                continue
            if "steps_range" in r and step in r["steps_range"]:
                lo, hi = r["steps_range"][step]
                ax.plot([lo, hi], [i + offsets[k]] * 2, color=RUN_COLOR[r["key"]], linewidth=1.6, alpha=0.7, zorder=3)
            ax.plot(v, i + offsets[k], marker="o", markersize=7.5, linestyle="none", color=RUN_COLOR[r["key"]], markeredgecolor=F.SURFACE,
                    markeredgewidth=1.3, zorder=4)
        # Campaign against the one job of the same input, at the right end of the row
        c, o = runs[0]["steps_node_hours"].get(step), runs[1]["steps_node_hours"].get(step)
        if c and o and step != OTHER:
            ax.text(1.01, i, times(c / o), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.2, fontweight="semibold", color=F.INK)
        # Time of the step on one node against two nodes, GridRad v3.1
        if one and two and step in one[0]["steps_median_min"] and step in two[0]["steps_median_min"]:
            ax.text(1.15, i, times(one[0]["steps_median_min"][step] / two[0]["steps_median_min"][step]), transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=9.2, fontweight="semibold", color=RUN_COLOR["gridrad_v3_2nodes"])
    # Light bands behind every second step, because a row has many dots
    for i in range(0, len(steps), 2):
        ax.axhspan(i - 0.5, i + 0.5, color=F.GRID, alpha=0.35, linewidth=0, zorder=0)
    ax.set_ylim(-0.5, len(steps) - 0.5)
    ax.set_xscale("log")
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([F.STEP_LABEL.get(s, s) if s != OTHER else "setup, stitch, idle" for s in steps])
    ax.invert_yaxis()
    ax.set_xlabel("node-hours of the step (log scale)")
    F.style(ax, grid="x")
    ax.text(1.01, -0.6, "node-h:\ncampaign /\none job", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.2, color=F.INK2)
    if one and two:
        ax.text(1.15, -0.6, "time:\n1 node /\n2 nodes", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.2,
                color=RUN_COLOR["gridrad_v3_2nodes"])

    # Right panel: node-hours of a year, with the range of the production years
    for j, r in enumerate(runs):
        # The part of the dense netCDF file is light, because the older runs made it outside the job
        dense = r["steps_node_hours"].get("dense_netcdf", 0.0)
        axt.bar(j, r["node_hours"] - dense, 0.66, color=RUN_COLOR[r["key"]], edgecolor=F.SURFACE, linewidth=1.2, zorder=3)
        if dense:
            axt.bar(j, dense, 0.66, bottom=r["node_hours"] - dense, color=RUN_COLOR[r["key"]], alpha=0.4, edgecolor=F.SURFACE, linewidth=1.2, zorder=3)
        if "node_hours_range" in r:
            lo, hi = r["node_hours_range"]
            axt.plot([j, j], [lo, hi], color=F.INK2, linewidth=1.2, zorder=4)
        top = r.get("node_hours_range", [0, r["node_hours"]])[1]
        axt.annotate(f"{r['node_hours']:.2f}", (j, top), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=F.INK2)
    axt.set_xticks(range(len(runs)))
    axt.set_xticklabels([r["short"] for r in runs], fontsize=7.2)
    axt.set_ylim(0, max(r.get("node_hours_range", [0, r["node_hours"]])[1] for r in runs) * 1.2)
    axt.set_ylabel("node-hours of a year")
    F.style(axt, grid="y")
    handles = [Patch(facecolor=RUN_COLOR[r["key"]], label=r["label"].replace("\n", " ")) for r in runs]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.925), ncol=3, handlelength=1.2, fontsize=8.8)
    fig.text(0.012, 0.012, "Black factor: node-hours of the campaign divided by those of one job of the same year and input (MRMS 2021).\n"
             "Orange factor: time of the step on 1 node divided by that on 2 nodes (GridRad v3.1, median years). The code also changed between these runs (faster tracksingle).\n"
             "Light part of the bars: the dense netCDF file, a step that the other runs did not include.\n"
             "MRMS on 2 nodes read much smaller radar files (faster idfeature). Its jobs regridded them first, which is not counted.",
             ha="left", va="bottom", fontsize=8.5, color=F.INK2)
    return F.save(fig, outdir, f"perf_tbpf_{name}_compare_steps")


def fig_clock(data, outdir, name):
    """
    Figure 2: a year in compute time: one row per run, its jobs one after the other (queue waits not counted), with its compute time, node-hours
    and queue wait.

    Args:
        data: dictionary
            The comparison (runs, tag).
        outdir, name: string
            Output folder and the slug of the file name (perf_tbpf_<name>_compare_clock.png).

    Returns:
        path: string
    """
    runs = data["runs"]
    F.setup()
    fig = plt.figure(figsize=(12.0, 1.9 + 0.88 * len(runs)))
    F.title(fig, f"{data['tag']}: a year in compute time",
            "Each row is one way to track a year, its jobs one after the other (queue waits not counted, given at the right); the 12 track jobs "
            "of the campaign run side by side.\nThe production rows show the median year of their data set.")
    ax = fig.add_axes([0.20, 0.19, 0.52, 0.65])
    xmax = max(max(g["start_h"] + g["hours"] for g in r["segments"]) for r in runs)
    # Loop over the runs (rows) and their segments
    for i, r in enumerate(runs):
        for g in r["segments"]:
            if g["hours"] <= 0:
                continue
            F.bar(ax, i, g["start_h"], g["hours"], 0.62, F.STEP_COLOR.get(g["step"], F.STEP_COLOR["setup"]))
            label = F.STEP_LABEL.get(g["step"], g["step"]) if g["step"] != OTHER else ""
            seg_in = g["hours"] / (xmax * 1.02) * 0.52 * fig.get_figwidth()
            if label and seg_in > F.text_size_in(fig, label, fontsize=7.8)[0] + 0.08:
                ax.text(g["start_h"] + g["hours"] / 2, i, label, ha="center", va="center", fontsize=7.8,
                        color=F.text_color(F.STEP_COLOR.get(g["step"], F.STEP_COLOR["setup"])))
        end = max(g["start_h"] + g["hours"] for g in r["segments"])
        text = f"{r['compute_h'] * 60:.0f} min, {r['node_hours']:.2f} node-h"
        if r.get("queue"):
            text += f"\n{r['queue']}"
        ax.text(end + xmax * 0.01, i, text, ha="left", va="center", fontsize=8.8, color=F.INK)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([r["label"] for r in runs], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.02)
    ax.set_xlabel("compute time [h]")
    F.style(ax, grid="x")
    used = [s for s in STEPS + (OTHER,) if any(g["step"] == s and g["hours"] > 0 for r in runs for g in r["segments"])]
    handles = [Patch(facecolor=F.STEP_COLOR[s], label=F.STEP_LABEL.get(s, s) if s != OTHER else "setup, stitch, idle") for s in used]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.0), ncol=6, handlelength=1.2, fontsize=8.6, columnspacing=1.1)
    return F.save(fig, outdir, f"perf_tbpf_{name}_compare_clock")


########################################################################################################################
# Command line
########################################################################################################################
def main(argv=None):
    """Collect the runs, write the JSON and the two figures, print the totals."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign", required=True, help="performance.json of the split campaign (collect_campaign_performance.py)")
    parser.add_argument("--campaign-queue", default=None, help="text of the queue waits of the campaign (they are in its sacct, not in the JSON)")
    parser.add_argument("--one-job-log", required=True, help="logs of the one-job run of the same year and input, comma-separated")
    parser.add_argument("--years", action="append", default=[], help="<source>:<job id>=<log>,... the production years of one data set")
    parser.add_argument("--sacct", required=True, help="sacct of the production jobs, comma-separated files (-X -n -P, see read_sacct)")
    parser.add_argument("--tag", default="MCS-IDC tracking, CONUS")
    parser.add_argument("-o", "--output", required=True, help="output JSON")
    parser.add_argument("--outdir", required=True, help="folder of the figures")
    parser.add_argument("--name", default="mcs_idc_layouts")
    args = parser.parse_args(argv)
    sacct = read_sacct(args.sacct)
    camp = run_of_campaign(args.campaign)
    camp["queue"], camp["short"] = args.campaign_queue, "campaign\n2021"
    one = run_of_one_job("one_job", "one job 2021, MRMS, 1 node\n(same input as the campaign)", args.one_job_log.split(","))
    one["short"], one["queue"] = "one job\n2021", "interactive node"
    runs = [camp, one]
    # The groups of production years
    for spec in args.years:
        source, items = spec.split(":", 1)
        logs = [tuple(item.split("=", 1)) for item in items.split(",")]
        g = group_of_years(source, logs, sacct)
        g["short"] = f"{SOURCE_LABEL[source].replace(' ', chr(10))}\n{g['nodes']} node{'s' if g['nodes'] > 1 else ''}"
        lo, hi = g["wait_min_range"]
        g["queue"] = f"queue {lo:.0f}-{hi:.0f} min" if hi < 180 else f"queue {lo / 60:.1f}-{hi / 60:.1f} h"
        if g["regrid_min"]:
            g["queue"] += f"; + {g['regrid_min']:.0f} min regridding"
        runs.append(g)
    data = {"schema": SCHEMA, "tag": args.tag, "runs": runs, "collected": datetime.now().isoformat(timespec="seconds"),
            "ratios": {"campaign_vs_one_job": {"compute": camp["compute_h"] / one["compute_h"], "node_hours": camp["node_hours"] / one["node_hours"]}}}
    with open(args.output, "w") as f:
        json.dump(data, f, indent=1)
    os.makedirs(args.outdir, exist_ok=True)
    print(fig_steps(data, args.outdir, args.name))
    print(fig_clock(data, args.outdir, args.name))
    # Totals for the documentation
    for r in runs:
        extra = f" range {r['node_hours_range'][0]:.2f}-{r['node_hours_range'][1]:.2f}" if "node_hours_range" in r else ""
        print(f"{r['label'].replace(chr(10), ' '):70s} compute {r['compute_h'] * 60:6.1f} min  node-h {r['node_hours']:.2f}{extra}  {r.get('queue') or ''}")
        print("   node-hours: " + ", ".join(f"{s} {v:.3f}" for s, v in r["steps_node_hours"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
