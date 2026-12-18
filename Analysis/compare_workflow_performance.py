#!/usr/bin/env python
"""
Compare the new Tb+PF MCS workflow (a campaign: monthly track jobs, stitching, a multi-node stats job with row tables) with the previous one
(public PyFLEXTRKR main, `run_mcs_tbpf_mcsmip.py`, dense statistics) on the same year, and draw the two "hero" figures of docs/performance_tbpf.md.

Two sub-commands:

  collect   one JSON file from
              - the campaign JSON of the new workflow (Analysis/collect_campaign_performance.py),
              - the step ledgers of the previous workflow (one JSONL file per job, written by the timed copy of the public run script:
                one line per step with its start, end and wall time, a setup line and a provenance line),
              - sacct of the previous workflow's jobs (or a saved text of it).
            A run of the previous workflow is one or more jobs run one after the other (the one-job layout, or the split layout: idfeature and
            tracksingle on several nodes, then the other steps on one node).
  figures   the two PNG files from that JSON:
              perf_tbpf_<name>_compare_steps     node-hours of each step in every run (log axis) and the node-hours of the year (linear axis)
              perf_tbpf_<name>_compare_clock     the year in compute time: every run as a row of its steps, with its compute time and node-hours

What is compared: the steps both workflows have, idfeature ... speed, and the dense netCDF file of the final statistics (written by speed in the previous
workflow, by the dense_netcdf step in the new one). The rain maps and the accumulation along the tracks (rainmap, trackpcp) of the new workflow have no
counterpart; they are drawn hatched in the clock figure and left out of every total of the comparison. Compute time = the run time of the jobs one after
the other (the 12 track jobs of the new workflow run side by side: the longest counts); queue waits are not counted and are stored apart.

    python Analysis/compare_workflow_performance.py collect --new campaign_2020.json --previous one_job=ledger_a2.jsonl \\
        --previous split=ledger_a1_track.jsonl,ledger_a1_stats.jsonl --tag "IMERG V07B 2020" -o compare_2020.json [--save-sacct sacct.txt]
    python Analysis/compare_workflow_performance.py figures --data compare_2020.json --outdir figs --name imerg_2020

The figures use the look and the step colors of Analysis/make_performance_tbpf_figures.py; the run colors (two grays for the previous layouts, the blue
of the CONUS figures for the new one) passed the data-viz palette validator. PNG files are not committed (docs/docs_assets.md).

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect_campaign_performance as C  # noqa: E402
import make_performance_tbpf_figures as F  # noqa: E402

SCHEMA = "tbpf_workflow_comparison/1"
# The steps that both workflows have, in pipeline order (dense_netcdf: the dense final file; in the previous workflow speed writes it)
COMPARED_STEPS = ("idfeature", "tracksingle", "gettracks", "trackstats", "identifymcs", "matchpf", "robustmcs", "mapfeature", "speed", "dense_netcdf")
# Steps of the new workflow without a counterpart: drawn, never counted in a total of the comparison
NOT_COMPARED = ("rainmap", "trackpcp")
# Time of a job that is not a step (start of Python and Dask, the stitching, the shutdown)
OTHER = "setup"
# Run colors: the previous layouts in two grays, the new workflow in the blue of the CONUS "now" bars
RUN_COLOR = {"one_job": "#6f6e69", "split": "#bdbcb7", "new": "#2a78d6"}
RUN_LABEL = {"one_job": "previous, one job", "split": "previous, split jobs", "new": "new workflow"}


########################################################################################################################
# Collect
########################################################################################################################
def read_jsonl(path):
    """
    The records of a JSONL file.

    Args:
        path: string
            The file.

    Returns:
        records: list of dict
    """
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def aware(text, tzinfo):
    """
    A time of the ledger (ISO, local time without an offset) as an aware datetime in the time zone of sacct.

    Args:
        text: string
            ISO time of the ledger.
        tzinfo: datetime.tzinfo
            The offset of the sacct times of the same job.

    Returns:
        time: datetime.datetime
    """
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=tzinfo)


def previous_job(ledger_path, sacct_jobs):
    """
    One job of the previous workflow: its steps from the ledger, its run time and nodes from sacct.

    Args:
        ledger_path: string
            The JSONL ledger of the job (step, setup and provenance lines; every line carries the Slurm job id).
        sacct_jobs: dictionary
            parse_sacct of collect_campaign_performance: {job id: {'job': row, 'steps': {...}}}.

    Returns:
        job: dictionary
            name, job_id, nodes, state, submit / start / end (ISO), elapsed_min, wait_min, max_rss_gib, steps {step: minutes},
            other_min (job time outside the steps), provenance (modules from outside the pinned code).

    Raises:
        ValueError: the ledger has no job id, or sacct does not know the job.
    """
    records = read_jsonl(ledger_path)
    # The job id of the ledger: the last run of the job counts (a ledger of a resubmitted job holds the lines of every attempt)
    ids = [r.get("job_id") for r in records if r.get("job_id")]
    if not ids:
        raise ValueError(f"{ledger_path}: no job id in the ledger")
    job_id = ids[-1]
    entry = sacct_jobs.get(job_id)
    if entry is None or entry["job"] is None:
        raise ValueError(f"{ledger_path}: job {job_id} is not in sacct")
    row = entry["job"]
    start, end, submit = C.parse_time(row["Start"]), C.parse_time(row["End"]), C.parse_time(row["Submit"])

    # Steps of this job id, in the order they ran
    steps = {}
    for rec in records:
        if rec.get("kind") == "step" and rec.get("job_id") == job_id:
            steps[rec["step"]] = round(rec["wall_s"] / 60.0, 3)
    step_records = [r for r in records if r.get("kind") == "step" and r.get("job_id") == job_id]
    elapsed_min = int(row["ElapsedRaw"]) / 60.0

    # Where the steps sit in the job: minutes from the start of the job to the first step (setup), the rest is the shutdown
    first_min = ((aware(step_records[0]["start"], start.tzinfo) - start).total_seconds() / 60.0) if step_records else elapsed_min
    provenance = [r for r in records if r.get("kind") == "provenance"]
    outside = (provenance[-1].get("outside_modules_main", []) + sum(provenance[-1].get("outside_modules_workers", {}).values(), [])
               if provenance else None)
    return {
        "name": row["JobName"], "job_id": job_id, "nodes": int(row["NNodes"]), "state": row["State"],
        "submit": row["Submit"], "start": row["Start"], "end": row["End"],
        "elapsed_min": round(elapsed_min, 3), "wait_min": round((start - submit).total_seconds() / 60.0, 1),
        "max_rss_gib": C.parse_rss_gib((entry["steps"].get("batch") or {}).get("MaxRSS", "")),
        "steps": steps, "setup_min": round(max(first_min, 0.0), 3),
        "other_min": round(max(elapsed_min - sum(steps.values()), 0.0), 3),
        "outside_modules": outside,
    }


def previous_run(key, ledger_paths, sacct_jobs):
    """
    A run of the previous workflow: its jobs one after the other, as segments on the compute-time axis.

    Args:
        key: string
            Name of the run ('one_job', 'split').
        ledger_paths: list of string
            The ledgers of its jobs, in the order the jobs ran.
        sacct_jobs: dictionary
            parse_sacct of collect_campaign_performance.

    Returns:
        run: dictionary
            key, label, jobs, segments [{job, step, start_h, hours, nodes, node_hours, compared}], compute_h, node_hours, wait_min.
    """
    jobs = [previous_job(p, sacct_jobs) for p in ledger_paths]
    segments, clock = [], 0.0
    # Loop over the jobs in the order they ran: the setup of a job, its steps, then what is left of its run time
    for job in jobs:
        parts = [(OTHER, job["setup_min"])] + list(job["steps"].items())
        parts.append((OTHER, max(job["elapsed_min"] - job["setup_min"] - sum(job["steps"].values()), 0.0)))
        for step, minutes in parts:
            if minutes <= 0:
                continue
            # A segment: where it starts on the clock, how long it is, what it costs on the nodes of its job
            segments.append({"job": job["name"], "step": step, "start_h": round(clock, 4), "hours": round(minutes / 60.0, 4),
                             "nodes": job["nodes"], "node_hours": round(minutes / 60.0 * job["nodes"], 4), "compared": True})
            clock += minutes / 60.0
    return {"key": key, "label": RUN_LABEL.get(key, key), "jobs": jobs, "segments": segments,
            "compute_h": round(sum(j["elapsed_min"] for j in jobs) / 60.0, 3),
            "node_hours": round(sum(j["elapsed_min"] / 60.0 * j["nodes"] for j in jobs), 3),
            "wait_min": [j["wait_min"] for j in jobs]}


def new_run(campaign):
    """
    The new workflow from the JSON of collect_campaign_performance: the 12 track jobs side by side, then the stats job.

    The track phase on the clock is the longest track job (its steps); its node-hours are those of all 12 jobs. The steps without a counterpart
    in the previous workflow (rain maps, trackpcp) are segments with compared = False: drawn, not counted.

    Args:
        campaign: dictionary
            The JSON of collect_campaign_performance (schema tbpf_campaign_performance/1).

    Returns:
        run: dictionary
            As previous_run, plus the totals with every step (compute_h_all, node_hours_all).
    """
    d = campaign["derived"]
    tracks = d["track_jobs"]
    longest = max(tracks, key=lambda t: t["elapsed_min"])
    n = len(tracks)
    segments, clock = [], 0.0

    # Track phase: the steps of the longest job on the clock, the node-hours of every month for each step
    track_parts = [(OTHER, longest["setup_min"])] + list(longest["steps_min"].items())
    track_parts.append((OTHER, longest["elapsed_min"] - longest["setup_min"] - sum(longest["steps_min"].values())))
    for step, minutes in track_parts:
        if minutes <= 0:
            continue
        # node-hours of this step over the 12 months (setup and shutdown: the rest of every job)
        if step == OTHER:
            nh = sum(t["elapsed_min"] - sum(t["steps_min"].values()) for t in tracks) / 60.0 * (minutes / max(
                longest["elapsed_min"] - sum(longest["steps_min"].values()), 1e-9))
        else:
            nh = sum(t["steps_min"].get(step, 0.0) for t in tracks) / 60.0
        segments.append({"job": f"{n} track jobs", "step": step, "start_h": round(clock, 4), "hours": round(minutes / 60.0, 4),
                         "nodes": 1, "node_hours": round(nh, 4), "compared": True})
        clock += minutes / 60.0

    # Stats job: setup + stitch, its steps, the rest of its run time
    s = d["stats_job"]
    stats_parts = [(OTHER, s["setup_min"])] + list(s["steps_min"].items())
    stats_parts.append((OTHER, max(s["elapsed_min"] - s["setup_min"] - sum(s["steps_min"].values()), 0.0)))
    for step, minutes in stats_parts:
        if minutes <= 0:
            continue
        segments.append({"job": s["name"], "step": step, "start_h": round(clock, 4), "hours": round(minutes / 60.0, 4),
                         "nodes": s["nodes"], "node_hours": round(minutes / 60.0 * s["nodes"], 4), "compared": step not in NOT_COMPARED})
        clock += minutes / 60.0

    # Totals: compared steps only, and everything
    compared = [g for g in segments if g["compared"]]
    clock_compared = longest["elapsed_min"] / 60.0 + sum(g["hours"] for g in compared if g["job"] == s["name"])
    return {"key": "new", "label": RUN_LABEL["new"], "jobs": {"track_jobs": n, "longest_track_min": longest["elapsed_min"],
                                                               "stats_job": s["name"], "stats_nodes": s["nodes"], "stats_min": s["elapsed_min"]},
            "segments": segments, "compute_h": round(clock_compared, 3), "node_hours": round(sum(g["node_hours"] for g in compared), 3),
            "compute_h_all": round(clock, 3), "node_hours_all": round(sum(g["node_hours"] for g in segments), 3),
            "wait_min": [d.get("stats_wait_min")], "counts": campaign.get("counts", {})}


def collect(new_json, previous, tag, sacct_text=None):
    """
    The comparison JSON.

    Args:
        new_json: string
            JSON of collect_campaign_performance for the new workflow.
        previous: list of (key, [ledger paths])
            The runs of the previous workflow.
        tag: string
            Name of the data set and year (titles of the figures).
        sacct_text: string (default: None)
            Saved text of sacct for the previous workflow's jobs; None runs sacct.

    Returns:
        data: dictionary
            schema, tag, runs [...], ratios {previous key: {'compute': x, 'node_hours': y}}, sacct_text.
    """
    # Job ids of the previous workflow, from its ledgers, then sacct for them
    if sacct_text is None:
        ids = sorted({r["job_id"] for _, paths in previous for p in paths for r in read_jsonl(p) if r.get("job_id")})
        sacct_text = C.run_sacct(ids)
    sacct_jobs = C.parse_sacct(sacct_text)
    with open(new_json) as fh:
        campaign = json.load(fh)

    # The runs, then how many times faster and cheaper the new one is than each previous one
    runs = [previous_run(key, paths, sacct_jobs) for key, paths in previous] + [new_run(campaign)]
    new = runs[-1]
    ratios = {r["key"]: {"compute": round(r["compute_h"] / new["compute_h"], 2), "node_hours": round(r["node_hours"] / new["node_hours"], 2)}
              for r in runs[:-1]}
    return {"schema": SCHEMA, "tag": tag, "collected": datetime.now().astimezone().isoformat(timespec="seconds"),
            "runs": runs, "ratios": ratios, "sacct_text": sacct_text}


########################################################################################################################
# Figures
########################################################################################################################
def step_node_hours(run):
    """
    Node-hours of each compared step of a run (the setup and other job time under OTHER).

    Args:
        run: dictionary
            A run of the comparison JSON.

    Returns:
        cost: dictionary
            {step: node-hours}.
    """
    cost = {}
    # Sum the segments of each step (a step can have segments in several jobs: setup)
    for g in run["segments"]:
        if g["compared"]:
            cost[g["step"]] = cost.get(g["step"], 0.0) + g["node_hours"]
    return cost


def times(x):
    """
    A ratio as text: '12x', '3.4x'.

    Args:
        x: float

    Returns:
        text: string
    """
    return f"{x:.0f}x" if x >= 10 else f"{x:.1f}x"


def fig_compare_steps(data, outdir, name):
    """
    Figure 1: node-hours of each step in every run (dots on a log axis, one row per step) and the node-hours of the year (bars, linear axis).

    Args:
        data: dictionary
            The comparison JSON.
        outdir: string
            Output folder.
        name: string
            Slug of the file name.

    Returns:
        path: string
    """
    with plt.rc_context():
        return _fig_compare_steps(data, outdir, name)


def _fig_compare_steps(data, outdir, name):
    """
    Figure: the node-hours of each step, the previous workflow against the new one (one bar per run).

    Args:
        data: dictionary
            The collected runs of the comparison (runs, tag).
        outdir: string
            Output folder.
        name: string
            Name of the case in the file name, perf_tbpf_<name>_compare_*.

    Returns:
        The return value of make_performance_tbpf_figures.save (the files written).
    """
    runs = data["runs"]
    costs = {r["key"]: step_node_hours(r) for r in runs}
    steps = [s for s in COMPARED_STEPS + (OTHER,) if any(s in c for c in costs.values())]
    F.setup()
    fig = plt.figure(figsize=(12.0, 6.2))
    F.title(fig, f"{data['tag']}: node-hours of each step, previous workflow against the new one",
            "Same input, same tracking settings, same products (the dense final statistics); Perlmutter CPU nodes. "
            "Left: every step (log axis). Right: the year.")
    # Two panels with a wide gap: the factor column right of the left panel must not read as part of the right panel
    ax = fig.add_axes([0.13, 0.14, 0.50, 0.68])
    axt = fig.add_axes([0.80, 0.14, 0.18, 0.68])
    # A thin divider between the factor column and the right panel
    fig.add_artist(Line2D([0.725, 0.725], [0.10, 0.84], transform=fig.transFigure, color=F.GRID, linewidth=1.0))

    # Left panel: one row per step, a dot per run, a thin line from the cheapest to the dearest
    for i, step in enumerate(steps):
        vals = [(r["key"], costs[r["key"]].get(step)) for r in runs if costs[r["key"]].get(step)]
        if len(vals) > 1:
            ax.plot([min(v for _, v in vals), max(v for _, v in vals)], [i, i], color=F.GRID, linewidth=2.0, zorder=2)
        # Loop over the runs of this step: one dot each, with a surface ring
        for key, v in vals:
            ax.plot(v, i, marker="o", markersize=8.5, linestyle="none", color=RUN_COLOR[key], markeredgecolor=F.SURFACE, markeredgewidth=1.6, zorder=4)
        # Ratio to the new workflow for the best previous layout, at the right end of the row
        new_v = costs["new"].get(step)
        prev = [v for k, v in vals if k != "new"]
        if new_v and prev and step != OTHER:
            ax.text(1.01, i, times(min(prev) / new_v), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.5,
                    fontweight="semibold", color=F.INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([F.STEP_LABEL.get(s, s) if s != OTHER else "setup, stitch, idle" for s in steps])
    ax.invert_yaxis()
    ax.set_xlabel("node-hours of the step (log scale)")
    F.style(ax, grid="x")
    ax.text(1.01, -0.9, "new: N×\nfewer node-h", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.5, color=F.INK2)

    # Right panel: node-hours of the year per run, with the ratio to the new workflow
    for j, r in enumerate(runs):
        axt.bar(j, r["node_hours"], 0.62, color=RUN_COLOR[r["key"]], edgecolor=F.SURFACE, linewidth=1.2, zorder=3)
        # Value just above the bar, the ratio above the value: offsets in points, so they never overlap on a short bar
        axt.annotate(f"{r['node_hours']:.1f}", (j, r["node_hours"]), xytext=(0, 2), textcoords="offset points", ha="center",
                     va="bottom", fontsize=9.5, color=F.INK2)
        if r["key"] in data["ratios"]:
            axt.annotate(times(data["ratios"][r["key"]]["node_hours"]), (j, r["node_hours"]), xytext=(0, 16), textcoords="offset points",
                         ha="center", va="bottom", fontsize=13, fontweight="bold", color=F.INK)
    axt.set_xticks(range(len(runs)))
    # Tick labels on two lines ("previous,\none job", "new\nworkflow") so that neighbours do not touch
    axt.set_xticklabels([r["label"].replace(", ", ",\n") if ", " in r["label"] else r["label"].replace(" ", "\n", 1) for r in runs], fontsize=9)
    axt.set_ylim(0, max(r["node_hours"] for r in runs) * 1.25)
    axt.set_ylabel("node-hours of the year")
    F.style(axt, grid="y")

    # Legend of the runs, under the title
    handles = [Patch(facecolor=RUN_COLOR[r["key"]], label=f"{r['label']}") for r in runs]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.13, 0.885), ncol=len(runs), handlelength=1.2, fontsize=9.5)
    fig.text(0.012, 0.012, "The bold factor is the node-hours of a previous layout divided by those of the new workflow (left: the cheaper "
             "previous layout); the previous workflow writes the dense file inside its speed step.\nRain maps and trackpcp of the new "
             "workflow are not counted (no counterpart in the previous workflow).",
             ha="left", va="bottom", fontsize=8.5, color=F.INK2)
    return F.save(fig, outdir, f"perf_tbpf_{name}_compare_steps")


def fig_compare_clock(data, outdir, name):
    """
    Figure 2: the year in compute time: one row per run, its steps as segments on the clock, with its compute time and node-hours.

    Args:
        data: dictionary
            The comparison JSON.
        outdir: string
            Output folder.
        name: string
            Slug of the file name.

    Returns:
        path: string
    """
    with plt.rc_context():
        return _fig_compare_clock(data, outdir, name)


def _fig_compare_clock(data, outdir, name):
    """
    Figure: the year in compute time, one row per way to track it, its jobs one after the other (queue waits not counted).

    Args:
        data: dictionary
            The collected runs of the comparison (runs, tag).
        outdir: string
            Output folder.
        name: string
            Name of the case in the file name, perf_tbpf_<name>_compare_*.

    Returns:
        The return value of make_performance_tbpf_figures.save (the files written).
    """
    runs = data["runs"]
    F.setup()
    fig = plt.figure(figsize=(12.0, 4.8))
    F.title(fig, f"{data['tag']}: the year in compute time",
            "Each row is one way to track the year, its jobs one after the other (queue waits not counted); "
            "the 12 track jobs of the new workflow run side by side.")
    ax = fig.add_axes([0.15, 0.25, 0.62, 0.55])
    xmax = max(max(g["start_h"] + g["hours"] for g in r["segments"]) for r in runs)

    # Loop over the runs (rows) and their segments
    for i, r in enumerate(runs):
        for g in r["segments"]:
            hatch = None if g["compared"] else "///"
            F.bar(ax, i, g["start_h"], g["hours"], 0.62, F.STEP_COLOR.get(g["step"], F.STEP_COLOR["setup"]), hatch=hatch)
            # Name of the step inside its segment when it is wide enough to hold it
            label = F.STEP_LABEL.get(g["step"], g["step"])
            seg_in = g["hours"] / (xmax * 1.02) * 0.62 * fig.get_figwidth()     # width of the segment in inches
            if g["compared"] and seg_in > F.text_size_in(fig, label, fontsize=8)[0] + 0.1:
                ax.text(g["start_h"] + g["hours"] / 2, i, label, ha="center", va="center", fontsize=8,
                        color=F.text_color(F.STEP_COLOR.get(g["step"], F.STEP_COLOR["setup"])))
        # The total at the end of the row: compute time and node-hours (and the factor against the new workflow)
        end = max(g["start_h"] + g["hours"] for g in r["segments"])
        text = f"{r['compute_h']:.1f} h, {r['node_hours']:.1f} node-h"
        if r["key"] in data["ratios"]:
            q = data["ratios"][r["key"]]
            text += f"\n{times(q['compute'])} the time, {times(q['node_hours'])} the node-h"
        ax.text(end + xmax * 0.01, i, text, ha="left", va="center", fontsize=9.2, color=F.INK, fontweight="semibold" if r["key"] == "new" else "normal")
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([r["label"] for r in runs])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.02)
    ax.set_xlabel("compute time [h]")
    F.style(ax, grid="x")

    # Legend of the step colors, and the hatch of the steps without a counterpart
    used = [s for s in COMPARED_STEPS + (OTHER,) if any(g["step"] == s for r in runs for g in r["segments"])]
    handles = [Patch(facecolor=F.STEP_COLOR[s], label=F.STEP_LABEL.get(s, s) if s != OTHER else "setup, stitch, idle") for s in used]
    if any(not g["compared"] for r in runs for g in r["segments"]):
        handles.append(Patch(facecolor=F.SURFACE, edgecolor=F.INK2, hatch="///", label="rain maps, trackpcp (new only, not counted)"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.0), ncol=6, handlelength=1.2, fontsize=8.8, columnspacing=1.1)
    return F.save(fig, outdir, f"perf_tbpf_{name}_compare_clock")


########################################################################################################################
# Command line
########################################################################################################################
def main(argv=None):
    """
    The command line (see the module docstring).

    Args:
        argv: list of string (default: None = sys.argv[1:])

    Returns:
        status: int
    """
    parser = argparse.ArgumentParser(description="Compare the new Tb+PF workflow with the previous one and draw the two comparison figures.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("collect", help="the comparison JSON from the campaign JSON, the ledgers of the previous workflow and sacct")
    pc.add_argument("--new", required=True, help="JSON of collect_campaign_performance.py for the new workflow")
    pc.add_argument("--previous", action="append", required=True,
                    help="KEY=LEDGER[,LEDGER...]: a run of the previous workflow (one_job, split) and the ledgers of its jobs in order; repeat")
    pc.add_argument("--tag", required=True, help="data set and year, for the figure titles")
    pc.add_argument("-o", "--output", required=True, help="the JSON to write")
    pc.add_argument("--sacct-file", default=None, help="read sacct from this file instead of running it")
    pc.add_argument("--save-sacct", default=None, help="keep the text of sacct in this file")
    pf = sub.add_parser("figures", help="the two PNG files from the comparison JSON")
    pf.add_argument("--data", required=True, help="the comparison JSON")
    pf.add_argument("--outdir", default=".", help="output folder (default: .)")
    pf.add_argument("--name", required=True, help="slug of the file names, e.g. imerg_2020")
    args = parser.parse_args(argv)

    if args.cmd == "collect":
        # Runs of the previous workflow from KEY=paths
        previous = []
        for item in args.previous:
            key, _, paths = item.partition("=")
            previous.append((key, paths.split(",")))
        sacct_text = open(args.sacct_file).read() if args.sacct_file else None
        data = collect(args.new, previous, args.tag, sacct_text)
        if args.save_sacct:
            with open(args.save_sacct, "w") as fh:
                fh.write(data["sacct_text"])
        with open(args.output, "w") as fh:
            json.dump(data, fh, indent=1)
        for r in data["runs"]:
            print(f"{r['label']:24s} {r['compute_h']:7.2f} h  {r['node_hours']:8.2f} node-h")
        print(json.dumps(data["ratios"]))
    else:
        with open(args.data) as fh:
            data = json.load(fh)
        if data.get("schema") != SCHEMA:
            raise SystemExit(f"{args.data}: not a {SCHEMA} file")
        os.makedirs(args.outdir, exist_ok=True)
        print(fig_compare_steps(data, args.outdir, args.name))
        print(fig_compare_clock(data, args.outdir, args.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
