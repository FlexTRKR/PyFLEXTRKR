"""
Tests of Analysis/compare_workflow_performance.py: the comparison JSON from a synthetic campaign of the new workflow (tests/synthetic_campaign.py),
synthetic ledgers of the previous workflow (the lines that the timed copy of the public run script writes) and a synthetic sacct text; the totals,
the ratios, the steps that are not compared, the provenance; the two figures render with no text outside them. Needs matplotlib and PIL (skipped
without them).
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "Analysis"))
import compare_workflow_performance as W  # noqa: E402
import collect_campaign_performance as C  # noqa: E402
import make_performance_tbpf_figures as F  # noqa: E402

from synthetic_campaign import campaign_json  # noqa: E402

PT = timezone(timedelta(hours=-8))
# Steps (minutes) of a previous-workflow year, one job on 8 nodes
OLD_STEPS = [("idfeature", 120.0), ("tracksingle", 30.0), ("gettracks", 25.0), ("trackstats", 60.0), ("identifymcs", 40.0),
             ("matchpf", 90.0), ("robustmcs", 20.0), ("mapfeature", 200.0), ("speed", 60.0)]


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    """A text that sticks out of a figure is an error in these tests."""
    monkeypatch.setattr(F, "STRICT", True)


def previous_job(tmp_path, job_id, name, nodes, start, steps, setup_min=3.0, tail_min=0.5, outside=()):
    """
    Write the ledger of one synthetic job of the previous workflow and return its sacct lines.

    Args:
        tmp_path: pathlib.Path
            Folder of the ledger.
        job_id, name: string
            Slurm job id and name.
        nodes: int
            Nodes of the job.
        start: datetime
            Start of the job (aware).
        steps: list of (step, minutes)
            The steps in the order they ran.
        setup_min, tail_min: float (default: 3.0, 0.5)
            Minutes before the first step and after the last.
        outside: sequence of string (default: empty)
            Modules from outside the pinned code (the provenance line).

    Returns:
        ledger: string
            Path of the ledger.
        sacct: string
            The job line and the batch line of sacct --parsable2 (SACCT_FIELDS).
    """
    t = start + timedelta(minutes=setup_min)
    records = []
    # One step line per step, local times without an offset (as the timed run script writes them)
    for step, minutes in steps:
        end = t + timedelta(minutes=minutes)
        records.append({"kind": "step", "step": step, "start": t.replace(tzinfo=None).isoformat(timespec="seconds"),
                        "end": end.replace(tzinfo=None).isoformat(timespec="seconds"), "wall_s": minutes * 60, "job_id": job_id})
        t = end
    records.append({"kind": "provenance", "outside_modules_main": list(outside), "outside_modules_workers": {}})
    job_end = t + timedelta(minutes=tail_min)
    ledger = tmp_path / f"ledger_{name}.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in records))

    # sacct: the allocation and its batch step, submitted an hour before the start
    fmt = lambda x: x.strftime("%Y-%m-%dT%H:%M:%S%z")  # noqa: E731
    elapsed = str(int((job_end - start).total_seconds()))
    values = {"JobIDRaw": job_id, "JobName": name, "State": "COMPLETED", "ExitCode": "0:0", "Submit": fmt(start - timedelta(hours=1)),
              "Eligible": fmt(start), "Start": fmt(start), "End": fmt(job_end), "ElapsedRaw": elapsed, "TimelimitRaw": "1440",
              "NNodes": str(nodes), "NodeList": "nid", "WorkDir": "/x", "MaxRSS": "", "MaxRSSNode": "", "MaxRSSTask": "", "AveRSS": "", "TotalCPU": ""}
    batch = dict(values, JobIDRaw=f"{job_id}.batch", JobName="batch", NNodes="1", MaxRSS="204800M")
    lines = ["|".join(v[f] for f in C.SACCT_FIELDS) for v in (values, batch)]
    return str(ledger), "\n".join(lines) + "\n"


@pytest.fixture
def comparison(tmp_path):
    """The comparison of a synthetic new campaign with the two synthetic previous layouts."""
    new_json = tmp_path / "campaign.json"
    new_json.write_text(json.dumps(campaign_json()))
    t0 = datetime(2026, 12, 5, 15, 0, tzinfo=PT)
    a2, s_a2 = previous_job(tmp_path, "1001", "a2", 8, t0, OLD_STEPS)
    a1t, s_a1t = previous_job(tmp_path, "1002", "a1_track", 8, t0, OLD_STEPS[:2])
    a1s, s_a1s = previous_job(tmp_path, "1003", "a1_stats", 1, t0 + timedelta(hours=4), [(s, 3 * m) for s, m in OLD_STEPS[2:]])
    return W.collect(str(new_json), [("one_job", [a2]), ("split", [a1t, a1s])], "synthetic 2020", sacct_text=s_a2 + s_a1t + s_a1s)


def test_the_previous_runs_add_up_to_their_jobs(comparison):
    one, split = comparison["runs"][0], comparison["runs"][1]
    # one job: 3 min setup + the steps + 0.5 min, on 8 nodes
    minutes = 3.0 + sum(m for _, m in OLD_STEPS) + 0.5
    assert one["compute_h"] == pytest.approx(minutes / 60.0, abs=1e-3)
    assert one["node_hours"] == pytest.approx(8 * minutes / 60.0, abs=1e-2)
    assert sum(g["node_hours"] for g in one["segments"]) == pytest.approx(one["node_hours"], rel=1e-3)
    # split: the 8-node job of idfeature and tracksingle, then the one-node job; the queue between them is not counted
    m1, m2 = 3.5 + 150.0, 3.5 + 3 * sum(m for _, m in OLD_STEPS[2:])
    assert split["compute_h"] == pytest.approx((m1 + m2) / 60.0, abs=1e-3)
    assert split["node_hours"] == pytest.approx((8 * m1 + m2) / 60.0, abs=1e-2)
    assert [j["wait_min"] for j in split["jobs"]] == [60.0, 60.0]
    assert one["jobs"][0]["outside_modules"] == [] and one["jobs"][0]["max_rss_gib"] == pytest.approx(200.0)


def test_the_new_run_leaves_out_the_steps_without_a_counterpart(comparison):
    new = comparison["runs"][-1]
    derived = campaign_json()["derived"]
    stats = derived["stats_job"]
    # rain maps and trackpcp are drawn (compared = False) but in no total of the comparison
    assert {g["step"] for g in new["segments"] if not g["compared"]} == {"rainmap", "trackpcp"}
    post = (stats["steps_min"]["rainmap"] + stats["steps_min"]["trackpcp"]) / 60.0
    longest = max(t["elapsed_min"] for t in derived["track_jobs"]) / 60.0
    assert new["compute_h"] == pytest.approx(longest + stats["elapsed_min"] / 60.0 - post, abs=1e-3)
    assert new["compute_h_all"] - new["compute_h"] == pytest.approx(post, abs=1e-3)
    assert new["node_hours_all"] - new["node_hours"] == pytest.approx(post * stats["nodes"], abs=1e-3)
    # the node-hours of idfeature are those of all the months
    idf = sum(g["node_hours"] for g in new["segments"] if g["step"] == "idfeature")
    assert idf == pytest.approx(sum(t["steps_min"]["idfeature"] for t in derived["track_jobs"]) / 60.0, abs=1e-3)


def test_the_ratios_are_previous_over_new(comparison):
    new = comparison["runs"][-1]
    for run in comparison["runs"][:-1]:
        q = comparison["ratios"][run["key"]]
        assert q["compute"] == pytest.approx(run["compute_h"] / new["compute_h"], abs=0.01)
        assert q["node_hours"] == pytest.approx(run["node_hours"] / new["node_hours"], abs=0.01)


def test_modules_from_outside_the_pinned_code_are_reported(tmp_path):
    t0 = datetime(2026, 12, 5, 15, 0, tzinfo=PT)
    ledger, sacct = previous_job(tmp_path, "2001", "a2", 8, t0, OLD_STEPS, outside=["pyflextrkr.step_timing: /elsewhere/step_timing.py"])
    job = W.previous_job(ledger, C.parse_sacct(sacct))
    assert job["outside_modules"] == ["pyflextrkr.step_timing: /elsewhere/step_timing.py"]


def test_the_two_figures_render_without_text_outside(comparison, tmp_path):
    a = W.fig_compare_steps(comparison, str(tmp_path), "x")
    b = W.fig_compare_clock(comparison, str(tmp_path), "x")
    assert [os.path.basename(p) for p in (a, b)] == ["perf_tbpf_x_compare_steps.png", "perf_tbpf_x_compare_clock.png"]
    assert all(Image.open(p).mode == "RGB" and os.path.getsize(p) > 5000 for p in (a, b))


def test_the_command_line_collects_and_draws(comparison, tmp_path):
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(comparison))
    assert W.main(["figures", "--data", str(path), "--outdir", str(tmp_path / "figs"), "--name", "y"]) == 0
    assert sorted(os.listdir(tmp_path / "figs")) == ["perf_tbpf_y_compare_clock.png", "perf_tbpf_y_compare_steps.png"]
