"""
Random selection of MCS of the Tb + radar MCS-IDC tracking for the lifecycle figures (plot_tbradar_mcs_lifecycle.py), from one or more runs.

Groups (an MCS is in at most one group, in this order):
    ideal       a complete lifecycle with every stage once: cloud only and unorganized at most once each, then genesis, mature and decay
                each in one stretch, in that order (no fall-back, no redeveloping)
    multiple    more than one mature segment (lifecycle_nmature >= 2)
    long        lifetime at or above the --long-percentile (default 90th) of the MCS lifetimes of all the runs
    short       lifetime at or below the --short-percentile (default 25th)

Writes a CSV with the columns run, config, track, mcs_number, group, lifetime_hr, complete, nmature, upscale_flag, stages (the sequence of
the stage stretches, e.g. 1-2-3-4-5) for plot_tbradar_mcs_lifecycle.py --selection.

Usage:
    python select_tbradar_mcs_lifecycle_tracks.py --configs /path/config_*.yml --ntracks 5 --out selection.csv

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from plot_tbradar_mcs_lifecycle import run_paths, run_settings


def stage_sequence(stage):
    """
    The stages of a track as a sequence of stretches, e.g. [1, 2, 3, 4, 5].

    Args:
        stage: int array [nhours]
            lifecycle_stage of every hour.

    Returns:
        sequence: list of int
    """
    stage = np.asarray(stage)
    return stage[np.r_[True, stage[1:] != stage[:-1]]].tolist() if len(stage) else []


def read_run(config):
    """
    The staged MCS of one run with their lifecycle summary.

    Args:
        config: string
            Config of the run.

    Returns:
        table: pandas DataFrame
            One row per staged MCS (track = 1-based track number).
    """
    paths = run_paths(config)
    tracks = pq.read_table(f"{paths['final']}/tracks.parquet").to_pandas()
    tracks["track"] = np.arange(1, len(tracks) + 1)
    mcs = tracks[(tracks["track_type"] == 1) & (tracks["lifecycle_evaluated"] == 1)].copy()
    # The stage sequence of every MCS (only the entries of the MCS are read)
    entries = pq.read_table(f"{paths['final']}/entries.parquet", columns=["track", "k", "lifecycle_stage"],
                            filters=[("track", "in", (mcs["track"] - 1).tolist())]).to_pandas().sort_values(["track", "k"])
    sequences = entries.groupby("track")["lifecycle_stage"].apply(lambda s: stage_sequence(s.to_numpy()))
    mcs["stages"] = [sequences.get(tr - 1, []) for tr in mcs["track"]]
    mcs["run"] = paths["name"].replace(" ", "/")
    mcs["config"] = config
    # track_duration is the number of time steps
    mcs["lifetime_hr"] = mcs["track_duration"].astype(float) * run_settings(paths["final"])["time_res"]
    return mcs


def is_ideal(sequence):
    """
    A complete lifecycle with every stage once: cloud only and unorganized at most once each, then genesis, mature and decay each in one
    stretch, in this order (no fall-back to unorganized, no redeveloping).

    Args:
        sequence: list of int
            From stage_sequence.

    Returns:
        bool
    """
    if 3 not in sequence:
        return False
    first = sequence.index(3)
    before = sequence[:first]
    return sequence[first:] == [3, 4, 5] and set(before) <= {1, 2} and len(before) == len(set(before))


def main():
    """Command line: read the runs, put the MCS into groups, draw a random sample of each group and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--configs", nargs="+", required=True, help="configs of the runs (glob patterns allowed)")
    parser.add_argument("--ntracks", type=int, default=5, help="MCS per group (default: 5)")
    parser.add_argument("--short-percentile", type=float, default=25, help="short-lived: lifetime at or below this percentile (default: 25)")
    parser.add_argument("--long-percentile", type=float, default=90, help="long-lived: lifetime at or above this percentile (default: 90)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default: 2026)")
    parser.add_argument("--out", required=True, help="CSV file")
    args = parser.parse_args()
    # Read every run
    configs = sorted({f for pattern in args.configs for f in glob.glob(pattern)})
    table = pd.concat([read_run(c) for c in configs], ignore_index=True)
    # The groups, in the order of the module docstring (an MCS is in the first group that it fits)
    short_max, long_min = np.percentile(table["lifetime_hr"], args.short_percentile), np.percentile(table["lifetime_hr"], args.long_percentile)
    rules = {"ideal": table["stages"].apply(is_ideal), "multiple": table["lifecycle_nmature"] >= 2,
             "long": table["lifetime_hr"] >= long_min, "short": table["lifetime_hr"] <= short_max}
    table["group"] = ""
    for name, rule in rules.items():
        table.loc[rule & (table["group"] == ""), "group"] = name
    print(f"{len(table)} staged MCS in {len(configs)} runs; short <= {short_max:g} h, long >= {long_min:g} h; "
          + ", ".join(f"{g}: {(table['group'] == g).sum()}" for g in rules))
    # The random sample of every group
    rng = np.random.default_rng(args.seed)
    picks = []
    for name in rules:
        members = table.index[table["group"] == name].to_numpy()
        picks += rng.choice(members, size=min(args.ntracks, len(members)), replace=False).tolist()
    out = table.loc[picks, ["run", "config", "track", "mcs_number", "group", "lifetime_hr", "lifecycle_complete_flag", "lifecycle_nmature",
                            "lifecycle_upscale_flag", "stages"]]
    out = out.rename(columns={"lifecycle_complete_flag": "complete", "lifecycle_nmature": "nmature", "lifecycle_upscale_flag": "upscale_flag"})
    out["stages"] = out["stages"].apply(lambda s: "-".join(map(str, s)))
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
