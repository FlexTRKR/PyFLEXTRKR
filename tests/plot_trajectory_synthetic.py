#!/usr/bin/env python
"""
Figure of docs/trajectory.md: the speed and trajectory steps on a synthetic MCS (tests/trajectory_synthetic.py).

The script writes the synthetic files, runs the two steps on them as a tracking run does (motion_steps), prints how far the centers of the masks and
the trajectories are from the known path, and draws one panel for the cloud shield and one for the rain.

  python tests/plot_trajectory_synthetic.py --outdir /path/to/output [--seed 3]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyflextrkr.motion_steps import motion_steps
from trajectory_synthetic import DATES, EVENTS_CLOUD, EVENTS_PF, KM, NTIMES, make_fields, true_paths, write_case

RED, GREEN, GRAY, INK = "#d7191c", "#1a8a3a", "#7a7a7a", "#222222"
# Hours whose masks are drawn
HOURS_CLOUD, HOURS_PF = (1, 8, 13, 17, 21), (1, 6, 11, 17, 21)
# Where the text of an hour is: longitude, latitude, horizontal and vertical alignment (chosen for the default seed; other seeds: above the mask)
TEXT_CLOUD = {1: (-102.0, 37.05, "center", "bottom"), 8: (-98.3, 40.65, "center", "bottom"), 13: (-96.1, 35.75, "center", "top"),
              17: (-85.7, 39.55, "right", "bottom"), 21: (-87.9, 36.9, "left", "center")}
TEXT_PF = {1: (-100.75, 37.15, "right", "bottom"), 6: (-98.5, 37.9, "center", "bottom"), 11: (-95.7, 35.25, "center", "top"),
           14: (-93.0, 37.5, "center", "bottom"), 17: (-85.7, 38.15, "right", "bottom"), 21: (-88.85, 36.1, "left", "center")}
FONT = 20                                   # size of all the text except the titles


def distance(lon, lat, path):
    """
    Distance from a known path at the same time [km].

    Args:
        lon, lat: np.array, shape [NTIMES]
        path: np.array, shape [NTIMES, 2]

    Returns:
        distance: np.array, shape [NTIMES]
    """
    return np.hypot((lon - path[:, 0]) * KM * np.cos(np.radians(path[:, 1])), (lat - path[:, 1]) * KM)


def panel(ax, lon, lat, masks, hours, events, places, center, track, other, color, labels):
    """
    One mask type: masks at some hours, centers of the masks, trajectories.

    Args:
        ax: matplotlib Axes
        lon, lat: np.array, shape [y, x]
        masks: np.array(bool), shape [NTIMES, y, x]
        hours: sequence of int
            Hours whose mask is drawn.
        events: dictionary
            {hour: text}, written at the mask of that hour.
        places: dictionary
            {hour: (longitude, latitude, horizontal, vertical alignment)} of the texts; without the hour: above the mask.
        center, track: tuple of np.array
            Longitude and latitude of the mask centers, and of the trajectory of this mask.
        other: tuple (longitude, latitude, color)
            Trajectory of the other mask, thin.
        color: string
            Color of the trajectory of this mask.
        labels: tuple of strings
            Legend text of the centers, the trajectory, the other trajectory.

    Returns:
        outside: np.array(bool), shape [NTIMES]
            True where the trajectory is outside of the mask of its time.
    """
    halo = [pe.withStroke(linewidth=9, foreground="w")]
    text = dict(color=INK, fontsize=FONT, zorder=9, linespacing=1.1)
    # Masks: filled, from light (early) to dark (late), in blue and purple, which differ from the red, green and gray lines
    for h, fill in zip(hours, plt.get_cmap("BuPu")(np.linspace(0.3, 1, len(hours)))):
        ax.contourf(lon, lat, masks[h].astype(float), [0.5, 1.5], colors=[fill], alpha=0.5, zorder=2)
        # The hour, and what is wrong with the mask
        y, x = np.where(masks[h])
        px, py, ha, va = places.get(h, (lon[y[np.argmax(y)], x[np.argmax(y)]], lat[y.max(), 0] + 0.15, "center", "bottom"))
        ax.text(px, py, f"{h} h" + (f": {events[h]}" if h in events else ""), ha=ha, va=va, **text)
    # Hours without a mask: a line to the trajectory, which bridges them
    for h in np.where(~masks.any(axis=(1, 2)))[0]:
        px, py, ha, va = places.get(h, (track[0][h], track[1][h] + 1.0, "center", "bottom"))
        ax.text(px, py, f"{h} h: {events[h]}", ha=ha, va=va, **text)
        ax.plot([track[0][h]] * 2, [track[1][h] + 0.12, py - 0.02], "-", c=INK, lw=1.5, zorder=4)
    ax.plot(*other[:2], "-", c=other[2], lw=1.4, zorder=4, label=labels[2], path_effects=[pe.withStroke(linewidth=2.8, foreground="w")])
    ax.plot(*center, "-o", c=GRAY, lw=2.8, ms=11, mec="w", mew=1.2, zorder=5, label=labels[0])
    ax.plot(*track, "-", c=color, lw=5.6, zorder=6, path_effects=halo, label=labels[1])
    ax.plot(*track, "o", c=color, ms=9, mec="w", mew=1.2, zorder=7)
    # The same hour of both lines: a thin dotted line between them at the hours of the masks
    for h in hours:
        ax.plot([center[0][h], track[0][h]], [center[1][h], track[1][h]], ":", c=INK, lw=2.0, zorder=6)
    # Trajectory points outside of the mask of their time
    j, i = (np.round((v - g[0, 0]) / (g[1, 1] - g[0, 0])) for v, g in ((np.nan_to_num(track[1]), lat), (np.nan_to_num(track[0]), lon)))
    inside = np.array([masks[t][int(j[t]), int(i[t])] if np.isfinite(track[0][t]) else True for t in range(NTIMES)])
    outside = ~inside & masks.any(axis=(1, 2))
    if outside.any():
        ax.plot(track[0][outside], track[1][outside], "o", mfc="none", mec=INK, ms=22, mew=2.8, zorder=8, label="trajectory outside the mask")
    ax.set_aspect(1 / np.cos(np.radians(37)))
    ax.set_ylabel("Latitude [degrees]", fontsize=FONT)
    ax.tick_params(labelsize=FONT)
    ax.grid(lw=0.4, color="0.88")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return outside


def main():
    """Make the data, run the steps, print the distances, draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", required=True, help="Folder of the synthetic files and of the figure")
    parser.add_argument("--seed", type=int, default=3, help="Seed of the irregular edges (default: 3)")
    args = parser.parse_args()
    config = write_case(args.outdir, args.seed)
    motion_steps(config)
    with Dataset(f"{config['stats_outpath']}mcs_tracks_final_{DATES[0]}_{DATES[1]}.nc") as ds:
        v = {n: np.ma.filled(ds[n][0].astype(float), np.nan) for n in ds.variables if ds[n].ndim == 2}
    lon, lat, cloud, rain, _, _ = make_fields(args.seed)
    turn = lambda x, y: np.nanmean(np.hypot(np.diff(x, 2) * KM * 0.8, np.diff(y, 2) * KM))
    # Panels with the same scale: the heights are the ranges of latitude
    south, north, west, east = (33.2, 32.6), (41.5, 39.0), -103.2, -85.6
    heights = [n - s for s, n in zip(south, north)]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 15.2), sharex=True, layout="constrained", height_ratios=heights)
    for ax, s, n in zip(axes, south, north):
        ax.set(xlim=(west, east), ylim=(s, n))
    # Loop over the two masks: numbers for the text, then the panel
    for ax, name, masks, path, hours, events, places, color, title in (
            (axes[0], "ccs", cloud, true_paths()[0], HOURS_CLOUD, EVENTS_CLOUD, TEXT_CLOUD, RED, "(a) Cold cloud shield"),
            (axes[1], "pf", rain, true_paths()[1], HOURS_PF, EVENTS_PF, TEXT_PF, GREEN, "(b) Rain (PF)")):
        center, track = [(v[f"{name}_lon_{k}"], v[f"{name}_lat_{k}"]) for k in ("mask", "track")]
        other = "pf" if name == "ccs" else "ccs"
        outside = panel(ax, lon, lat, masks, hours, events, places if args.seed == 3 else {}, center, track, (v[f"{other}_lon_track"], v[f"{other}_lat_track"], GREEN if name == "ccs" else RED), color,
                        ("center of the mask", f"{'cloud' if name == 'ccs' else 'rain'} trajectory", f"{'rain' if name == 'ccs' else 'cloud'} trajectory"))
        d = [distance(*p, path) for p in (center, track)]
        print(f"{name}: distance from the known path, mean (largest) [km]: mask center {np.nanmean(d[0]):.0f} ({np.nanmax(d[0]):.0f}), trajectory {np.nanmean(d[1]):.0f} "
              f"({np.nanmax(d[1]):.0f}); mean change of the hourly step [km]: {turn(*center):.0f}, {turn(*track):.1f}; outside of the mask at hours {np.where(outside)[0].tolist()}")
        ax.set_title(title, loc="left", fontsize=1.3 * FONT, weight="bold")
        ax.legend(loc="lower right", frameon=True, framealpha=1, facecolor="white", edgecolor=INK, fancybox=False, fontsize=FONT).set_zorder(20)
    axes[1].set_xlabel("Longitude [degrees]", fontsize=FONT)
    fig.suptitle("Synthetic MCS: centers of the masks\nand smooth trajectories", fontsize=1.4 * FONT, weight="bold")
    out = os.path.join(args.outdir, "trajectory_synthetic.png")
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
