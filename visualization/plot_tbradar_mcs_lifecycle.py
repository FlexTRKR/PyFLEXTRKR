"""
Lifecycle figure of single MCS of the Tb + radar MCS-IDC tracking (docs/tbradar_mcs_idc.md): one figure per MCS track.

Left: composite reflectivity snapshots at equal time steps over the swath of the track, inside the track's cloud mask (cloudtracknumber), the
convective radar features (SL3D convective updraft and convection) outlined, the alpha fading away from the largest convective area or
from the mature stage (--fade, see snapshot_alphas); a dot in the color of the lifecycle stage at the center of the cold cloud shield of each snapshot, its time, and an arrow from the first
to the last position. Right: the series of the track, shaded by lifecycle stage (lifecycle_stage of the final statistics, robust step):

    (b) stratiform area (left axis) and convective area (right axis): the staging inputs, summed over the PFs; dashed: the stratiform floor
        of the mature stage (the median, or the mean, of the track's positive stratiform areas)
    (c) convective size: the major axis of the largest convective core (the line of the staging; dotted: its threshold) and of the largest PF;
        the double arrow is the time from the first sample to the first mature stage
    (d) maximum 20 and 40 dBZ echo-top heights of the convection of the largest PF
    (e) cold cloud shield area: the track's own cloud and with the merging and splitting clouds that are folded into it

A strip at the bottom of each series panel marks the hours of the robust MCS status (pf_mcsstatus), dotted vertical lines the first genesis
(G), redeveloping (R) and mature (M) hour. White circles (merges) and x (splits) mark the large merge / split events: an hour where the rate of
change of the total cold cloud shield area is in the top 5 % of the track (increases and drops separately) and the area of the folded merging
(splitting) clouds rises by at least --ms-min-jump km^2. They are drawn on the stratiform line of (b) and the total area of (e).

The layout and the colors follow the radar_feature lifecycle figures of the CONUS tracking (conus_tracking docs/visualization/lifecycle.md).

Usage:
    python plot_tbradar_mcs_lifecycle.py --config config.yml --mcs 12 35 --outdir DIR
    python plot_tbradar_mcs_lifecycle.py --selection selection.csv --outdir DIR --workers 16

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
import yaml
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from pyflextrkr.visualization.trackstats import center_candidates, choose_center

# Lifecycle stages: names, light shading of the series panels, dots on the map (the colors of the CONUS lifecycle figures)
STAGE_NAMES = {1: "cloud only", 2: "unorganized", 3: "genesis", 4: "mature", 5: "decay", 6: "redeveloping"}
STAGE_COLORS = {1: "#e6e6e6", 2: "#cdeccb", 3: "#fff7a8", 4: "#ffd2c4", 5: "#cfe6f5", 6: "#e1d1f0"}
STAGE_DOT = {1: "#9e9e9e", 2: "#4caf50", 3: "#e6c200", 4: "#e8573c", 5: "#3b8fd1", 6: "#8e5ac8"}
# Reflectivity colors of the snapshots: levels every 5 dBZ from --dbz-min (default 10) to 70 dBZ
DBZ_MAX = 70.0
DBZ_STEP = 5.0
DBZ_CMAP = plt.get_cmap("gist_ncar")
# Snapshot fading (--fade): the alpha range and the width of the fall-off
FADE_MODES = ("peak", "mature", "plateau", "stage")
ALPHA_RANGE = {"peak": (0.35, 0.95), "mature": (0.08, 1.0), "plateau": (0.08, 1.0)}
PEAK_SIGMA = 0.3             # peak: Gaussian width, fraction of the lifetime
PLATEAU_SIGMA = 0.12         # plateau: Gaussian width outside the mature stage, fraction of the lifetime
STAGE_ALPHA = {1: 0.1, 2: 0.15, 3: 0.35, 4: 1.0, 5: 0.3, 6: 0.35}    # stage: alpha of each lifecycle stage


def dbz_norm(dbz_min):
    """
    The color levels of the reflectivity snapshots.

    Args:
        dbz_min: float
            The lowest level [dBZ]: echo below it is not drawn.

    Returns:
        norm: BoundaryNorm of the levels dbz_min, dbz_min + 5, ..., 70 dBZ
    """
    return BoundaryNorm(np.arange(dbz_min, DBZ_MAX + 0.1, DBZ_STEP), ncolors=DBZ_CMAP.N, clip=True)


def snapshot_alphas(t, idx, fade="peak"):
    """
    The alpha (opacity) of each reflectivity snapshot.

    Args:
        t: dictionary
            The track (read_track): uses hours, conv_area and stage.
        idx: array of int
            The time indices of the snapshots.
        fade: string (default: 'peak')
            peak     a Gaussian in time around the hour of the largest convective area, width PEAK_SIGMA x lifetime, alpha 0.35-0.95
            mature   a Gaussian around the middle of the mature stage (first to last mature hour), width half the mature length (at least
                     1 h), alpha 0.08-1
            plateau  alpha 1 in the mature stage (first to last mature hour); outside, a Gaussian fall-off from its nearest end, width
                     PLATEAU_SIGMA x lifetime, down to 0.08
            stage    a fixed alpha per lifecycle stage (STAGE_ALPHA): mature 1, genesis and redeveloping 0.35, decay 0.3, unorganized 0.15,
                     cloud only 0.1
            A track without a mature stage falls back to peak.

    Returns:
        alphas: array of float, one per snapshot
    """
    hours = t["hours"]
    hs = hours[idx]
    lifetime = max(hours[-1] - hours[0], 1.0)
    mature = hours[t["stage"] == 4]
    # No mature stage: fade around the largest convective area
    if fade == "peak" or mature.size == 0:
        lo, hi = ALPHA_RANGE["peak"]
        peak = hours[int(np.argmax(t["conv_area"]))]
        sigma = max(PEAK_SIGMA * lifetime, 1.0)
        return lo + (hi - lo) * np.exp(-0.5 * ((hs - peak) / sigma) ** 2)
    first, last = mature.min(), mature.max()
    # Gaussian around the middle of the mature stage
    if fade == "mature":
        lo, hi = ALPHA_RANGE["mature"]
        sigma = max(0.5 * (last - first), 1.0)
        return lo + (hi - lo) * np.exp(-0.5 * ((hs - 0.5 * (first + last)) / sigma) ** 2)
    # Full alpha in the mature stage, a Gaussian fall-off from its nearest end
    if fade == "plateau":
        lo, hi = ALPHA_RANGE["plateau"]
        dist = np.where(hs < first, first - hs, np.where(hs > last, hs - last, 0.0))
        sigma = max(PLATEAU_SIGMA * lifetime, 1.0)
        return lo + (hi - lo) * np.exp(-0.5 * (dist / sigma) ** 2)
    # A fixed alpha per stage
    return np.array([STAGE_ALPHA.get(int(st), 0.1) for st in t["stage"][idx]])
# Merge / split markers: percentile of the rates of change of the total area, white symbols with a black outline, size by area
MS_PERCENTILE = 95.0
MS_SIZE = (7.0, 18.0)                 # [pt] smallest and largest symbol
MS_AREA_RANGE = (5000.0, 100000.0)    # [km^2] fragment area of the smallest and the largest symbol
# Upscale growth bits (mcs_lifecycle.upscale_growth)
UPSCALE_BITS = ((1, "starts unorganized"), (2, "genesis"), (4, "mature"), (8, "mature >= 1 h after start"), (16, "redeveloping before mature"))
plt.rcParams.update({"font.size": 13})


def run_paths(config_file):
    """
    The paths of one tracking run from its config.

    Args:
        config_file: string
            Config of the MCS-IDC run (yaml).

    Returns:
        paths: dictionary
            final: folder of the final row tables; pixel_dir: folder of the pixel files; pixel_base: their file name prefix;
            name: '<source> <year>' from the root path (the last two folders), for the title.
    """
    with open(config_file) as f:
        config = yaml.safe_load(f)
    root, dates = config["root_path"].rstrip("/"), f"{config['startdate']}_{config['enddate']}"
    return {"final": f"{root}/{config['stats_path_name']}/{config['mcsfinal_filebase']}{dates}.rows",
            "pixel_dir": f"{root}/{config['pixel_path_name']}/{dates}/", "pixel_base": config["pixeltracking_filebase"],
            "name": " ".join(root.split("/")[-2:])}


def run_settings(final):
    """
    The settings of the lifecycle stages and the time step of a run, from the metadata of its final row tables.

    Args:
        final: string
            Folder of the final row tables (mcs_tracks_final_<dates>.rows).

    Returns:
        settings: dictionary
            line_thresh: shortest convective line [km]; sf_stat: 'median' or 'mean', the stratiform floor of the mature stage;
            time_res: time step [hours]. Tables without a value (older runs): 100 km, 'median', 1 hour.
    """
    with open(f"{final}/meta.json") as f:
        attrs = json.load(f)["global_attrs"]
    return {"line_thresh": float(attrs.get("mcs_lifecycle_line_thresh_km", 100.0)), "sf_stat": attrs.get("mcs_lifecycle_sf_stat", "median"),
            "time_res": float(attrs.get("time_resolution_hour", 1.0))}


def read_track(final, track, track_center="auto"):
    """
    The statistics of one track from the final row tables.

    Args:
        final: string
            Folder of the final row tables (mcs_tracks_final_<dates>.rows).
        track: int
            Track number (1-based: the pixel value of cloudtracknumber; the row of the tracks table is track - 1).
        track_center: string, optional
            Path of the track, see center_candidates in pyflextrkr/visualization/trackstats.py (default 'auto': the smooth trajectory of
            the cold cloud shield if the tables have it, else its smoothed center, else its mean center).

    Returns:
        t: dictionary
            The track variables, the entry columns as arrays over its hours (hours from the first), the summed PF areas and the
            areas of the folded merging and splitting clouds.
    """
    # The track row, its entries and its fragments (only the rows of this track are read)
    tracks = pq.read_table(f"{final}/tracks.parquet").to_pandas().iloc[track - 1]
    entries = pq.read_table(f"{final}/entries.parquet", filters=[("track", "=", track - 1)]).to_pandas().sort_values("k")
    frags = pq.read_table(f"{final}/fragments.parquet", filters=[("track", "=", track - 1)]).to_pandas()
    n = len(entries)
    t = {"track": track, "mcs_number": int(tracks["mcs_number"]), "track_type": int(tracks["track_type"]),
         "evaluated": int(tracks.get("lifecycle_evaluated", 0)) == 1, "upscale": int(tracks.get("lifecycle_upscale_flag", -9999)),
         "complete": int(tracks.get("lifecycle_complete_flag", -9999)), "nmature": int(tracks.get("lifecycle_nmature", -9999)),
         "t_genesis": float(tracks.get("lifecycle_time_to_genesis_hr", np.nan)),
         "t_mature": float(tracks.get("lifecycle_time_to_mature_hr", np.nan)),
         "t_redeveloping": float(tracks.get("lifecycle_time_to_redeveloping_hr", np.nan))}
    t["time"] = entries["base_time"].to_numpy(float)
    t["hours"] = (t["time"] - t["time"][0]) / 3600.0
    t["stage"] = entries["lifecycle_stage"].to_numpy() if "lifecycle_stage" in entries else np.zeros(n, int)
    t["mcs_status"] = entries["pf_mcsstatus"].to_numpy() == 1
    # The path: the trajectory, or the center of the cold cloud shield
    lon_name, lat_name = choose_center(entries, center_candidates(track_center, "ccs", ("meanlon", "meanlat")), final)
    t["lon"], t["lat"] = entries[lon_name].to_numpy(float), entries[lat_name].to_numpy(float)
    # The staging inputs (summed over the PFs, NaN as 0) and the other series
    pf_sum = lambda name: np.nansum(np.stack([entries[c].to_numpy(float) for c in entries if c.startswith(f"{name}__")], axis=1), axis=1)
    t["conv_area"], t["strat_area"] = pf_sum("pf_ccarea"), pf_sum("pf_sfarea")
    t["core_major"] = np.nan_to_num(entries["pf_coremajoraxis__0"].to_numpy(float))
    t["pf_major"] = entries["pf_majoraxis__0"].to_numpy(float)
    t["eth20"], t["eth40"] = entries["pf_ccmaxechotop20__0"].to_numpy(float), entries["pf_ccmaxechotop40__0"].to_numpy(float)
    t["ccs_area"] = entries["ccs_area"].to_numpy(float)
    # Areas of the folded merging (kind 0) and splitting (kind 1) clouds at every hour, summed over the slots
    for kind, name in ((0, "merge_area"), (1, "split_area")):
        sums = frags[frags["kind"] == kind].groupby("k")["ccs_area"].sum()
        t[name] = np.zeros(n)
        t[name][sums.index.to_numpy()] = sums.to_numpy()
    t["total_area"] = np.nan_to_num(t["ccs_area"]) + t["merge_area"] + t["split_area"]
    return t


def ms_events(total, merge_area, split_area, hours, min_jump, percentile=MS_PERCENTILE):
    """
    The large merge / split events of a track: an hour where the total area changes fast and a folded cloud joins.

    Args:
        total, merge_area, split_area: float arrays [nhours]
            Total cold cloud shield area (own + folded clouds) and the areas of the folded merging / splitting clouds [km^2].
        hours: float array [nhours]
            Time of every sample [hours].
        min_jump: float
            The merging (splitting) area must rise by at least this at the hour [km^2].
        percentile: float (default: MS_PERCENTILE)
            The rate of change of the total area must be at or above this percentile of the track's increases (or drops).

    Returns:
        events: dictionary {'merge': array, 'split': array}
            The rise of the folded area at the event hours [km^2], NaN at the other hours.
    """
    dt = np.diff(hours, prepend=hours[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(dt > 0, np.diff(total, prepend=total[0]) / dt, np.nan)
    # Candidates: the fastest increases and the fastest drops, each against its own percentile
    candidate = np.zeros(len(total), dtype=bool)
    for sign in (1.0, -1.0):
        r = sign * rate
        values = r[np.isfinite(r) & (r > 0)]
        if values.size:
            candidate |= np.isfinite(r) & (r >= np.percentile(values, percentile))
    # An event: a candidate hour where a folded cloud joins
    events = {}
    for kind, area in (("merge", merge_area), ("split", split_area)):
        jump = np.diff(area, prepend=area[0])
        events[kind] = np.where(candidate & (jump >= min_jump), jump, np.nan)
    return events


def time_edges(hours):
    """
    Edges between the samples (for the shading of the stages without gaps).

    Args:
        hours: float array [n]
            Times of the samples [hours].

    Returns:
        edges: float array [n + 1]
    """
    if len(hours) == 1:
        return np.array([hours[0] - 0.5, hours[0] + 0.5])
    mid = 0.5 * (hours[1:] + hours[:-1])
    return np.r_[hours[0] - (mid[0] - hours[0]), mid, hours[-1] + (hours[-1] - mid[-1])]


def shade_stages(ax, t, label=True):
    """
    Shade a series panel by lifecycle stage (and write the stage name in the wider stretches), with the strip of the robust MCS hours.

    Args:
        ax: matplotlib Axes
        t: dictionary
            The track (read_track).
        label: bool (default: True)
            Write the stage names.
    """
    e = time_edges(t["hours"])
    # Loop over the runs of one stage
    i = 0
    while i < len(t["stage"]) and t["evaluated"]:
        j = i
        while j + 1 < len(t["stage"]) and t["stage"][j + 1] == t["stage"][i]:
            j += 1
        code = int(t["stage"][i])
        if code in STAGE_COLORS:
            ax.axvspan(e[i], e[j + 1], color=STAGE_COLORS[code], zorder=0, linewidth=0)
            if label and (e[j + 1] - e[i]) > 0.1 * (e[-1] - e[0]):
                ax.text(0.5 * (e[i] + e[j + 1]), 0.07, STAGE_NAMES[code], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=11, color="0.25", zorder=3, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
        i = j + 1
    # Loop over the hours of the robust MCS status: the strip at the bottom
    for i in np.flatnonzero(t["mcs_status"]):
        ax.axvspan(e[i], e[i + 1], ymin=0, ymax=0.045, color="#d94fb4", alpha=0.6, zorder=1, linewidth=0)
    # The first genesis, redeveloping and mature hours
    for key, code, letter in (("t_genesis", 3, "G"), ("t_redeveloping", 6, "R"), ("t_mature", 4, "M")):
        if np.isfinite(t[key]):
            ax.axvline(t[key], color=STAGE_DOT[code], ls=":", lw=2.0, zorder=1.5)


def ms_markers(ax, hours, y, events):
    """
    Draw the merge (circle) and split (x) markers on a line, the size from the area of the joining clouds.

    Args:
        ax: matplotlib Axes
        hours, y: float arrays [nhours]
            Position of the line.
        events: dictionary
            From ms_events.
    """
    lo, hi = np.sqrt(MS_AREA_RANGE[0]), np.sqrt(MS_AREA_RANGE[1])
    # Loop over the two kinds of events
    for kind, marker, lw in (("merge", "o", 1.6), ("split", "x", 2.2)):
        hit = np.isfinite(events[kind])
        if not hit.any():
            continue
        frac = np.clip((np.sqrt(events[kind][hit]) - lo) / (hi - lo), 0, 1)
        size = (MS_SIZE[0] + frac * (MS_SIZE[1] - MS_SIZE[0])) ** 2
        if marker == "x":
            # (an x has no face: a black x under the white one is its outline)
            ax.scatter(hours[hit], y[hit], s=size, marker=marker, c="k", linewidths=lw + 2.0, zorder=7)
            ax.scatter(hours[hit], y[hit], s=size, marker=marker, c="white", linewidths=lw, zorder=8)
        else:
            ax.scatter(hours[hit], y[hit], s=size, marker=marker, facecolors="white", edgecolors="k", linewidths=lw, zorder=8)


def pixel_files(paths, times):
    """
    The pixel file of every hour of a track (None if there is none).

    Args:
        paths: dictionary
            From run_paths.
        times: float array [nhours]
            Times of the track [seconds since 1970-01-01].

    Returns:
        files: list of strings or None
    """
    files = []
    # Loop over the hours: the file of that time
    for t in times:
        stamp = datetime.fromtimestamp(round(t), tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        name = f"{paths['pixel_dir']}{paths['pixel_base']}{stamp}.nc"
        files.append(name if os.path.isfile(name) else None)
    return files


def draw_map(ax, t, files, nframes, margin, fade="peak", dbz_min=10.0):
    """
    The reflectivity snapshots of the track, its convective features, the stage dots and the path (panel a).

    Args:
        ax: cartopy GeoAxes
        t: dictionary
            The track (read_track).
        files: list
            Pixel file of every hour (pixel_files).
        nframes: int
            Number of snapshots.
        margin: float
            Margin around the swath [degrees].
        fade: string (default: 'peak')
            Fading of the snapshots (snapshot_alphas).
        dbz_min: float (default: 10)
            The lowest reflectivity drawn [dBZ].

    Returns:
        mesh: the last reflectivity QuadMesh (for the colorbar), or None
    """
    # The swath: the bounding box of the track's mask over all its hours
    lon = lat = None
    box = [np.inf, -np.inf, np.inf, -np.inf]
    for f in files:
        if f is None:
            continue
        with xr.open_dataset(f, mask_and_scale=False, decode_times=False) as ds:
            if lon is None:
                lon, lat = ds["longitude"].values, ds["latitude"].values
            mask = ds["cloudtracknumber"].values.squeeze() == t["track"]
        if mask.any():
            box = [min(box[0], lon[mask].min()), max(box[1], lon[mask].max()), min(box[2], lat[mask].min()), max(box[3], lat[mask].max())]
    if lon is None or not np.isfinite(box[0]):
        return None
    ax.set_extent([box[0] - margin, box[1] + margin, box[2] - margin, box[3] + margin], crs=ccrs.PlateCarree())
    # The rows and columns of the swath only (faster drawing)
    rows = np.flatnonzero((lat.max(axis=1) >= box[2] - margin) & (lat.min(axis=1) <= box[3] + margin))
    cols = np.flatnonzero((lon.max(axis=0) >= box[0] - margin) & (lon.min(axis=0) <= box[1] + margin))
    sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    # The snapshot hours (equal steps) and their alpha
    idx = np.unique(np.round(np.linspace(0, len(t["hours"]) - 1, max(min(nframes, len(t["hours"])), 1))).astype(int))
    alphas = snapshot_alphas(t, idx, fade)
    norm = dbz_norm(dbz_min)
    # Drawing order: the most opaque snapshots on top (ties: the later on top), so overlapping faded hours do not hide the emphasized ones
    layer = np.empty(len(idx))
    layer[np.lexsort((np.arange(len(idx)), alphas))] = np.arange(len(idx))
    mesh = None
    # Loop over the snapshots: reflectivity in the track's mask, the convective features outlined
    for j, i in enumerate(idx):
        if files[i] is None:
            continue
        with xr.open_dataset(files[i], mask_and_scale=False, decode_times=False) as ds:
            dbz = ds["reflectivity_comp"].values.squeeze()[sl].astype(float)
            mask = ds["cloudtracknumber"].values.squeeze()[sl] == t["track"]
            sl3d = ds["sl3d"].values.squeeze()[sl]
        show = mask & np.isfinite(dbz) & (dbz >= dbz_min)
        mesh = ax.pcolormesh(lon[sl], lat[sl], np.ma.masked_where(~show, dbz), cmap=DBZ_CMAP, norm=norm, alpha=float(alphas[j]),
                             transform=ccrs.PlateCarree(), zorder=2 + 0.01 * layer[j], shading="auto")
        conv = (mask & (sl3d >= 1) & (sl3d <= 2)).astype(float)
        if conv.any():
            ax.contour(lon[sl], lat[sl], conv, levels=[0.5], colors="k", linewidths=0.9, alpha=float(alphas[j]),
                       transform=ccrs.PlateCarree(), zorder=2 + 0.01 * layer[j] + 0.005)
    # Map lines
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.5, edgecolor="0.4", zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="0.3", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.7, edgecolor="0.3", zorder=3)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="0.6", alpha=0.6, linestyle="--", zorder=4)
    gl.top_labels = gl.right_labels = False
    # The path (arrow from the first to the last position) and the stage dots with the times
    ax.plot(t["lon"], t["lat"], color="k", lw=1.0, transform=ccrs.PlateCarree(), zorder=18)
    ax.annotate("", xy=(t["lon"][-1], t["lat"][-1]), xytext=(t["lon"][-2] if len(t["lon"]) > 1 else t["lon"][0],
                t["lat"][-2] if len(t["lat"]) > 1 else t["lat"][0]),
                xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), textcoords=ccrs.PlateCarree()._as_mpl_transform(ax), zorder=19,
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5, mutation_scale=22))
    ax.scatter([t["lon"][0]], [t["lat"][0]], s=110, c="k", zorder=21, transform=ccrs.PlateCarree())
    for i in idx:
        color = STAGE_DOT.get(int(t["stage"][i]), "#9e9e9e") if t["evaluated"] else "#9e9e9e"
        ax.scatter(t["lon"][i], t["lat"][i], s=90, c=color, edgecolor="k", linewidth=1.0, zorder=20, transform=ccrs.PlateCarree())
        label = datetime.fromtimestamp(round(t["time"][i]), tz=timezone.utc).strftime("%d/%H%MZ")
        ax.text(t["lon"][i], t["lat"][i], f"  {label}", fontsize=10, transform=ccrs.PlateCarree(), zorder=21, ha="left", va="bottom",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    return mesh


def upscale_text(t):
    """
    The lifecycle summary under the title: complete or not, mature segments, and the upscale growth bits.

    Args:
        t: dictionary
            The track (read_track).

    Returns:
        text: string
    """
    if not t["evaluated"]:
        return "Lifecycle not staged"
    bits = "  ".join(f"{name} {'Y' if t['upscale'] & bit else 'N'}" for bit, name in UPSCALE_BITS)
    upscale = "YES" if (t["upscale"] & 15) == 15 else "NO"
    complete = "complete" if t["complete"] == 1 else "incomplete"
    return f"Lifecycle {complete}, {t['nmature']} mature segment(s) | upscale growth {upscale}: {bits}"


def plot_track(paths, track, outdir, nframes=8, margin=1.0, ms_min_jump=10000.0, prefix="", fade="peak", dbz_min=10.0,
               track_center="auto"):
    """
    The lifecycle figure of one MCS track.

    Args:
        paths: dictionary
            From run_paths.
        track: int
            Track number (cloudtracknumber, 1-based row of the final tables).
        outdir: string
            Folder of the figure.
        nframes: int (default: 8)
            Number of reflectivity snapshots.
        margin: float (default: 1.0)
            Map margin around the swath [degrees].
        ms_min_jump: float (default: 10000)
            Smallest rise of the folded merging / splitting cloud area of a merge / split marker [km^2].
        prefix: string (default: '')
            Prefix of the file name.
        fade: string (default: 'peak')
            Fading of the snapshots (snapshot_alphas).
        dbz_min: float (default: 10)
            The lowest reflectivity drawn [dBZ].
        track_center: string (default: 'auto')
            Path of the track (read_track).

    Returns:
        figname: string
            The PNG file.
    """
    t = read_track(paths["final"], track, track_center)
    settings = run_settings(paths["final"])
    line_thresh = settings["line_thresh"]
    files = pixel_files(paths, t["time"])
    h = t["hours"]
    events = ms_events(t["total_area"], t["merge_area"], t["split_area"], h, ms_min_jump)
    # Layout: the map on the left, four series panels on the right
    fig = plt.figure(figsize=(22, 12.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.05], left=0.04, right=0.95, top=0.83, bottom=0.12, wspace=0.12, hspace=0.32)
    ax_map = fig.add_subplot(gs[:, 0], projection=ccrs.PlateCarree())
    mesh = draw_map(ax_map, t, files, nframes, margin, fade, dbz_min)
    ax_map.set_title("(a) Composite reflectivity (black outline: convective radar features)", loc="left", fontsize=14)
    if mesh is not None:
        cb = fig.colorbar(mesh, ax=ax_map, orientation="horizontal", shrink=0.8, pad=0.05, aspect=40)
        cb.set_label("Composite reflectivity (dBZ)")
        cb.solids.set_alpha(1)
    axes = [fig.add_subplot(gs[i, 1]) for i in range(4)]
    # (b) stratiform and convective areas, the stratiform floor of the mature stage
    ax = axes[0]
    shade_stages(ax, t)
    ax.plot(h, t["strat_area"] / 1e3, color="#2e7d32", lw=2.2, marker="o", ms=4, label="Stratiform area", zorder=5)
    positive = t["strat_area"][t["strat_area"] > 0]
    if positive.size:
        floor = (np.mean if settings["sf_stat"] == "mean" else np.median)(positive) / 1e3
        ax.axhline(floor, color="#2e7d32", ls="--", lw=1.4, zorder=4)
        ax.text(h[-1], floor, f"mature: strat >= {floor:.1f}", ha="right", va="bottom", color="#2e7d32", fontsize=11, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
    ms_markers(ax, h, t["strat_area"] / 1e3, events)
    ax.set_ylabel("Stratiform (x10$^3$ km$^2$)", color="#2e7d32")
    ax2 = ax.twinx()
    ax2.plot(h, t["conv_area"] / 1e3, color="#c62828", lw=2.2, marker="s", ms=4, label="Convective area")
    ax2.set_ylabel("Convective (x10$^3$ km$^2$)", color="#c62828")
    ax2.set_ylim(bottom=0)
    ax.set_ylim(bottom=0)
    # (raised above the labels of the first genesis, redeveloping and mature hours)
    ax.set_title("(b) Stratiform and convective area of the PFs", loc="left", fontsize=14, pad=34)
    # (c) convective size: the line of the staging, the time to mature
    ax = axes[1]
    shade_stages(ax, t)
    ax.plot(h, t["core_major"], color="#00897b", lw=2.2, marker="o", ms=4, label="Largest convective core major axis (staging line)", zorder=5)
    ax.plot(h, t["pf_major"], color="#1a237e", lw=1.6, ls="--", label="Largest PF major axis", zorder=5)
    ax.axhline(line_thresh, color="#00897b", ls=":", lw=1.6)
    top = 1.45 * max(np.nanmax(np.r_[t["core_major"], t["pf_major"], line_thresh]), 1.0)
    ax.set_ylim(0, top)
    ax.text(h[0], line_thresh, f"  line >= {line_thresh:g} km", va="bottom", color="#00897b", fontsize=11)
    if np.isfinite(t["t_mature"]) and t["t_mature"] > 0:
        color = "#2e7d32" if t["upscale"] & 8 else "#c62828"
        ax.annotate("", xy=(t["t_mature"], 0.9 * top), xytext=(0, 0.9 * top), arrowprops=dict(arrowstyle="<->", color=color, lw=2.0), zorder=6)
        ax.text(0, 0.92 * top, f" time to mature {t['t_mature']:.0f} h", color=color, fontsize=11, fontweight="bold", va="bottom")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.85).set_zorder(10)
    ax.set_ylabel("Major axis (km)")
    ax.set_title("(c) Convective size", loc="left", fontsize=14)
    # (d) echo tops
    ax = axes[2]
    shade_stages(ax, t)
    ax.plot(h, t["eth20"], color="#6a1b9a", lw=2.0, marker="o", ms=4, label="20 dBZ", zorder=5)
    ax.plot(h, t["eth40"], color="#ef6c00", lw=2.0, marker="s", ms=4, label="40 dBZ", zorder=5)
    ax.set_ylim(0, 1.3 * max(np.nanmax(np.r_[t["eth20"], 10.0]), 1.0))
    ax.legend(loc="upper right", fontsize=10, framealpha=0.85, ncol=2).set_zorder(10)
    ax.set_ylabel("Echo-top height (km)")
    ax.set_title("(d) Maximum echo-top height of the convection", loc="left", fontsize=14)
    # (e) cold cloud shield, own and with the folded clouds
    ax = axes[3]
    shade_stages(ax, t)
    ax.plot(h, t["total_area"] / 1e3, color="k", lw=2.2, marker="o", ms=4, label="With folded merging / splitting clouds", zorder=5)
    ax.plot(h, t["ccs_area"] / 1e3, color="0.45", lw=1.6, ls="--", label="Own cloud", zorder=5)
    ms_markers(ax, h, t["total_area"] / 1e3, events)
    ax.set_ylim(0, 1.3 * max(np.nanmax(t["total_area"]) / 1e3, 1.0))
    ax.legend(loc="upper right", fontsize=10, framealpha=0.85).set_zorder(10)
    ax.set_ylabel("Area (x10$^3$ km$^2$)")
    ax.set_xlabel("Hours since the start of the track")
    ax.set_title("(e) Cold cloud shield area", loc="left", fontsize=14)
    # Common time axis and the first genesis / redeveloping / mature labels above (b)
    for ax in axes:
        ax.set_xlim(time_edges(h)[0], time_edges(h)[-1])
    events_hours = sorted((t[key], code, letter) for key, code, letter in (("t_genesis", 3, "G"), ("t_redeveloping", 6, "R"), ("t_mature", 4, "M"))
                          if np.isfinite(t[key]))
    last, level = -np.inf, 0
    # Loop over the events in time order: a label close to the previous one goes one row higher
    for x, code, letter in events_hours:
        level = 1 - level if x - last < 0.08 * max(h[-1] - h[0], 1.0) else 0
        axes[0].text(x, 1.02 + 0.13 * level, f"{letter} {x:.0f} h", transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                     color=STAGE_DOT[code], fontsize=11, fontweight="bold")
        last = x
    # Title, lifecycle summary and the legend of the stages and markers
    start, end = (datetime.fromtimestamp(round(x), tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for x in (t["time"][0], t["time"][-1]))
    fig.suptitle(f"$\\bf{{MCS\\ {t['mcs_number']}}}$ (track {track}), {paths['name']}: {start} to {end} UTC, {len(h)} h", fontsize=18, y=0.975)
    fig.text(0.5, 0.925, upscale_text(t), ha="center", fontsize=13)
    handles = [Patch(color=STAGE_COLORS[c], label=STAGE_NAMES[c]) for c in STAGE_COLORS]
    handles += [Patch(color="#d94fb4", alpha=0.6, label="robust MCS hours"),
                Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="k", markersize=11, label="merge"),
                Line2D([], [], marker="x", ls="", color="k", markersize=11, markeredgewidth=2, label="split")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.01))
    os.makedirs(outdir, exist_ok=True)
    figname = f"{outdir}/{prefix}mcs{t['mcs_number']}_track{track}_lifecycle.png"
    fig.savefig(figname, dpi=90)
    plt.close(fig)
    return figname


def plot_one(job):
    """
    Worker of the process pool: plot_track of one row of the selection.

    Args:
        job: tuple
            (config file, track, outdir, nframes, margin, ms_min_jump, prefix, fade, dbz_min, track_center).

    Returns:
        figname: string, or an error text
    """
    config, track, outdir, nframes, margin, ms_min_jump, prefix, fade, dbz_min, track_center = job
    try:
        return plot_track(run_paths(config), int(track), outdir, nframes, margin, ms_min_jump, prefix, fade, dbz_min, track_center)
    except Exception as err:      # one failed track must not stop the others: report it
        return f"FAILED {config} track {track}: {err!r}"


def main():
    """Command line: the tracks of one run (--config, --mcs or --tracks) or of a selection CSV (--selection), optionally in parallel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config of one run")
    parser.add_argument("--mcs", type=int, nargs="+", help="MCS numbers (mcs_number) of that run")
    parser.add_argument("--tracks", type=int, nargs="+", help="track numbers (cloudtracknumber) of that run")
    parser.add_argument("--selection", help="CSV with the columns config, track, group (select_tbradar_mcs_lifecycle_tracks.py)")
    parser.add_argument("--outdir", required=True, help="folder of the figures (with --selection: a sub-folder per group)")
    parser.add_argument("--nframes", type=int, default=8, help="reflectivity snapshots (default: 8)")
    parser.add_argument("--margin", type=float, default=1.0, help="map margin [degrees] (default: 1)")
    parser.add_argument("--ms-min-jump", type=float, default=10000.0,
                        help="smallest rise of the folded cloud area of a merge / split marker [km^2] (default: 10000)")
    parser.add_argument("--fade", choices=FADE_MODES, default="peak",
                        help="snapshot fading: around the largest convective area (peak, default) or the mature stage (mature, plateau, stage)")
    parser.add_argument("--dbz-min", type=float, default=10.0, help="lowest reflectivity drawn [dBZ] (default: 10)")
    parser.add_argument("--track_center", default="auto",
                        help="path of the track: auto (default): the smooth trajectory of the cloud shield if the tables have it, else its smoothed "
                             "center, else its mean center; or ccs, pf, smooth, mean")
    parser.add_argument("--workers", type=int, default=1, help="processes (default: 1)")
    args = parser.parse_args()
    # The jobs: one per track
    jobs = []
    if args.selection:
        sel = pd.read_csv(args.selection)
        jobs = [(r.config, int(r.track), f"{args.outdir}/{r.group}", args.nframes, args.margin, args.ms_min_jump,
                 f"{r.run.replace('/', '_')}_", args.fade, args.dbz_min, args.track_center) for r in sel.itertuples()]
    else:
        tracks = list(args.tracks or [])
        if args.mcs:
            # MCS number -> track number (the row of the tracks table + 1)
            numbers = pq.read_table(f"{run_paths(args.config)['final']}/tracks.parquet", columns=["mcs_number"]).to_pandas()["mcs_number"]
            tracks += [int(np.flatnonzero(numbers.to_numpy() == m)[0]) + 1 for m in args.mcs]
        jobs = [(args.config, tr, args.outdir, args.nframes, args.margin, args.ms_min_jump, "", args.fade, args.dbz_min, args.track_center) for tr in tracks]
    # Loop over the tracks (in parallel with --workers)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(plot_one, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
