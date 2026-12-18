"""
Rows-mode link_mergesplit_tracks (config stats_format: rows).

Links short merge and split tracks to main tracks (generic features such as Z500/PSI/composite reflectivity, and cold pools),
reading trackstats_sparse_<dates>.nc as flat arrays and writing the row tables of pyflextrkr.rowstats (a Parquet folder) instead
of dense [ntracks_main, max_trackduration, nmaxlinks] netCDF arrays.

For high-resolution or long runs with many tracks and large nmaxlinks (e.g. cold pool tracking with nmaxlinks=50), the dense
step allocates six 3-D arrays of shape (ntracks_main, max_trackduration, nmaxlinks) in memory. Here memory scales only with the
number of actual (track, time) entries and attached merge/split fragments, and all fragments are matched in a single pass.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import logging
import os
import shutil
import sys
import time

import numpy as np

from pyflextrkr.identifymcs_rows import dense_width
from pyflextrkr.identifymcs_tb_rows import tb_fragment_links
from pyflextrkr.rowstats import FRAGMENT_KINDS, TableBuilder, gather_index, load_sparse_entries, write_rows

DROP_VARS = {
    "merge_tracknumbers", "split_tracknumbers",
    "start_split_tracknumber", "start_split_timeindex",
    "end_merge_tracknumber", "end_merge_timeindex",
}


def attach_generic_fragments_flat(fragments, roots, new_index_of, kind, offsets, basetime, cloudnumber, area, nmaxmerge):
    """
    Attach short merge (kind=0) or split (kind=1) fragments to their main track at every matching time point.

    Args:
        fragments: int array [nfragments]
            0-based track indices of the fragments, ascending (preserves slot order of link_mergesplit_tracks).
        roots: int array [nfragments]
            0-based track index of the main track each fragment links to.
        new_index_of: int array [ntracks_all]
            Position of every track in the kept main-track list (-1 if not kept).
        kind: int
            0 for merge, 1 for split (index in FRAGMENT_KINDS).
        offsets: int array [ntracks_all + 1]
            Start of every track in the flat arrays.
        basetime, cloudnumber, area: arrays [nentries]
            Flat columns of the sparse trackstats file.
        nmaxmerge: int
            Maximum number of slots per (track, time, kind).

    Returns:
        columns: dict of numpy arrays {'track', 'k', 'kind', 'slot', 'cloudnumber', 'area'}
        n_truncated: int
            Number of fragment attachments dropped because all nmaxmerge slots were full.
    """
    rows = {c: [] for c in ("track", "k", "slot", "cloudnumber", "area")}
    slots_used = {}
    n_truncated = 0

    for frag, root in zip(fragments, roots):
        f, r = int(frag), int(root)
        a, b = int(offsets[f]), int(offsets[f + 1])
        ra, rb = int(offsets[r]), int(offsets[r + 1])
        frag_bt = basetime[a:b]
        root_bt = basetime[ra:rb]
        has_time = np.flatnonzero(frag_bt != 0)
        if len(has_time) == 0 or len(root_bt) == 0:
            continue
        same_time = frag_bt[has_time][:, None] == root_bt[None, :]
        found = same_time.any(axis=1)
        root_time = same_time.argmax(axis=1)
        new_idx = int(new_index_of[r])
        for j in np.flatnonzero(found):
            cn = cloudnumber[a + has_time[j]]
            if not cn > 0:
                continue
            tt = int(root_time[j])
            slot = slots_used.get((new_idx, tt), 0)
            if slot >= nmaxmerge:
                n_truncated += 1
                continue
            slots_used[(new_idx, tt)] = slot + 1
            rows["track"].append(new_idx)
            rows["k"].append(tt)
            rows["slot"].append(slot)
            rows["cloudnumber"].append(cn)
            rows["area"].append(area[a + has_time[j]])

    dtypes = {
        "track": np.int32, "k": np.int32, "slot": np.int16,
        "cloudnumber": np.int32, "area": np.float32,
    }
    columns = {c: np.array(rows[c], dtype=dtypes[c]) for c in rows}
    columns["kind"] = np.full(len(columns["track"]), kind, dtype=np.int8)
    return columns, n_truncated


def link_mergesplit_tracks_rows(config):
    """
    Link small merge or split tracks to main tracks: link_mergesplit_tracks.link_mergesplit_tracks with row tables as output.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        statistics_outfolder: string
            Output row-table folder name: f"{stats_path}{finalstats_filebase}{startdate}_{enddate}.rows".
    """
    logger = logging.getLogger(__name__)
    logger.info("Identifying main tracks based on track statistics (row tables)")

    finalstats_filebase = config["finalstats_filebase"]
    trackstats_sparse_filebase = config["trackstats_sparse_filebase"]
    stats_path = config["stats_outpath"]
    startdate = config["startdate"]
    enddate = config["enddate"]
    time_resolution = config["datatimeresolution"]
    duration_range = config["duration_range"]
    maintrack_area_thresh = config["maintrack_area_thresh"]
    maintrack_lifetime_thresh = config["maintrack_lifetime_thresh"]
    split_duration = config["split_duration"]
    merge_duration = config["merge_duration"]
    nmaxmerge = int(config["nmaxlinks"])
    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    fillval = config["fillval"]
    fillval_f = np.nan
    max_trackduration = int(max(duration_range))
    round_base = config.get("duration_range_round_base", 10)

    statistics_file = f"{stats_path}{trackstats_sparse_filebase}{startdate}_{enddate}.nc"
    statistics_outfolder = f"{stats_path}{finalstats_filebase}{startdate}_{enddate}.rows"
    logger.debug(statistics_file)

    ##########################################################################
    # Load sparse statistics file as flat entries
    ##########################################################################
    ds_1d, flat, sparse_attrs, offsets, longest = load_sparse_entries(statistics_file, tracks_dimname, times_dimname)
    width = dense_width(longest, max_trackduration, round_base)
    ntracks_all = ds_1d.sizes[tracks_dimname]
    logger.info(f"Number of tracks to process: {ntracks_all}")
    if ntracks_all == 0:
        logger.critical("WARNING: No tracks found in trackstats file.")
        logger.critical("Tracking will now exit.")
        sys.exit(1)

    track_duration = ds_1d["track_duration"].values
    end_merge_tracknumber = ds_1d["end_merge_tracknumber"].values
    start_split_tracknumber = ds_1d["start_split_tracknumber"].values
    basetime = flat["base_time"]
    cloudnumber = flat["cloudnumber"]
    area = flat["area"]

    # Convert track duration to physical time unit
    trackstat_lifetime = np.multiply(track_duration, time_resolution)

    ##########################################################################
    # Identify main tracks (using simple lifetime & max area thresholds)
    ##########################################################################
    trackstat_maxarea = np.zeros(ntracks_all, dtype=area.dtype)
    nonempty = track_duration > 0
    if nonempty.any():
        trackstat_maxarea[nonempty] = np.maximum.reduceat(np.nan_to_num(area, nan=-np.inf), offsets[:-1][nonempty])

    maintrack_idx = np.flatnonzero(
        (trackstat_lifetime >= maintrack_lifetime_thresh) &
        (trackstat_maxarea >= maintrack_area_thresh)
    )
    if len(maintrack_idx) == 0:
        logger.critical("WARNING: No main track identified.")
        logger.critical("Tracking will now exit.")
        sys.exit(1)

    ntracks_main = len(maintrack_idx)
    logger.info(f"Number of main track defined: {ntracks_main}")

    ##########################################################################
    # Find small merge or split tracks and attach them to main tracks
    ##########################################################################
    is_main = np.zeros(ntracks_all, dtype=bool)
    is_main[maintrack_idx] = True
    new_index_of = np.full(ntracks_all, -1, dtype=np.int64)
    new_index_of[maintrack_idx] = np.arange(ntracks_main)

    merge_frags, merge_roots = tb_fragment_links(end_merge_tracknumber, trackstat_lifetime, merge_duration, is_main)
    split_frags, split_roots = tb_fragment_links(start_split_tracknumber, trackstat_lifetime, split_duration, is_main)

    merge_cols, n_trunc_m = attach_generic_fragments_flat(
        merge_frags, merge_roots, new_index_of, FRAGMENT_KINDS.index("merge"),
        offsets, basetime, cloudnumber, area, nmaxmerge,
    )
    split_cols, n_trunc_s = attach_generic_fragments_flat(
        split_frags, split_roots, new_index_of, FRAGMENT_KINDS.index("split"),
        offsets, basetime, cloudnumber, area, nmaxmerge,
    )
    if n_trunc_m > 0:
        logger.warning(f"WARNING: {n_trunc_m} merge cloud attachment(s) exceeded nmaxmerge ({nmaxmerge}) and were truncated. "
                       f"Increase nmaxlinks to avoid this WARNING.")
    if n_trunc_s > 0:
        logger.warning(f"WARNING: {n_trunc_s} split cloud attachment(s) exceeded nmaxmerge ({nmaxmerge}) and were truncated. "
                       f"Increase nmaxlinks to avoid this WARNING.")

    frag_columns = {c: np.concatenate([merge_cols[c], split_cols[c]]) for c in merge_cols}

    ##########################################################################
    # Assemble row tables matching link_mergesplit_tracks dense output
    ##########################################################################
    global_attrs = dict(ds_1d.attrs)
    global_attrs.update({
        "Title": "Statistics of each track with merge/split linked",
        "Created_on": time.ctime(time.time()),
        "maintrack_area_thresh": maintrack_area_thresh,
        "maintrack_lifetime_thresh": maintrack_lifetime_thresh,
        "split_duration": split_duration,
        "merge_duration": merge_duration,
    })

    builder = TableBuilder(
        track_duration[maintrack_idx],
        width,
        tracks_dim=tracks_dimname,
        times_dim=times_dimname,
        slots_dim="mergers",
        nslots=nmaxmerge,
        global_attrs=global_attrs,
    )

    # 1D per-track variables (excluding dropped merge/split link variables; includes track_duration)
    for var_name in ds_1d.data_vars:
        if var_name in DROP_VARS:
            continue
        builder.add_track_var(var_name, ds_1d[var_name].values[maintrack_idx], dict(ds_1d[var_name].attrs))

    # 2D [tracks, times] entry variables (excluding dropped merge/split tracknumber variables)
    index, _ = gather_index(offsets, maintrack_idx)
    for var_name, values in flat.items():
        if var_name in DROP_VARS:
            continue
        fill = fillval_f if np.issubdtype(values.dtype, np.floating) else fillval
        builder.add_entry_var(var_name, values[index], sparse_attrs.get(var_name, {}), fill=fill)

    # 3D [tracks, times, mergers] fragment variables
    frag_vars = {
        "merge_cloudnumber": ({
            "long_name": "Cloud numbers that merge into main tracks",
            "units": "unitless",
            "_FillValue": fillval,
        }, fillval),
        "split_cloudnumber": ({
            "long_name": "Cloud numbers that split from main tracks",
            "units": "unitless",
            "_FillValue": fillval,
        }, fillval),
        "merge_area": ({
            "long_name": "Feature area that merge into main tracks",
            "units": "km^2",
            "_FillValue": fillval_f,
        }, fillval_f),
        "split_area": ({
            "long_name": "Feature area that split from main tracks",
            "units": "km^2",
            "_FillValue": fillval_f,
        }, fillval_f),
    }
    builder.add_fragment_vars(frag_columns, frag_vars)

    if os.path.isdir(statistics_outfolder):
        shutil.rmtree(statistics_outfolder)
    write_rows(builder.build(), statistics_outfolder)
    logger.info(f"{statistics_outfolder}")
    return statistics_outfolder
