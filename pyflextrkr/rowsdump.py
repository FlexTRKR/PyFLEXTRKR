"""
Header of the Parquet track statistics from the command line: the `ncdump -h` of the row folders (docs/rowstats.md).

    rowsdump mcs_tracks_final_X.rows                     # dimensions, tables, variables, global attributes
    rowsdump mcs_tracks_final_X.rows -v 'pf_*' -a        # all attributes of some variables
    rowsdump mcs_tracks_final_X.rows/entries.parquet     # one table of the folder
    rowsdump any_other_table.parquet                     # columns and types of any Parquet file
    rowsdump config.yml                                  # lists the statistics files of the config and asks which one
    rowsdump config.yml --step final                     # no question: a step number or name, or all

The command rowsdump is installed with the package (setup.py); python -m pyflextrkr.rowsdump does the same.

No data are read: everything comes from meta.json (dimensions, variables, attributes) and from the footers of the Parquet files
(rows, columns, sizes, longest track).

This module must start fast, so it does NOT import xarray, pandas, numpy or the modules of the package that do (rowstats,
step_outputs, ft_utilities: 1 s or more); pyarrow and yaml are imported where they are needed. The few facts that it repeats from
these modules (the name of meta.json, the paths of the statistics files) are compared with them in tests/test_rowsdump.py.

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import fnmatch
import json
import os
import shutil
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor

# Same names as in pyflextrkr/rowstats.py
META_FILE = "meta.json"
# The tables of a row folder: what one row is, and the columns that say where the row belongs
TABLES = {
    "tracks": "one row per track",
    "entries": "one row per (track, time); index columns track, k",
    "fragments": "one row per merge / split fragment; index columns track, k, kind, slot",
}
# Other names for the steps that can be given to --step (the words in the file names)
STEP_ALIASES = {"final": "speed", "pf": "matchpf", "robust": ("robustmcs", "regionprops")}
# Width of wrapped attribute text when the output is not a terminal
PIPE_WRAP_WIDTH = 120


class RowsdumpError(Exception):
    """
    A problem with the input that is reported in one line, without a traceback.
    """


# ---------------------------------------------------------------------------
# Reading: meta.json and the Parquet footers
# ---------------------------------------------------------------------------

def in_parallel(function, items):
    """
    Call a function for every item, all at the same time (threads). Opening a file that is not in the cache can take seconds on a busy
    Lustre file system, and these waits add up when the files are opened one after the other.

    Args:
        function: callable
            Function of one item.
        items: list
            The items.

    Returns:
        results: list
            The results in the order of the items. An exception of a call is raised here.
    """
    with ThreadPoolExecutor(max_workers=max(len(items), 1)) as pool:
        return list(pool.map(function, items))


def read_footer(path):
    """
    Footer of a Parquet file (no data are read).

    Args:
        path: string
            Parquet file.

    Returns:
        footer: pyarrow.parquet.FileMetaData

    Raises:
        RowsdumpError: pyarrow is not installed, or the file cannot be read as Parquet.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise RowsdumpError("pyarrow is needed to read Parquet files (conda install -c conda-forge pyarrow)")
    try:
        return pq.read_metadata(path)
    except (OSError, ValueError) as error:          # pyarrow.ArrowInvalid is a ValueError
        raise RowsdumpError(f"{path}: not a readable Parquet file ({error})")


def column_max(footer, name):
    """
    Largest value of a column, from the statistics in the footer.

    Args:
        footer: pyarrow.parquet.FileMetaData
            Footer of the file.
        name: string
            Column name.

    Returns:
        largest: number or None
            None if the column or its statistics do not exist.
    """
    names = [footer.schema.column(i).name for i in range(footer.num_columns)]
    if name not in names:
        return None
    # Every row group has its own minimum and maximum
    largest = []
    for group in range(footer.num_row_groups):
        stats = footer.row_group(group).column(names.index(name)).statistics
        if stats is None or not stats.has_min_max:
            return None
        largest.append(stats.max)
    return max(largest, default=None)


def read_meta(folder):
    """
    The meta data of a row folder.

    Args:
        folder: string
            Row folder written by pyflextrkr.rowstats.write_rows.

    Returns:
        meta: dictionary
            Content of meta.json.

    Raises:
        RowsdumpError: the folder has no readable meta.json.
    """
    path = os.path.join(folder, META_FILE)
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise RowsdumpError(f"{folder}: not a row statistics folder (it has no {META_FILE})")
    except (OSError, ValueError) as error:
        raise RowsdumpError(f"{path}: cannot be read ({error})")


def table_info(path):
    """
    Size of one table of a row folder.

    Args:
        path: string
            Parquet file of the table.

    Returns:
        table: dictionary or None
            rows, columns, row_groups, bytes (ints) and footer (pyarrow.parquet.FileMetaData). None if the file does not exist.
    """
    try:
        nbytes = os.path.getsize(path)
    except FileNotFoundError:
        return None
    footer = read_footer(path)
    return {"rows": footer.num_rows, "columns": footer.num_columns, "row_groups": footer.num_row_groups, "bytes": nbytes, "footer": footer}


def variable_groups(meta):
    """
    The variables of a statistics file, grouped by their dimensions in the dense layout.

    Args:
        meta: dictionary
            Content of meta.json.

    Returns:
        groups: list of dictionaries
            table ('tracks', 'entries', 'fragments', or None for the coordinates), dims (list of strings), stored (string: how the
            columns are named when they differ from the variables, else '') and variables (list of dictionaries with name, dtype, attrs).
    """
    tracks, times = meta["tracks_dim"], meta["times_dim"]
    # (table, names, how the variable is stored in the table), in the order in which they are shown
    sources = [
        ("tracks", meta["vars_1d"], lambda name: ""),
        ("tracks", list(meta["vars_tracks2d"]), lambda name: f"NAME__0 ... NAME__{meta['vars_tracks2d'][name] - 1}"),
        ("entries", meta["vars_2d"], lambda name: ""),
        ("entries", list(meta.get("vars_entry3d", {})), lambda name: f"NAME__0 ... NAME__{meta['vars_entry3d'][name] - 1}"),
        ("fragments", meta["vars_3d"], lambda name: f"{', '.join(meta['fragment_fields'])}; kind 0 = merge, 1 = split"),
    ]
    groups = {}
    for table, names, stored_as in sources:
        # Variables of the same table and the same dimensions are one group
        for name in names:
            dims = meta["dims_of"].get(name, [tracks, times])
            key = (table, tuple(dims))
            group = groups.setdefault(key, {"table": table, "dims": list(dims), "stored": stored_as(name), "variables": []})
            group["variables"].append({"name": name, "dtype": meta["dtypes"][name], "attrs": meta["attrs"].get(name, {})})
    # The small coordinates (times, mergers, nmaxpf, ...) are in meta.json itself
    for name, coord in meta["coords"].items():
        values = coord["values"]
        flat = values if isinstance(values, list) else [values]
        dtype = "float64" if any(isinstance(v, float) for v in flat) else "string" if any(isinstance(v, str) for v in flat) else "int64"
        span = f"{flat[0]} ... {flat[-1]}" if len(flat) > 1 else str(flat[0]) if flat else ""
        key = (None, "coordinates")
        group = groups.setdefault(key, {"table": None, "dims": [], "stored": "", "variables": []})
        group["variables"].append({"name": name, "dtype": dtype, "attrs": meta["attrs"].get(name, {}), "span": span})
    return list(groups.values())


def read_info(path):
    """
    What is shown of one input: a row folder, one table of a row folder, or any other Parquet file. Nothing is printed.

    Args:
        path: string
            Row folder, .nc name of a statistics file that exists only as a row folder, or Parquet file.

    Returns:
        info: dictionary
            path, dims ({name: size}, empty for a plain Parquet file), longest_track (int or None), tables ({name: table_info,
            None if the file is missing}), groups (variable_groups) and global_attrs.

    Raises:
        RowsdumpError: the input does not exist or is not one of these.
    """
    path = path.rstrip("/") or path
    # The old .nc name of a file that only exists as a row folder, as in rowstats.load_trackstats
    if path.endswith(".nc"):
        if not os.path.exists(path) and os.path.isdir(path[:-3] + ".rows"):
            path = path[:-3] + ".rows"
        elif os.path.exists(path):
            raise RowsdumpError(f"{path} is a netCDF file: use ncdump -h {path}")
    if not os.path.exists(path):
        raise RowsdumpError(f"{path}: no such file or folder")

    # One table of a row folder has its meta data next to it; any other Parquet file has only its footer
    only = None
    if os.path.isdir(path):
        folder = path
    else:
        only = os.path.splitext(os.path.basename(path))[0]
        folder = os.path.dirname(path) or "."
        if only not in TABLES or not os.path.exists(os.path.join(folder, META_FILE)):
            return plain_parquet_info(path)

    meta = read_meta(folder)
    groups = [g for g in variable_groups(meta) if only is None or g["table"] == only]
    names = list(TABLES) if only is None else [only]
    found = in_parallel(lambda name: table_info(os.path.join(folder, f"{name}.parquet")), names)
    # A file without merge / split variables has no fragments table; a table whose variables are in meta.json but whose file is gone
    # stays, as None
    tables = {name: table for name, table in zip(names, found) if table is not None or any(g["table"] == name for g in groups)}
    longest = column_max(tables["tracks"]["footer"], meta["duration_var"]) if tables.get("tracks") else None
    return {"path": path, "dims": meta["dims"], "times_dim": meta["times_dim"], "longest_track": longest, "tables": tables,
            "groups": groups, "global_attrs": meta["global_attrs"]}


def plain_parquet_info(path):
    """
    read_info of a Parquet file that is not part of a row folder: the columns, and the text meta data of the file if it has any.

    Args:
        path: string
            Parquet file.

    Returns:
        info: dictionary
            As read_info, with one group of variables (the columns) that has no dimensions.
    """
    table = table_info(path)
    decode = lambda meta: {k.decode(errors="replace"): v.decode(errors="replace") for k, v in (meta or {}).items()}
    schema = table["footer"].schema.to_arrow_schema()
    # A column can have attributes (units, ...) in the meta data of its field; PARQUET:field_id is a number of the writer
    columns = [{"name": field.name, "dtype": str(field.type),
                "attrs": {k: v for k, v in decode(field.metadata).items() if k != "PARQUET:field_id"}} for field in schema]
    # The schema copies of Arrow and pandas are not attributes
    attrs = {k: v for k, v in decode(table["footer"].metadata).items() if k not in ("ARROW:schema", "pandas")}
    name = os.path.basename(path)
    return {"path": path, "dims": {}, "times_dim": None, "longest_track": None, "tables": {name: table},
            "groups": [{"table": name, "dims": None, "stored": "", "variables": columns}], "global_attrs": attrs}


# ---------------------------------------------------------------------------
# The statistics files of a config
# ---------------------------------------------------------------------------

def config_files(config_file):
    """
    The statistics files of a tracking config, in the order of the steps that write them. No folder is created.

    Args:
        config_file: string
            Config file (YAML) of the Tb+PF or of the radar MCS pipeline.

    Returns:
        files: list of dictionaries
            step (name of the step), path (the row folder; the dense .nc file if only that exists), exists (bool), dense (path of the
            dense .nc file if it exists, else None).

    Raises:
        RowsdumpError: the file is not a config of a pipeline with MCS statistics.
    """
    import yaml
    try:
        with open(config_file) as f:
            config = yaml.full_load(f)
    except (OSError, yaml.YAMLError) as error:
        raise RowsdumpError(f"{config_file}: cannot be read ({' '.join(str(error).split())})")
    if not isinstance(config, dict) or not {"root_path", "stats_path_name"} <= set(config):
        raise RowsdumpError(f"{config_file}: not a tracking config (it needs root_path and stats_path_name)")
    feature_type = str(config.get("feature_type", ""))
    has_mcs = "mcsfinal_filebase" in config
    has_generic = any(k in config for k in ("finalstats_filebase", "trackstats_filebase", "cellpcp_out_filebase")) or feature_type in ("generic", "coldpool", "radar_cells")
    if not (has_mcs or has_generic):
        raise RowsdumpError(f"{config_file}: not a config of tracking statistics (missing mcsfinal_filebase / finalstats_filebase / trackstats_filebase)")

    # Without dates in the config they come from the names of the input files, which only load_config knows (slower: it imports pandas)
    if config.get("startdate") is None or config.get("enddate") is None:
        from pyflextrkr.ft_utilities import load_config
        try:
            config = load_config(config_file, make_dirs=False)
        except Exception as error:
            raise RowsdumpError(f"{config_file}: startdate / enddate are not set and cannot be derived from the input files ({error})")

    # The steps that write statistics, with the names and the defaults that the steps use. The pipeline follows from the feature type, as in
    # step_outputs: the configs of the radar pipeline can have the file base names of the Tb+PF steps too
    if "tb_pf" in feature_type:
        bases = [("identifymcs", config.get("mcstbstats_filebase")), ("matchpf", config.get("mcspfstats_filebase")),
                 ("robustmcs", config.get("mcsrobust_filebase")), ("speed", config["mcsfinal_filebase"])]
    elif feature_type in ("generic", "coldpool", "radar_cells") and not has_mcs:
        bases = [("trackstats", config.get("trackstats_filebase", "trackstats_"))]
        if config.get("finalstats_filebase"):
            bases.append(("mergesplit", config["finalstats_filebase"]))
        if config.get("run_cellpcp") or config.get("cellpcp_out_filebase"):
            bases.append(("cellpcp", config.get("cellpcp_out_filebase", "trackstats_rain_")))
    elif feature_type == "tb_only" or (has_mcs and "mcstbstats_filebase" in config and "mcsrobust_filebase" not in config):
        bases = [("identifymcs", config.get("mcstbstats_filebase", "mcs_tracks_")),
                 ("speed", config["mcsfinal_filebase"])]
    else:
        bases = [("identifymcs", config.get("mcsradarstats_filebase", "mcs_tracks_")),
                 ("regionprops", config.get("mcsrobust_filebase")), ("speed", config["mcsfinal_filebase"])]

    folder = os.path.normpath(f"{config['root_path']}/{config['stats_path_name']}")

    def find(step_base):
        """
        The entry of one step, from (step name, file base name): which of its two files exists.

        Args:
            step_base: tuple of 2 strings
                (step name, file base name).

        Returns:
            entry: dictionary
                step, path (the .rows folder, or the .nc file if only it exists), exists, dense (the .nc file or None).
        """
        step, base = step_base
        stem = os.path.join(folder, f"{base}{config['startdate']}_{config['enddate']}")
        rows, dense = os.path.isdir(stem + ".rows"), os.path.isfile(stem + ".nc")
        return {"step": step, "path": stem + (".nc" if dense and not rows else ".rows"), "exists": rows or dense,
                "dense": stem + ".nc" if dense else None}

    # A step without a file base name is not part of the pipeline of this config
    return in_parallel(find, [(step, base) for step, base in bases if base is not None])


def select_steps(files, wanted):
    """
    The files of the steps that were asked for.

    Args:
        files: list of dictionaries
            Result of config_files.
        wanted: list of strings
            Step numbers (1 = the first), step names, names of STEP_ALIASES, or 'all'.

    Returns:
        selected: list of int
            Positions in files, in the order of the steps.

    Raises:
        RowsdumpError: a word is none of these.
    """
    names = [f["step"] for f in files]
    selected = set()
    for word in wanted:
        if word == "all":
            return list(range(len(files)))
        # The step names that the word stands for
        alias = STEP_ALIASES.get(word, word)
        match = [i for i, name in enumerate(names) if name == alias or (isinstance(alias, tuple) and name in alias)]
        if word.isdecimal() and 1 <= int(word) <= len(files):
            match = [int(word) - 1]
        if not match:
            raise RowsdumpError(f"step '{word}': choose a number 1-{len(files)}, {', '.join(names)}, or all")
        selected.update(match)
    return sorted(selected)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_size(nbytes):
    """
    A file size as text, e.g. 382.8 MB (1 MB = 1,000,000 bytes).

    Args:
        nbytes: int
            Size in bytes.

    Returns:
        text: string
    """
    size = float(nbytes)
    for unit in ("B", "kB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def format_columns(rows, right=(), width=None, indent=2):
    """
    Rows of text as aligned columns, two spaces apart.

    Args:
        rows: list of lists of strings
            The cells; all rows have the same number.
        right: tuple of int (default: ())
            Columns that are aligned to the right (numbers).
        width: int (default: None = no limit)
            Longest line; longer lines are cut and end with '...'.
        indent: int (default: 2)
            Spaces before the first column.

    Returns:
        lines: list of strings
    """
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))] if rows else []
    lines = []
    for row in rows:
        cells = [cell.rjust(w) if i in right else cell.ljust(w) for i, (cell, w) in enumerate(zip(row, widths))]
        line = (" " * indent + "  ".join(cells)).rstrip()
        lines.append(line[:max(width - 3, 0)] + "..." if width and len(line) > width else line)
    return lines


def format_attributes(attrs, width, indent):
    """
    Attributes as 'name : value' lines. Long text is wrapped, nothing is cut; a list of flag meanings ('0: ...;  1: ...;  2: ...')
    has one meaning per line.

    Args:
        attrs: dictionary
            Attributes.
        width: int
            Width for the wrapped text.
        indent: int
            Spaces before the names.

    Returns:
        lines: list of strings
    """
    name_width = max((len(name) for name in attrs), default=0)
    lines = []
    for name, value in attrs.items():
        text = value if isinstance(value, str) else json.dumps(value) if isinstance(value, list) else str(value)
        items = [item.strip() for item in text.split(";") if item.strip()]
        # Three or more items that all look like '<number>: meaning' are flag meanings; other text keeps its own line breaks
        flags = len(items) > 2 and all(item.partition(":")[0].strip().lstrip("-").isdecimal() for item in items)
        pieces = items if flags else text.splitlines() or [""]
        start = " " * indent + name.ljust(name_width) + " : "
        wrap_width = max(width - len(start), 20)
        body = [line for piece in pieces
                for line in (textwrap.wrap(piece, wrap_width, break_long_words=False, break_on_hyphens=False) or [""])]
        lines.append((start + body[0]).rstrip())
        lines += [" " * len(start) + line for line in body[1:]]
    return lines


def format_info(info, variables=None, attrs=False, brief=False, global_only=False, width=None, bold=False):
    """
    The text that is shown for one input.

    Args:
        info: dictionary
            Result of read_info.
        variables: list of strings (default: None = all)
            Names or wildcards ('pf_*') of the variables to show; the global attributes are then left out.
        attrs: bool (default: False)
            Show every attribute of each variable, instead of one line with units and long_name.
        brief: bool (default: False)
            Only names and types: no units, descriptions and global attributes.
        global_only: bool (default: False)
            Only the header and the global attributes.
        width: int (default: None = no limit)
            Width of the terminal: descriptions are cut there.
        bold: bool (default: False)
            Section titles in bold (terminal codes).

    Returns:
        text: string
        nshown: int
            Number of variables in the text.
    """
    title = lambda text: f"\033[1m{text}\033[0m" if bold else text
    path = os.path.abspath(info["path"])
    lines = [title(os.path.basename(path)), os.path.dirname(path), ""]

    # Header: the dense dimensions, and the tables that are on disk
    if info["dims"]:
        lines.append(title("DIMENSIONS"))
        rows = []
        for name, size in info["dims"].items():
            note = f"longest track: {info['longest_track']:,}" if name == info["times_dim"] and info["longest_track"] is not None else ""
            rows.append([name, f"{size:,}", note])
        lines += format_columns(rows, right=(1,), width=width) + [""]
    lines.append(title("TABLES"))
    rows = [["table", "rows", "columns", "row groups", "size", ""]]
    for name, table in info["tables"].items():
        if table is None:
            rows.append([name, "", "", "", "MISSING", f"{name}.parquet is not in the folder"])
            continue
        rows.append([name, f"{table['rows']:,}", str(table["columns"]), str(table["row_groups"]), format_size(table["bytes"]),
                     TABLES.get(name, "")])
    lines += format_columns(rows, right=(1, 2, 3, 4), width=width) + [""]

    nshown = 0
    for group in [] if global_only else info["groups"]:
        # The variables of the group that were asked for
        shown = [v for v in group["variables"] if variables is None or any(fnmatch.fnmatchcase(v["name"], p) for p in variables)]
        if not shown:
            continue
        nshown += len(shown)
        # Title: the dense dimensions, the number of variables and where they are stored
        if group["dims"] is None:
            lines.append(title("COLUMNS") + f"  {len(shown)}")
        elif group["table"] is None:
            lines.append(title("COORDINATES") + f"  {len(shown)}, in {META_FILE}")
        else:
            stored = f", columns {group['stored']}" if group["stored"] else ""
            lines.append(title(f"VARIABLES ({', '.join(group['dims'])})") + f"  {len(shown)}, in {group['table']}.parquet{stored}")
        if attrs:
            # Every variable with all its attributes below it
            for v in shown:
                lines.append(f"  {v['name']}  ({v['dtype']})")
                lines += format_attributes(v["attrs"], width or PIPE_WRAP_WIDTH, indent=6)
        elif brief:
            lines += format_columns([[v["name"], v["dtype"]] for v in shown], width=width)
        else:
            # One line per variable; a coordinate without a long_name shows its first and last value
            rows = [[v["name"], v["dtype"], str(v["attrs"].get("units", "")),
                     " ".join(str(v["attrs"].get("long_name", v.get("span", ""))).split())] for v in shown]
            # A column that is empty for the whole group (units of a plain Parquet file) takes no space
            keep = [i for i in range(4) if i < 2 or any(row[i] for row in rows)]
            lines += format_columns([[row[i] for i in keep] for row in rows], width=width)
        lines.append("")
    if variables is not None and not nshown and not global_only:
        lines += [f"(no variable matches {' '.join(variables)})", ""]

    # Global attributes, unless only names or only some variables were asked for
    if info["global_attrs"] and (global_only or not (brief or variables is not None)):
        lines.append(title("GLOBAL ATTRIBUTES"))
        lines += format_attributes(info["global_attrs"], width or PIPE_WRAP_WIDTH, indent=2) + [""]
    return "\n".join(lines), nshown


def format_files(files, width=None):
    """
    The list of the statistics files of a config: step, file, number of tracks, size.

    Args:
        files: list of dictionaries
            Result of config_files.
        width: int (default: None = no limit)
            Width of the terminal.

    Returns:
        text: string
    """
    def describe(file):
        """
        The cells tracks, size and note of one file.

        Args:
            file: dictionary
                An entry of find (path, exists).

        Returns:
            cells: list of 3 strings
                Number of tracks, size, note.
        """
        tracks, size, note = "", "", "missing"
        if file["exists"] and file["path"].endswith(".nc"):
            size, note = format_size(os.path.getsize(file["path"])), "netCDF: use ncdump -h"
        elif file["exists"]:
            # The number of tracks is in meta.json; the size is that of all the files of the folder
            try:
                meta = read_meta(file["path"])
                tracks, note = f"{meta['dims'][meta['tracks_dim']]:,}", "also as .nc" if file["dense"] else ""
            except RowsdumpError:
                note = f"incomplete: no readable {META_FILE}"
            size = format_size(sum(entry.stat().st_size for entry in os.scandir(file["path"])))
        return [tracks, size, note]

    rows = [["#", "step", "file", "tracks", "size", ""]]
    for number, (file, cells) in enumerate(zip(files, in_parallel(describe, files)), 1):
        rows.append([str(number), file["step"], os.path.basename(file["path"])] + cells)
    return "\n".join([os.path.dirname(files[0]["path"])] + format_columns(rows, right=(3, 4), width=width))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def ask_steps(files):
    """
    Ask in the terminal which of the files to show, until the answer is valid.

    Args:
        files: list of dictionaries
            Result of config_files.

    Returns:
        selected: list of int
            Positions in files; empty if the answer is empty or q.
    """
    while True:
        try:
            answer = input("\nShow which step? [number, name or all; Enter = quit] ").replace(",", " ").split()
        except (EOFError, KeyboardInterrupt):
            print()
            return []
        if not answer or answer == ["q"]:
            return []
        try:
            return select_steps(files, answer)
        except RowsdumpError as error:
            print(error)


def run(args):
    """
    Do what the command line asks for.

    Args:
        args: argparse.Namespace
            Parsed arguments (see main).

    Returns:
        status: int
            0, or 1 if nothing could be shown.
    """
    terminal = sys.stdout.isatty()
    width = shutil.get_terminal_size().columns if terminal else None
    style = {"variables": args.variables, "attrs": args.attrs, "brief": args.brief, "global_only": args.global_attrs, "width": width,
             "bold": terminal and "NO_COLOR" not in os.environ}

    # One file or folder
    if not args.input.endswith((".yml", ".yaml")):
        if args.step:
            raise RowsdumpError("--step is for a config file")
        text, nshown = format_info(read_info(args.input), **style)
        print(text)
        return 0 if nshown or args.global_attrs or args.variables is None else 1

    # A config: the list of its files, and a question if there is somebody to answer it
    files = config_files(args.input)
    if args.step:
        selected = select_steps(files, args.step)
    else:
        print(format_files(files, width))
        if not any(f["exists"] for f in files):
            print("\nNone of these files exists (the steps have not run, or the config is that of another job).")
            return 1
        if not (terminal and sys.stdin.isatty()):
            print("\nShow one with --step NUMBER or NAME, or all of them with --step all.")
            return 0
        selected = ask_steps(files)
        if not selected:
            return 0
        print()

    # The selected files in step order, each with a banner that says which step it is
    nshown_all, nfiles = 0, 0
    for i in selected:
        file = files[i]
        print(f"===== [{i + 1}/{len(files)}] step {file['step']} ".ljust(min(width or 80, 80), "="))
        # A step without a row folder, or a folder that is not complete, does not stop the others
        if not file["exists"]:
            print(f"missing: {file['path']}\n")
            continue
        if file["path"].endswith(".nc"):
            print(f"dense netCDF file: use ncdump -h {file['path']}\n")
            continue
        try:
            text, nshown = format_info(read_info(file["path"]), **style)
        except RowsdumpError as error:
            print(f"{error}\n")
            continue
        print(text)
        nfiles += 1
        nshown_all += nshown
    return 0 if nfiles and (nshown_all or args.global_attrs or args.variables is None) else 1


def main(argv=None):
    """
    Command line of rowsdump.

    Args:
        argv: list of strings (default: None = sys.argv[1:])
            Arguments.

    Returns:
        status: int
            0, or 1 if nothing could be shown.
    """
    parser = argparse.ArgumentParser(
        prog="rowsdump", description="Header of the Parquet track statistics of PyFLEXTRKR (as ncdump -h): dimensions, variables, attributes.",
        epilog="Put INPUT before the options: rowsdump X.rows -v 'pf_*' -a")
    parser.add_argument("input", metavar="INPUT", help="row statistics folder (.rows), Parquet file, or tracking config (.yml)")
    parser.add_argument("-v", "--variables", nargs="+", metavar="NAME", help="only these variables; wildcards in quotes, e.g. 'pf_*'")
    parser.add_argument("-s", "--step", nargs="+", metavar="STEP",
                        help="config input: the step(s) to show: number, step name (also pf, robust, final), or all")
    detail = parser.add_mutually_exclusive_group()
    detail.add_argument("-a", "--attrs", action="store_true", help="all attributes of each variable (fill value, comments, flag meanings)")
    detail.add_argument("-b", "--brief", action="store_true", help="only names and types of the variables")
    detail.add_argument("-g", "--global-attrs", action="store_true", help="only the header and the global attributes")
    args = parser.parse_args(argv)
    try:
        status = run(args)
        sys.stdout.flush()
        return status
    except RowsdumpError as error:
        print(f"rowsdump: {error}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # The reader of the pipe has gone (| head): nothing more to write, also not when Python closes stdout
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
        return 0


if __name__ == "__main__":
    sys.exit(main())
