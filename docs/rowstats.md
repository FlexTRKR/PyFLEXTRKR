# Row-based track statistics (`stats_format: rows`)

The statistics files of the radar MCS pipeline (`mcs_tracks_*`, `mcs_tracks_robust_*`, `mcs_tracks_final_*`) have `[tracks, times]`
and `[tracks, times, slots]` arrays. They are almost empty: a track lives for `track_duration` steps (7 on average) but every row
has the width of the longest track, and the merge / split fragments fill a few of the 50 slots. For the 4-day case c4 (31,137
tracks, 1,189 frames) the arrays are 21.7 GB uncompressed, for a month about 180 GB, for a year about 3 TB.

With `stats_format: rows` the same numbers are stored as three tables, one row per thing that exists: the file is a few MB for c4 (125 MB
for May 2025, whose dense file is 1.23 GB on disk), the steps need memory and time for the entries that exist (1.7 million per month, about
20 million for a year), and a year fits in **one** file. Measured: identifymcs of a month takes 3.3 min instead of 31 min, of six months
17.7 min with 5.5 GB; regionprops of a month 3.9 min instead of 36 min.
`stats_format: dense` (the default) writes the netCDF files as before; the two formats hold identical numbers, and a helper gives
the dense arrays back for any selection of tracks.

| | dense (default) | rows |
|---|---|---|
| config | `stats_format: dense` | `stats_format: rows` |
| files | `mcs_tracks_<dates>.nc`, `..._robust_...nc`, `..._final_...nc` | folders `mcs_tracks_<dates>.rows`, `..._robust_...rows`, `..._final_...rows` |
| steps | identifymcs, regionprops, mapfeature, speed read and write the netCDF files | the same steps read and write the folders |
| unchanged | `tracknumbers_*.nc`, `trackstats_sparse_*.nc`, cloudid, track and pixel files | the same files |
| limit | `duration_range` (width of the arrays), memory of the dense arrays | none of these |
| size, case c4 | 21.7 GB in memory, 0.155 GB compressed on disk | 0.045 GB in memory, 0.020 GB on disk |

## The tables

A folder `mcs_tracks_robust_<dates>.rows/` holds `tracks.parquet`, `entries.parquet`, `fragments.parquet` and `meta.json`.

| table | one row per | columns |
|---|---|---|
| tracks | track | the 1-D variables (`track_duration`, `is_mcs`, `track_class`, `lifecycle_ncycles`, ...) and the small 2-D ones as `name__0`, `name__1`, ... (`lifecycle_index`) |
| entries | (track, time index) that exists, sorted by track then time | `track`, `k` (time index), and every `[tracks, times]` variable (`area`, `base_time`, `cloudnumber`, `majoraxis`, `movement_speed`, ...) |
| fragments | merge or split fragment attached to a track at a time | `track`, `k`, `kind` (0 merge, 1 split), `slot`, `cloudnumber`, `status`, `area` |

A track's entries are one block of the entries table: `offsets[i]` to `offsets[i + 1]`, with `offsets = cumsum(track_duration)`. A
variable is therefore a flat array plus the offsets: that is what `RowStats` returns, with the indexing of the dense array.
`meta.json` has what is needed to rebuild the dense layout exactly: dimension sizes, dtypes, fill values, attributes. The tables
are Parquet files (columnar, compressed, readable by pandas, pyarrow, DuckDB, R, Spark).

The Tb+PF statistics files have small three-dimensional variables, the precipitation-feature statistics `pf_area`, `pf_majoraxis`, ... of
dimensions `[tracks, times, nmaxpf]`. They are stored as columns of the entries table, one per precipitation feature: `pf_area__0`,
`pf_area__1`, ... (`meta.json` lists them as `vars_entry3d: {"pf_area": nmaxpf, ...}`; the key is absent in files that have no such
variable). `rs["pf_area"]` is a ragged array with a trailing dimension (`rs["pf_area"][i]` is `[duration, nmaxpf]`), and `rs.to_xarray()`,
`load_trackstats` and `write_dense_netcdf` give back the dense `[tracks, times, nmaxpf]` array. `RowStats.tables(variables)` reads only
the columns of the variables that are named.

## Reading the files

Three ways, from "my code was written for the dense files" to "I want to learn pandas":

1. **`load_trackstats`** returns the dense `xarray.Dataset` of any file, in either format, for all tracks or a selection. The result
   has the names, dimensions, dtypes, fill values and attributes of the dense file, so existing code works unchanged. A file name that
   ends in `.nc` but exists only as a `.rows` folder is found too. A row folder is rebuilt as dense arrays only for what is asked
   for: pass `variables=[...]` (the `[tracks, times]` variables) and, for a window, `tracks=[...]`; `fragments=False` leaves out the
   `[tracks, times, slots]` merge / split variables, so `load_trackstats(path, variables=[], fragments=False)` is the cheap first look at
   the per-track variables of a file of any size (a row folder does not read the fragments table or the index columns of the entries table for it). `track_variables=[...]` limits the per-track variables too: only their columns of the
   tracks table are read (the track maps need 4 of the 13 per-track variables of 2.9 million tracks: 525 MiB and 0.8 s against 1,810 MiB and 1.8 s); `[]` gives none, the tracks index is in the result only if `"tracks"` is listed.
   `stats_exists(path)` is `os.path.isfile` for a file that may be dense or rows.
2. **`RowStats`** gives numpy access that looks like `a[track, time]`: no dense array is built.
3. **pandas**: `rs.to_pandas("tracks" | "entries" | "fragments")`, or `pd.read_parquet` on the files of the folder. [rowstats_pandas.md](rowstats_pandas.md) translates Xarray analyses of the dense file to Pandas on the row tables (cheat sheet, recipes, timings),
   and the notebook [demo_mcs_track_stats_rows_pandas.ipynb](../Notebooks/demo_mcs_track_stats_rows_pandas.ipynb) repeats the Xarray demo with it.

## Quick look from the command line

`rowsdump` shows the header of the row statistics, as `ncdump -h` does for a netCDF file: dimensions, tables, variables with units, global attributes. It reads no data, only
`meta.json` and the footers of the Parquet files, so it takes about 0.4 s for a file of any size (`RowStats.open` in Python: 1.1 s). On Lustre the first look at a file can take longer.

```bash
rowsdump mcs_tracks_final_X.rows                   # the whole statistics file
rowsdump mcs_tracks_final_X.rows -v 'pf_*' area    # some variables (INPUT first, wildcards in quotes)
rowsdump mcs_tracks_final_X.rows -v track_status -a   # all attributes: here the meaning of the flag values
rowsdump mcs_tracks_final_X.rows/entries.parquet   # one table; any other Parquet file works too (columns and types)
rowsdump config.yml                                # lists the statistics files of the config by step and asks which one
rowsdump config.yml --step final                   # no question: a number, a step name, pf / robust / final, or all
```

The command is installed with the package (`pip install -e .`; an installation that is older than the tool has to be repeated once, see the
[README](../README.md#install-from-source-via-github)). Without an installation, `python -m pyflextrkr.rowsdump` in the repository does the same. Other options: `-b` only names and types, `-g` only the header and the global attributes. The output (shortened):

```
mcs_tracks_final_20190803.0000_20210306.0000.rows

DIMENSIONS
  tracks   90,752
  times       650  longest track: 383
  mergers      50
  nmaxpf        3

TABLES
  table           rows  columns  row groups      size
  tracks        90,752       11           1  923.0 kB  one row per track
  entries    1,502,667       94           2  382.8 MB  one row per (track, time); index columns track, k
  fragments  3,256,161        6           4   21.8 MB  one row per merge / split fragment; index columns track, k, kind, slot

VARIABLES (tracks, times)  32, in entries.parquet
  area                 float32  km^2                    Area of a feature
  ...
VARIABLES (tracks, times, nmaxpf)  20, in entries.parquet, columns NAME__0 ... NAME__2
  pf_area                  float32  km^2      Area of PF
  ...
```

### Other tools, to look at the values

General Parquet tools do not read `meta.json`: they show the columns as they are stored (`pf_area__0`, `pf_area__1`, ...), without units, descriptions and global attributes. They
are useful for the values. All are on conda-forge; install them in an environment of their own (`mamba create -n pqtools -c conda-forge duckdb-cli visidata`). Times: the `entries.parquet`
above (383 MB, 1.5 million rows, 94 columns), file in the cache, Perlmutter login node, 8 threads for DuckDB.

| tool | use it for | measured |
|---|---|---|
| **`duckdb-cli`** (recommended) | SQL: filter, group, join of the tables; `SUMMARIZE` = minimum, maximum, mean, quartiles of every column | maximum area of every track 0.2 s; `SUMMARIZE` of 3 columns 1.1 s, of all 94 columns 25 s |
| **`visidata`** (`vd FILE`) | a spreadsheet in the terminal: scroll, sort, histogram | `tracks.parquet` about 5 s (load and save); `entries.parquet` not finished after 180 s: only for small tables |
| `pqrs` | schema and first rows, very fast | schema 0.05 s, first 5 rows 0.2 s |
| `parquet-tools` | the same as `pqrs`, but slower | schema 1.2 s, first 5 rows 3 s |
| `tabiew` (`tw FILE`), `harlequin` | interactive viewer, full-screen SQL editor | not tested |

```bash
cd mcs_tracks_final_X.rows
duckdb -c "SUMMARIZE SELECT area, total_volrain FROM 'entries.parquet'"
duckdb -c "SELECT t.tracks, t.track_duration, max(e.area) AS max_area FROM 'tracks.parquet' t JOIN 'entries.parquet' e ON e.track = t.tracks GROUP BY ALL ORDER BY max_area DESC LIMIT 5"
duckdb -c "SELECT avg(movement_speed) FILTER (NOT isnan(movement_speed)) AS speed FROM 'entries.parquet'"
```

**Missing values in SQL:** the files hold NaN (floats) and -9999 (integers), not NULL. DuckDB counts NaN as a value that is larger than all others, so the `avg` and `max` of a variable
with missing values are `nan`: filter them as in the last line.

**Graphical viewers** (not tested here): in VS Code the extension *Data Wrangler* of Microsoft (right-click a `.parquet` file, "Open in Data Wrangler"; grid, filters, column statistics; it needs a
Python kernel with pandas and pyarrow). Start with `tracks.parquet`: the whole entries table of the example takes 11 s and 0.6 GB in pandas. In the browser
[parquet-viewer](https://parquet-viewer.xiangpeng.systems) (open source; SQL and the meta data) and [hyperparam.app](https://hyperparam.app) (drag and drop) read a file on your own
computer; according to their authors the file stays in the browser.

## Cookbook

The recipes run on any robust or final file (they use variables that every file has). `path` is the folder.

```python
# setup
import numpy as np
import pandas as pd
from pyflextrkr.rowstats import RowStats, load_trackstats

path = "mcs_tracks_robust_20250401.0000_20251001.0000.rows"
rs = RowStats.open(path)                  # lazy: only the tracks table is read
```

**How many tracks and entries?**

```python
ntracks = len(rs.duration)                # rs.duration = track_duration of every track
nentries = int(rs.duration.sum())
```

**One variable, indexed like the dense array** (`area` is read from the file the first time it is asked for):

```python
area = rs["area"]                         # RaggedArray: flat values + offsets
series = area[1]                          # the whole series of track 1 (a view, no copy)
value = area[1, 0]                        # element 0 of track 1, like a[1, 0] of the dense array
```

**One value per track, at numpy speed** (`max`, `min`, `sum` and `mean` of a track with a NaN are NaN; take `np.nanmax(series)` for one track
if you need to skip them):

```python
has = area.lengths > 0                                # tracks that have entries
first_area = area.flat[area.offsets[:-1][has]]        # the first value of each of them
last_area = area.flat[area.offsets[1:][has] - 1]      # the last value
total_per_track = area.sum()
```

**Pick tracks by a 1-D variable, build the dense array of only those**:

```python
selected = np.nonzero(rs["is_mcs"] == 1)[0]          # track numbers (0-based; pixel track number = index + 1)
dense_area = area[selected].dense()                  # [n selected, longest selected track], NaN padded
```

**The dense `Dataset` of a selection, for code written for the old files**:

```python
ds = load_trackstats(path, tracks=selected, variables=["area", "base_time"])
longest = ds["area"].max("times")                    # xarray as before; tracks coordinate keeps the numbers of the file
```

**pandas: the tracks table** (indexed by the track number):

```python
tracks = rs.to_pandas("tracks")
mcs = tracks[tracks["is_mcs"] == 1]
summary = mcs["track_duration"].describe()
```

**pandas: the entries as a long table**, then the usual groupby / join / resample:

```python
entries = rs.to_pandas("entries", tracks=selected, variables=["area", "base_time"])
entries["time"] = pd.to_datetime(entries["base_time"], unit="s")
peak = entries.groupby("track")["area"].max()                # maximum area of every selected track
with_class = entries.merge(tracks[["track_duration"]], left_on="track", right_index=True)
```

**pandas: the merge / split fragments**, joined to the entries they are attached to:

```python
fragments = rs.to_pandas("fragments", tracks=selected)
count = fragments.groupby("kind").size()                      # 0 = merge, 1 = split
attached = fragments.merge(entries[["track", "k", "area"]], on=["track", "k"], suffixes=("_fragment", "_track"))
```

**Back to a dense netCDF file for the tools that need one** (the selection keeps the track numbers in the `tracks` coordinate):

```bash
python runscripts/convert_stats.py to-dense mcs_tracks_robust_X.rows mcs_only.nc --select is_mcs=1 --variables area majoraxis
python runscripts/convert_stats.py to-rows  mcs_tracks_robust_X.nc   mcs_tracks_robust_X.rows        # an old dense file
```

## Dense netCDF from row tables

Everything that was written for the old dense files keeps working through `load_trackstats` (above). If you prefer the dense netCDF file itself, for
a tool outside Python or to hand a file to someone, write it after the tracking is done (the Tb+PF run script does this for the final statistics: step `dense_netcdf`, on by default):
the file has the layout, names, dtypes, fill
values, attributes, unlimited tracks dimension and zlib compression of the file the dense step wrote, and the name that step gave it (the row
folder name with `.rows` replaced by `.nc`, next to it).

```python
from pyflextrkr.rowstats import write_dense_netcdf
dense_file = write_dense_netcdf(path, block_tracks=4000)     # mcs_tracks_robust_<dates>.rows -> mcs_tracks_robust_<dates>.nc, next to it
```

```bash
python runscripts/convert_stats.py to-dense mcs_tracks_robust_X.rows                   # same, the target is the name of the old file
python runscripts/convert_stats.py to-dense mcs_tracks_robust_X.rows other_name.nc --overwrite
python runscripts/convert_stats.py to-dense mcs_tracks_final_X.rows mcs_only.nc --select is_mcs=1 --variables area majoraxis
```

The file is written `block_tracks` tracks at a time (4000 by default on the command line), so the memory is that of one block, not of the file; the
result does not depend on the block size. A file of MCS tracks is fine (the IMERG year: 41,501 tracks, 26 GB as arrays, 0.43 GB on disk, written in 2.1 min), but a month of *all* the tracks of the radar pipeline as dense arrays is a 180 GB array in the file (the file is compressed
and much smaller) and a year of them does not make sense: use `tracks=` / `--select` and `variables=` / `--variables` to write the tracks and variables that you need. An existing
target is an error unless `overwrite=True` / `--overwrite`. Round trip: `dense_to_rows` followed by `write_dense_netcdf` gives back every
variable, dtype, fill value and attribute of the original dense file (`tests/test_rowstats.py`).

## For developers: a step in rows mode

The steps keep the numbers of the dense steps and change only where they live: a `(track, time)` pair is the position
`offsets[track] + k` in a flat array, the per-track tests are called with slices, and the result is assembled with
`rowstats.TableBuilder` (`add_track_var`, `add_entry_var`, `add_fragment_vars`, `build`), which also records dtypes, fill values and
attributes so that `rows_to_dense` gives back what the dense step writes.

| step | module | function |
|---|---|---|
| identifymcs | `pyflextrkr/identifymcs_rows.py` | `identifymcs_radar_rows` (the per-track tests of `identifymcs_radar.py` are reused) |
| regionprops | `pyflextrkr/regionprops_rows.py` | `compute_regionprops_rows` (the worker `regionprops_singlefile` is the dense one) |
| mapfeature | `pyflextrkr/mapfeature_rows.py` | `mapfeature_driver_rows` (the worker `map_feature` is the dense one) |
| speed | `pyflextrkr/movement_speed_rows.py` | `movement_speed_rows` (the FFT worker, the filter and the alignment are those of `movement_speed.py`) |

`runscripts/run_mcs_radar3d.py` picks the functions from `stats_format`. How the equality with the dense steps is tested:
`tests/test_identifymcs_rows.py`, `test_regionprops_rows.py`, `test_mapfeature_rows.py`, `test_movement_speed_rows.py` run both
steps on the same inputs and compare every column, dtype and value of `dense_to_rows(dense output)` with the tables of the rows
step (random tracks with chains of fragments, a full slot dimension, tracks of one and two entries, missing files, final-statistics
filters). `conus_tracking/scripts/check_rows_step.py` does the same on finished tracking.
