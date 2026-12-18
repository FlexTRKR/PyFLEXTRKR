"""
Tests of pyflextrkr.rowsdump (the header of the Parquet track statistics from the command line): what is shown is what is in the row
folder, for every kind of input and option; the statistics files of a config are those of the pipeline steps; a wrong input gives one
line and exit code 1; and the module starts without the slow imports. Synthetic data only.
"""
import os
import re
import subprocess
import sys

import pytest
import yaml

pytest.importorskip("pyarrow")      # not in requirements-ci.txt
import pyarrow as pa
import pyarrow.parquet as pq

from pyflextrkr import rowsdump, rowstats, step_outputs
from pyflextrkr.rowsdump import RowsdumpError, config_files, main, read_info, select_steps
from pyflextrkr.rowstats import dense_to_rows, write_rows
from test_rowstats import NTRACKS, _dense, _write
from test_rowstats_entry3d import NPF, _dense_pf, _folder

DATES = "20200101.0000_20200201.0000"


def _variables(info):
    """
    The variables of read_info.

    Args:
        info: dictionary
            Result of read_info.

    Returns:
        variables: dictionary
            {name: (dtype, dims, attrs, table)}
    """
    return {v["name"]: (v["dtype"], g["dims"], v["attrs"], g["table"]) for g in info["groups"] for v in g["variables"]}


def _config(tmp_path, feature_type, steps=(), dense=(), **keys):
    """
    A config of MCS tracking, and the statistics files of some steps.

    Args:
        tmp_path: pathlib.Path
            Folder of the test; the statistics go to tmp_path/run/stats.
        feature_type: string
            'tb_pf' or 'radar_feature'.
        steps: tuple of strings (default: ())
            File base names that get a row folder.
        dense: tuple of strings (default: ())
            File base names that get an (empty) .nc file.
        **keys:
            More keys of the config; a value None removes the key.

    Returns:
        path: string
            The config file.
    """
    config = {"feature_type": feature_type, "root_path": str(tmp_path / "run") + "/", "stats_path_name": "stats", "tracking_path_name": "tracking",
              "pixel_path_name": "mcstracking", "startdate": DATES[:13], "enddate": DATES[14:], "stats_format": "rows",
              "mcstbstats_filebase": "mcs_tracks_", "mcspfstats_filebase": "mcs_tracks_pf_", "mcsrobust_filebase": "mcs_tracks_robust_",
              "mcsfinal_filebase": "mcs_tracks_final_", **keys}
    stats = tmp_path / "run" / "stats"
    if steps or dense:
        stats.mkdir(parents=True)
    if steps:
        tables = dense_to_rows(_write(tmp_path, _dense_pf()))
        for base in steps:
            write_rows(tables, str(stats / f"{base}{DATES}.rows"))
    for base in dense:
        (stats / f"{base}{DATES}.nc").write_bytes(b"")
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump({k: v for k, v in config.items() if v is not None}))
    return str(path)


# ---------------------------------------------------------------------------
# One row folder or Parquet file
# ---------------------------------------------------------------------------

def test_the_info_of_a_row_folder_is_that_of_the_dense_file(tmp_path):
    path, folder = _folder(tmp_path)
    want = rowstats.RowStats.open(folder).to_xarray()
    info = read_info(folder + "/")
    got = _variables(info)
    # Names, dtypes, dimensions and attributes of every variable; the coordinates have no table
    assert set(got) == set(want.variables) and info["dims"] == dict(want.sizes)
    for name, (dtype, dims, attrs, table) in got.items():
        assert dtype == str(want[name].dtype), name
        assert str(attrs) == str(dict(want[name].attrs)), name          # as text: NaN equals NaN
        assert table is None or dims == list(want[name].dims), name
    assert info["global_attrs"] == want.attrs
    assert info["longest_track"] == int(want["track_duration"].max())
    # The rows of the tables
    assert info["tables"]["tracks"]["rows"] == NTRACKS
    assert info["tables"]["entries"]["rows"] == int(want["track_duration"].sum())
    assert info["tables"]["fragments"]["rows"] == 4                     # merge 2 + 1, split 1 in the fixture


def test_the_default_view_shows_everything_once(tmp_path, capsys):
    path, folder = _folder(tmp_path)
    assert main([folder]) == 0
    out = capsys.readouterr().out
    for name in _variables(read_info(folder)):
        assert len(re.findall(rf"^  {name} +(int|float)\d+", out, flags=re.M)) == 1, name
    assert re.search(r"^  pf_area +float32 +km\^2 +PF area$", out, flags=re.M)
    assert f"VARIABLES (tracks, times, nmaxpf)  2, in entries.parquet, columns NAME__0 ... NAME__{NPF - 1}" in out
    assert "pf_area__0" not in out and "_FillValue" not in out and "\033" not in out
    assert re.search(r"^  Title +: test$", out, flags=re.M) and re.search(r"^  classes +: \[1, 2\]$", out, flags=re.M)


def test_the_options_attrs_brief_global_and_variables(tmp_path, capsys):
    path, folder = _folder(tmp_path)
    assert main([folder, "-v", "pf_*", "area", "-a"]) == 0
    out = capsys.readouterr().out
    assert re.findall(r"^  (\w+)  \(\w+\)$", out, flags=re.M) == ["area", "pf_npf", "pf_area", "pf_majoraxis"]
    assert out.count("_FillValue") == 4 and "GLOBAL ATTRIBUTES" not in out
    assert main([folder, "-b"]) == 0
    out = capsys.readouterr().out
    assert "pf_area" in out and "km^2" not in out and "GLOBAL ATTRIBUTES" not in out
    assert main([folder, "-g"]) == 0
    out = capsys.readouterr().out
    assert "GLOBAL ATTRIBUTES" in out and "VARIABLES" not in out and "DIMENSIONS" in out
    # A name that is not there
    assert main([folder, "-v", "nothing"]) == 1
    assert "no variable matches nothing" in capsys.readouterr().out


def test_flag_meanings_have_one_line_each_and_nothing_is_cut():
    flags = "0: Track stops;  1: Simple track continuation;  13: This cloud splits at the next time step"
    lines = rowsdump.format_attributes({"comments": flags, "note": "a; b; c", "long": "word " * 40}, width=60, indent=2)
    assert [line.strip() for line in lines[:3]] == ["comments : 0: Track stops", "1: Simple track continuation",
                                                    "13: This cloud splits at the next time step"]
    assert lines[3].endswith(": a; b; c")
    assert " ".join(lines[4:]).split().count("word") == 40 and max(len(line) for line in lines) <= 60


def test_descriptions_are_cut_at_the_width_of_the_terminal(tmp_path):
    path, folder = _folder(tmp_path)
    text, nshown = rowsdump.format_info(read_info(folder), width=40)
    rows = [line for line in text.splitlines() if line.startswith("  ")]
    assert max(len(line) for line in rows) <= 40 and any(line.endswith("...") for line in rows)
    assert nshown == len(_variables(read_info(folder)))


def test_one_table_of_a_row_folder_has_only_its_variables(tmp_path):
    path, folder = _folder(tmp_path)
    whole = _variables(read_info(folder))
    for table in ("tracks", "entries", "fragments"):
        info = read_info(os.path.join(folder, f"{table}.parquet"))
        assert str(_variables(info)) == str({n: v for n, v in whole.items() if v[3] == table})      # as text: NaN equals NaN
        assert list(info["tables"]) == [table]


def test_a_relative_table_name_finds_the_meta_data_next_to_it(tmp_path, monkeypatch):
    path, folder = _folder(tmp_path)
    monkeypatch.chdir(folder)
    assert "area" in _variables(read_info("entries.parquet"))
    assert "area" in _variables(read_info("."))


def test_any_other_parquet_file_shows_its_columns(tmp_path, capsys):
    schema = pa.schema([pa.field("speed", pa.float32(), metadata={"units": "m/s"}), pa.field("name", pa.string())], metadata={"source": "a test"})
    file = str(tmp_path / "combined.parquet")
    pq.write_table(pa.table({"speed": [1.0, 2.0], "name": ["a", "b"]}, schema=schema), file)
    assert main([file]) == 0
    out = capsys.readouterr().out
    assert re.search(r"^  speed +float +m/s$", out, flags=re.M) and re.search(r"^  name +string$", out, flags=re.M)
    assert re.search(r"^  source +: a test$", out, flags=re.M) and "ARROW:schema" not in out and "DIMENSIONS" not in out


def test_a_file_without_fragments_and_a_missing_table(tmp_path, capsys):
    ds = _dense()
    ds = ds.drop_vars([n for n in ds.variables if "mergers" in ds[n].dims])
    folder = str(tmp_path / "nofrag.rows")
    write_rows(dense_to_rows(_write(tmp_path, ds)), folder)
    assert list(read_info(folder)["tables"]) == ["tracks", "entries"]
    # A table whose variables are in meta.json but whose file is gone (the scratch purge) is not left out silently
    os.remove(os.path.join(folder, "entries.parquet"))
    assert main([folder]) == 0
    assert re.search(r"^  entries +MISSING", capsys.readouterr().out, flags=re.M)


def test_the_old_nc_name_and_wrong_inputs(tmp_path, capsys):
    path, folder = _folder(tmp_path)
    assert read_info(folder[:-5] + ".nc")["path"] == folder
    text = tmp_path / "notes.txt"
    text.write_text("no table")
    (tmp_path / "empty").mkdir()
    for wrong, message in [(path, "ncdump -h"), (str(tmp_path / "nope.rows"), "no such file"), (str(text), "not a readable Parquet file"),
                           (str(tmp_path / "empty"), "no meta.json")]:
        assert main([wrong]) == 1
        captured = capsys.readouterr()
        assert message in captured.err and captured.err.count("\n") == 1 and captured.out == ""
    assert main([folder, "--step", "1"]) == 1


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("feature_type, steps", [
    ("tb_pf", {"identifymcs": "mcstbstats_filebase", "matchpf": "mcspfstats_filebase", "robustmcs": "mcsrobust_filebase", "speed": "mcsfinal_filebase"}),
    ("radar_feature", {"identifymcs": "mcsradarstats_filebase", "regionprops": "mcsrobust_filebase", "speed": "mcsfinal_filebase"})])
def test_the_files_of_a_config_are_those_of_the_steps(tmp_path, feature_type, steps):
    from pyflextrkr.ft_utilities import load_config
    # The radar config has the file base names of the Tb+PF steps too, as the MRMS configs do
    path = _config(tmp_path, feature_type, mcsradarstats_filebase="mcs_tracks_first_")
    files = config_files(path)
    config = load_config(path, make_dirs=False)
    assert {f["step"]: f["path"] for f in files} == {s: os.path.normpath(step_outputs.stats_output(config, config[key])) for s, key in steps.items()}
    assert [f["step"] for f in files] == list(steps)
    assert not any(f["exists"] for f in files) and not (tmp_path / "run").exists()      # nothing was created


def test_the_default_name_of_the_first_radar_file(tmp_path):
    assert os.path.basename(config_files(_config(tmp_path, "radar_feature"))[0]["path"]) == f"mcs_tracks_{DATES}.rows"


def test_the_list_of_a_config_without_a_terminal_does_not_ask(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *args: pytest.fail("asked a question"))
    path = _config(tmp_path, "tb_pf", steps=("mcs_tracks_", "mcs_tracks_final_"), dense=("mcs_tracks_robust_", "mcs_tracks_final_"))
    assert main([path]) == 0
    lines = capsys.readouterr().out.splitlines()
    row = {line.split()[1]: line for line in lines if re.match(r"  \d  ", line)}
    assert list(row) == ["identifymcs", "matchpf", "robustmcs", "speed"]
    assert f" {NTRACKS} " in row["identifymcs"] and row["matchpf"].endswith("missing")
    assert row["robustmcs"].endswith("netCDF: use ncdump -h") and row["speed"].endswith("also as .nc")
    assert "--step all" in lines[-1]


def test_steps_are_shown_in_order_and_a_missing_one_does_not_stop_the_others(tmp_path, capsys):
    path = _config(tmp_path, "tb_pf", steps=("mcs_tracks_", "mcs_tracks_final_"), dense=("mcs_tracks_robust_",))
    assert main([path, "--step", "all", "-b"]) == 0
    out = capsys.readouterr().out
    assert re.findall(r"^=+ \[(\d/\d)\] step (\w+) =+$", out, flags=re.M) == [("1/4", "identifymcs"), ("2/4", "matchpf"), ("3/4", "robustmcs"), ("4/4", "speed")]
    assert out.count("DIMENSIONS") == 2 and "missing: " in out and "use ncdump -h" in out
    # A single step that does not exist
    assert main([path, "--step", "pf"]) == 1


def test_select_steps():
    files = [{"step": s} for s in ("identifymcs", "matchpf", "robustmcs", "speed")]
    assert select_steps(files, ["final", "1"]) == [0, 3] and select_steps(files, ["all"]) == [0, 1, 2, 3]
    assert select_steps(files, ["robust", "pf"]) == [1, 2] and select_steps([{"step": "regionprops"}], ["robust"]) == [0]
    for wrong in ("0", "5", "nothing"):
        with pytest.raises(RowsdumpError):
            select_steps(files, [wrong])


def test_the_question_is_repeated_until_the_answer_is_valid(monkeypatch, capsys):
    files = [{"step": s} for s in ("identifymcs", "speed")]
    answers = iter(["9", "final, 1", ""])
    monkeypatch.setattr("builtins.input", lambda *args: next(answers))
    assert rowsdump.ask_steps(files) == [0, 1] and "choose a number 1-2" in capsys.readouterr().out
    assert rowsdump.ask_steps(files) == []


def test_a_config_without_files_and_a_file_that_is_no_tracking_config(tmp_path, capsys):
    assert main([_config(tmp_path, "tb_pf")]) == 1
    assert "None of these files exists" in capsys.readouterr().out
    other = tmp_path / "other.yml"
    for content in ("name: environment", "a: [1", ""):
        other.write_text(content)
        assert main([str(other)]) == 1
        assert capsys.readouterr().err.count("\n") == 1


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

def test_the_constants_are_those_of_rowstats():
    assert rowsdump.META_FILE == rowstats.META_FILE
    assert rowstats.FRAGMENT_KINDS == ("merge", "split")        # 'kind 0 = merge, 1 = split' is written in variable_groups


def test_setup_installs_the_command():
    setup = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "setup.py")
    assert '"rowsdump=pyflextrkr.rowsdump:main"' in open(setup, encoding="utf-8").read() and callable(main)


def test_it_starts_without_the_slow_imports(tmp_path):
    path, folder = _folder(tmp_path)
    code = ("import sys; from pyflextrkr.rowsdump import main; status = main(sys.argv[1:]); "
            "print('SLOW', sorted({'xarray', 'pandas', 'dask', 'scipy', 'netCDF4'} & set(sys.modules)), status)")
    result = subprocess.run([sys.executable, "-c", code, folder], capture_output=True, text=True)
    assert result.stdout.splitlines()[-1] == "SLOW [] 0", result.stderr


@pytest.mark.skipif(os.name != "posix", reason="needs a POSIX pipe")
def test_a_closed_pipe_is_no_error(tmp_path):
    path, folder = _folder(tmp_path)
    process = subprocess.Popen([sys.executable, "-m", "pyflextrkr.rowsdump", folder], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process.stdout.close()          # the reader is gone before anything is written, as with | head
    assert process.stderr.read() == b"" and process.wait() == 0
