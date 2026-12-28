"""
Tests of the track maps for the IDL FLEXTRKR US MCS-IDC tracking (visualization/idl/): the statistics reader, the split of the pixel
mask into MCS and IDC, the command line (main(argv)) and the entry scripts. These are for the files of the OLD IDL FLEXTRKR, not for
PyFLEXTRKR outputs (those are tested by tests/test_viz_*.py).

The data are synthetic and small (a few KB), in the format of the IDL files: mcstrack_YYYYMMDD_HHMM.nc with cloudtracknumber,
cloudtracknumber_type (1 MCS, 2 IDC), tb, reflectivity (-9999 where there is no echo) and 2-D longitude / latitude, and a statistics file
robust_mcs_tracks_*.nc with base_time, length, meanlon, meanlat, mcsconvection_index and the attribute time_resolution_hour. The
pixel-level track number is the row of the track in the statistics file + 1.

The tests need matplotlib, cartopy, colormaps and PIL (skipped without them). Coastlines are off (--draw_land 0), so nothing is
downloaded. visualization/idl/ is put on the path here (the scripts find their modules because Python puts the script folder first).
"""
import ast
import datetime
import glob
import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("matplotlib")
pytest.importorskip("cartopy")
pytest.importorskip("colormaps")
Image = pytest.importorskip("PIL.Image")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
IDL_DIR = os.path.join(REPO, 'visualization', 'idl')
sys.path.insert(0, IDL_DIR)

import idl_mcsidc_stats          # noqa: E402
import idl_mcsidc_map            # noqa: E402
import idl_mcsidc_cli            # noqa: E402
import idl_mcsidc_animation      # noqa: E402

NY, NX = 30, 50
LON0, LAT0, DLON = -110.0, 30.0, 0.5
# 5 hourly frames: the last one has no object at all
TIMES = pd.date_range('2025-06-01T00:00', periods=5, freq='h')
START, END = '2025-06-01T00', '2025-06-01T04'
NTIMES = 6          # columns of the (tracks, times) arrays
# Rows of the statistics file (track number = row + 1): (class code, first step time, number of steps, row, column of the center)
TRACKS = [
    (2, '2025-06-01T00:00', 3, 8, 10),     # track 1: IDC, frames 0-2
    (1, '2025-05-31T22:00', 5, 20, 30),    # track 2: MCS, began 2 hours before the period, frames 0-2 are its steps 3-5
    (2, '2025-06-10T00:00', 2, 8, 40),     # track 3: IDC far outside the period
    (1, '2025-06-01T02:00', 2, 15, 15),    # track 4: MCS, frames 2-3
]
RADIUS = 3


#-----------------------------------------------------------------------
def make_track_stats(path):
    """Write an IDL-format statistics file of the TRACKS above."""
    ntracks = len(TRACKS)
    base_time = np.full((ntracks, NTIMES), np.datetime64('NaT'), dtype='datetime64[ns]')
    lon = np.full((ntracks, NTIMES), np.nan, dtype='float32')
    lat = np.full((ntracks, NTIMES), np.nan, dtype='float32')
    length = np.zeros(ntracks, dtype='float32')
    for i, (code, first, nsteps, row, col) in enumerate(TRACKS):
        for k in range(nsteps):
            base_time[i, k] = pd.Timestamp(first).to_datetime64() + np.timedelta64(k, 'h')
            lon[i, k] = LON0 + DLON * (col + 2 * k)
            lat[i, k] = LAT0 + DLON * row
        length[i] = nsteps
    xr.Dataset(
        {
            'tracks': (('tracks',), np.arange(ntracks, dtype='int32')),          # 0-based, as in the IDL files
            'base_time': (('tracks', 'times'), base_time),
            'length': (('tracks',), length),
            'meanlon': (('tracks', 'times'), lon),
            'meanlat': (('tracks', 'times'), lat),
            'mcsconvection_index': (('tracks',), np.array([t[0] for t in TRACKS], dtype='int16')),
        },
        attrs={'time_resolution_hour': np.float32(1.0)},
    ).to_netcdf(path)
    return path


def make_pixel_files(pixel_dir):
    """Write the mcstrack_YYYYMMDD_HHMM.nc files of the 5 frames (a disk of each alive track, 2 pixels east per hour)."""
    os.makedirs(pixel_dir, exist_ok=True)
    lon1d = LON0 + DLON * np.arange(NX)
    lat1d = LAT0 + DLON * np.arange(NY)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    iy, ix = np.ogrid[:NY, :NX]
    files = []
    for f, t in enumerate(TIMES):
        tn = np.full((NY, NX), np.nan, dtype='float32')
        tn_type = np.full((NY, NX), np.nan, dtype='float32')
        tb = np.full((NY, NX), 285.0, dtype='float32')
        refl = np.full((NY, NX), -9999.0, dtype='float32')
        for i, (code, first, nsteps, row, col) in enumerate(TRACKS):
            step = int((t - pd.Timestamp(first)) / pd.Timedelta(hours=1))
            if 0 <= step < nsteps:
                d2 = (iy - row) ** 2 + (ix - (col + 2 * step)) ** 2
                m = d2 <= RADIUS ** 2
                tn[m] = i + 1
                tn_type[m] = code
                tb[m] = 210.0
                # the echo covers the core of the mask only, so the shaded rim of an MCS mask shows on the reflectivity panel
                refl[d2 <= 1.5 ** 2] = 35.0
        xr.Dataset(
            {
                'tb': (('time', 'lat', 'lon'), tb[None]),
                'reflectivity': (('time', 'lat', 'lon'), refl[None]),
                'cloudtracknumber': (('time', 'lat', 'lon'), tn[None]),
                'cloudtracknumber_type': (('time', 'lat', 'lon'), tn_type[None]),
                'longitude': (('lat', 'lon'), lon2d),
                'latitude': (('lat', 'lon'), lat2d),
            },
            coords={'time': [t.to_datetime64()], 'lon': lon1d, 'lat': lat1d},
        ).to_netcdf(f"{pixel_dir}/mcstrack_{t:%Y%m%d_%H%M}.nc")
        files.append(f"{pixel_dir}/mcstrack_{t:%Y%m%d_%H%M}.nc")
    return files


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("idl_mcsidc")
    pixel_dir = str(root / '20250101_20251231')
    make_pixel_files(pixel_dir)
    stats = make_track_stats(str(root / 'robust_mcs_tracks_20250101_20251231.nc'))
    return {'pixel_dir': pixel_dir, 'stats': stats}


def run_cli(data, out, extra=(), period=(START, END)):
    """Run the command line (serial, no coastlines, small pictures); returns the sorted PNG files."""
    argv = ['-s', period[0], '-e', period[1], '--pixel_path', data['pixel_dir'], '--trackstats_file', data['stats'],
            '--output', str(out), '--draw_land', '0', '--dpi', '50', '--figsize_x', '6', '-p', '0'] + list(extra)
    idl_mcsidc_cli.main(argv)
    return sorted(glob.glob(f'{out}/*.png'))


def load(path):
    return np.asarray(Image.open(path).convert('RGB')).astype(int)


#-----------------------------------------------------------------------
def test_stats_reader_splits_the_classes_and_numbers_the_tracks_by_row(data):
    """MCS and IDC by mcsconvection_index, track number = row + 1, tracks that overlap the period only."""
    d = idl_mcsidc_stats.get_idl_mcsidc_track_stats(data['stats'], START, END, datetime.timedelta(hours=1))
    # track 3 is outside the period; track 2 began before it and is still selected
    assert list(d['mcs']['tracknumbers']) == [2, 4]
    assert list(d['idc']['tracknumbers']) == [1]
    assert d['mcs']['ntracks'] == 2 and d['idc']['ntracks'] == 1
    assert d['mcs']['time_res'] == 1.0
    # first and last step of track 2, and NaT / NaN after its last step
    assert d['mcs']['bt_first'][0] == np.datetime64('2025-05-31T22:00')
    assert d['mcs']['bt_last'][0] == np.datetime64('2025-06-01T02:00')
    assert np.isnat(d['mcs']['bt'][0, 5]) and np.isnan(d['mcs']['lon'][0, 5])
    # the class that is not asked for has no tracks
    d = idl_mcsidc_stats.get_idl_mcsidc_track_stats(data['stats'], START, END, datetime.timedelta(hours=1), classes=('mcs',))
    assert d['idc']['ntracks'] == 0 and d['mcs']['ntracks'] == 2


def test_stats_reader_period_after_all_tracks_is_empty(data):
    d = idl_mcsidc_stats.get_idl_mcsidc_track_stats(data['stats'], '2025-07-01T00', '2025-07-02T00', datetime.timedelta(hours=1))
    assert d['mcs']['ntracks'] == 0 and d['idc']['ntracks'] == 0
    assert d['mcs']['bt'].shape[0] == 0


def test_active_tracks_follow_the_time_of_the_frame(data):
    """A track is drawn from its first step until dt_thres after its last step."""
    d = idl_mcsidc_stats.get_idl_mcsidc_track_stats(data['stats'], START, END, datetime.timedelta(hours=1))
    mcs = d['mcs']       # track 2: 05-31T22 .. 06-01T02; track 4: 06-01T02 .. 03
    assert list(idl_mcsidc_map.active_tracks(mcs, np.datetime64('2025-06-01T00:00'))) == [0]
    assert list(idl_mcsidc_map.active_tracks(mcs, np.datetime64('2025-06-01T03:00'))) == [0, 1]    # track 2 ended 1 hour before
    assert list(idl_mcsidc_map.active_tracks(mcs, np.datetime64('2025-06-01T04:00'))) == [1]
    lon, lat = idl_mcsidc_map.track_positions(mcs, 0, np.datetime64('2025-06-01T00:00'))
    assert len(lon) == 3 and len(lat) == 3          # its steps at 22, 23 and 00 UTC


def test_work_for_time_loop_splits_the_mask_by_class(data, tmp_path, monkeypatch):
    """The MCS outline has only MCS track numbers and the IDC outline only IDC ones (cloudtracknumber_type)."""
    import matplotlib.pyplot as plt
    seen = {}

    def capture(pixel_dict, plot_info, map_info, track_dict):
        seen.update(pixel_dict)
        return plt.figure()
    monkeypatch.setattr(idl_mcsidc_map, 'plot_map', capture)
    track_dict = idl_mcsidc_stats.get_idl_mcsidc_track_stats(data['stats'], START, END, datetime.timedelta(hours=1))
    plot_info = {'panels': 2, 'figdir': str(tmp_path) + '/', 'figbasename': 'x_', 'mcs_perim_width': 6, 'idc_perim_width': 1}
    idl_mcsidc_map.work_for_time_loop(glob.glob(f"{data['pixel_dir']}/mcstrack_20250601_0200.nc")[0], track_dict,
                                      {'map_extent': None}, plot_info, {}, 0)
    # frame 02 UTC: IDC track 1 (its 3rd step), MCS track 2 (its 5th step) and MCS track 4 (its 1st step); track 3 is not alive
    assert set(np.unique(seen['mcs_perim'])) == {0, 2, 4}
    assert set(np.unique(seen['idc_perim'])) == {0, 1}
    assert sorted(seen['mcs_numbers']['ids']) == [2, 4]
    # the mask that is shaded on the reflectivity panel has the MCS pixels only (the IDC track 1 is not in it)
    shaded = seen['mcs_mask'][np.isfinite(seen['mcs_mask'])]
    assert set(np.unique(shaded)) == {2.0, 4.0} and len(shaded) > 0
    # the thick MCS outline has more pixels than the thin IDC one has per object (width 6 against 1)
    assert (seen['mcs_perim'] == 2).sum() > 0 and (seen['idc_perim'] == 1).sum() > 0
    assert np.isfinite(seen['mcs_numbers']['lon']).all()


#-----------------------------------------------------------------------
def test_command_line_makes_one_png_per_file(data, tmp_path):
    files = run_cli(data, tmp_path / 'two')
    assert [os.path.basename(f) for f in files] == [f'idl_mcsidc_{t:%Y%m%d_%H%M%S}.png' for t in TIMES]
    assert all(os.path.getsize(f) > 2000 for f in files)


def test_one_panel_and_both_layouts_and_without_idc(data, tmp_path):
    two = load(run_cli(data, tmp_path / 'a', [], period=('2025-06-01T01', '2025-06-01T01'))[0])
    left_right = load(run_cli(data, tmp_path / 'b', ['--layout', 'left_right'], period=('2025-06-01T01', '2025-06-01T01'))[0])
    one = load(run_cli(data, tmp_path / 'c', ['--panels', '1'], period=('2025-06-01T01', '2025-06-01T01'))[0])
    # the figures have different shapes: stacked panels are taller than side by side, and 1 panel is smaller than 2
    assert two.shape[0] > left_right.shape[0]
    assert one.shape[0] * one.shape[1] < two.shape[0] * two.shape[1]
    # --show_idc 0 draws fewer dark pixels than with the IDC (the thin outlines and paths are black)
    no_idc = load(run_cli(data, tmp_path / 'd', ['--show_idc', '0'], period=('2025-06-01T01', '2025-06-01T01'))[0])
    assert two.shape == no_idc.shape
    assert (no_idc.sum(axis=2) < 60).sum() < (two.sum(axis=2) < 60).sum()


def test_skip_empty_drops_the_frame_without_objects(data, tmp_path):
    assert len(run_cli(data, tmp_path / 'all')) == 5
    files = run_cli(data, tmp_path / 'skip', ['--skip_empty', '1'])
    assert [os.path.basename(f)[-10:-4] for f in files] == ['000000', '010000', '020000', '030000']


def count_color(img, rgb, tol=40):
    """Number of pixels within tol (per channel) of a color."""
    return int((np.abs(img - np.array(rgb)).max(axis=2) <= tol).sum())


PERIOD_01 = ('2025-06-01T01', '2025-06-01T01')       # frame 01 UTC: IDC track 1 and MCS track 2 are alive


def test_the_mcs_outline_is_magenta_and_its_width_and_color_are_options(data, tmp_path):
    """The MCS outline of the Tb panel is magenta (as in the Tb + precipitation maps); --mcs_perim_width makes it thicker and
    --mcs_perim_color changes it. No legend and no IDC, so the outline is the only magenta thing in the maps."""
    base = ['--show_legend', '0', '--show_idc', '0']
    magenta = (255, 0, 255)
    thin = load(run_cli(data, tmp_path / 't1', base + ['--mcs_perim_width', '1'], PERIOD_01)[0])
    thick = load(run_cli(data, tmp_path / 't2', base + ['--mcs_perim_width', '8'], PERIOD_01)[0])
    blue = load(run_cli(data, tmp_path / 't3', base + ['--mcs_perim_width', '8', '--mcs_perim_color', 'blue'], PERIOD_01)[0])
    assert count_color(thick, magenta) > count_color(thin, magenta) > 0
    assert count_color(blue, magenta) < count_color(thick, magenta)


def test_the_mcs_paths_are_purple_and_track_color_is_an_option(data, tmp_path):
    """The MCS track path and its initiation circle are purple (as in the Tb + precipitation maps); --track_color changes them."""
    base = ['--show_legend', '0', '--show_idc', '0']
    purple = (128, 0, 128)
    default = load(run_cli(data, tmp_path / 'p1', base, PERIOD_01)[0])
    green = load(run_cli(data, tmp_path / 'p2', base + ['--track_color', 'green'], PERIOD_01)[0])
    assert count_color(default, purple, tol=20) > count_color(green, purple, tol=20)


def test_the_reflectivity_panel_shades_the_mcs_mask_by_track_number(data, tmp_path):
    """The MCS cloud-shield mask is shaded with the colormap cet_g_bw_minc_minl (70 % opaque) around the echo; the first of the 2 MCS
    tracks of the period has the first color of the colormap. The IDC are not shaded."""
    import colormaps
    first = np.array(colormaps.cet_g_bw_minc_minl(0.0)[:3]) * 255
    shaded = (0.7 * first + 0.3 * 255).round()               # 70 % of the color over the white of the map
    # the whole period has both MCS tracks (2 and 4), so MCS track 2 has the first color; frame 01 UTC is the second file
    files = run_cli(data, tmp_path / 's1', ['--show_legend', '0', '--show_idc', '0'])
    assert files[1].endswith('20250601_010000.png')
    assert count_color(load(files[1]), shaded, tol=12) > 0
    # not drawn when the MCS is not in the period: a period after the end of all tracks has no MCS to shade
    assert count_color(load(run_cli(data, tmp_path / 's2', ['--show_legend', '0', '--show_idc', '0'],
                                    ('2025-06-01T04', '2025-06-01T04'))[0]), shaded, tol=12) == 0


def test_mask_levels_give_every_mcs_its_own_color():
    """One interval per MCS track number, so BoundaryNorm gives each MCS another color (the numbers are far apart among the IDC)."""
    import matplotlib as mpl
    levels = idl_mcsidc_map.mask_levels([4, 2, 2])
    assert list(levels) == [1.5, 3.0, 4.5]
    norm = mpl.colors.BoundaryNorm(levels, ncolors=256, clip=True)
    assert norm(2) != norm(4)
    assert list(idl_mcsidc_map.mask_levels([7])) == [6.5, 7.5]
    assert list(idl_mcsidc_map.mask_levels([])) == [0.5, 1.5]
    # numbers that are far apart still get distinct, evenly spread colors
    far = idl_mcsidc_map.mask_levels([19194, 19330, 19442, 19815])
    norm = mpl.colors.BoundaryNorm(far, ncolors=256, clip=True)
    assert len({int(norm(n)) for n in (19194, 19330, 19442, 19815)}) == 4


def test_more_mcs_than_colors_of_the_colormap(data, tmp_path, monkeypatch):
    """A long period can have more than 256 MCS (the number of colors of the colormap): the map is drawn all the same."""
    monkeypatch.setattr(idl_mcsidc_map, 'mask_levels', lambda tracknumbers: np.arange(0.5, 401.5))
    assert len(run_cli(data, tmp_path / 'many')) == len(TIMES)


def test_default_look_is_the_tb_pf_look_of_pyflextrkr(data, tmp_path, monkeypatch):
    """magenta MCS outline, purple track paths, MCS masks shaded with cet_g_bw_minc_minl (70 %), one color level per MCS track."""
    seen = {}
    monkeypatch.setattr(idl_mcsidc_cli, 'run_frames', lambda work, files, tracks, map_info, plot_info, config, **kw: seen.update(
        plot_info=plot_info, tracks=tracks))
    run_cli(data, tmp_path / 'look')
    plot_info = seen['plot_info']
    assert plot_info['mcs_perim_color'] == 'magenta' and plot_info['trackpath_color'] == 'purple'
    assert plot_info['cmaps']['tn_cmap'].name == 'cet_g_bw_minc_minl' and plot_info['tn_alpha'] == 0.7
    assert list(plot_info['levels']['tn_levels']) == [1.5, 3.0, 4.5]            # the MCS tracks 2 and 4
    assert plot_info['titles']['var2_title'] == '(b) Radar Reflectivity (Tracked MCSs Shaded)'
    # the options of the command line replace the defaults
    run_cli(data, tmp_path / 'look2', ['--mcs_perim_color', 'cyan', '--track_color', 'k'])
    assert seen['plot_info']['mcs_perim_color'] == 'cyan' and seen['plot_info']['trackpath_color'] == 'k'


def test_parallel_run_makes_the_same_pictures_as_serial(data, tmp_path):
    """-p 1: the Dask workers import idl_mcsidc_map by name (it is in this folder, not in the package), get the tracks once and
    make the same PNG files as the serial loop."""
    pytest.importorskip("distributed")
    serial = run_cli(data, tmp_path / 'serial', ['--skip_empty', '1'])
    parallel = run_cli(data, tmp_path / 'parallel', ['--skip_empty', '1', '-p', '1', '--workers', '2'])
    assert [os.path.basename(f) for f in parallel] == [os.path.basename(f) for f in serial] and len(serial) == 4
    for a, b in zip(serial, parallel):
        assert np.array_equal(load(a), load(b)), os.path.basename(a)


def test_missing_files_arguments_and_period_fail_with_a_message(data, tmp_path, capsys):
    base = ['-s', START, '-e', END, '--output', str(tmp_path / 'e')]
    # without the folder of the pixel-level files and the statistics file (there is no config file to find them in)
    with pytest.raises(SystemExit):
        idl_mcsidc_cli.main(base)
    assert '--pixel_path is required' in capsys.readouterr().err
    # a period without files
    with pytest.raises(SystemExit) as err:
        idl_mcsidc_cli.main(base + ['--pixel_path', data['pixel_dir'], '--trackstats_file', data['stats'], '-s', '2024-01-01T00', '-e', '2024-01-01T05'])
    assert 'No pixel-level files' in str(err.value)


#-----------------------------------------------------------------------
def test_animation_parameters_make_the_plot_options(tmp_path):
    p = idl_mcsidc_animation.complete_parameters({
        'start_date': '2025-05-18T00', 'end_date': '2025-05-21T23', 'pixel_path': '/p', 'trackstats_file': '/s.nc',
        'fig_root': str(tmp_path), 'plot_type': '1panel', 'layout': 'left_right', 'show_track_numbers': [True, False],
    })
    assert p['panels'] == 1
    assert p['figdir'] == f"{tmp_path}/quicklooks_idl_mcsidc_1panel/2025/"
    assert p['animation_dir'] == f"{tmp_path}/animations_idl_mcsidc_1panel/"
    options = idl_mcsidc_animation.plot_options(p)
    assert options['panels'] == 1 and options['layout'] is None and options['show_track_numbers'] == [True]
    assert options['pixel_path'] == '/p' and options['trackstats_file'] == '/s.nc'
    # folders given without the slash at the end get it: the mp4 is {animation_dir}{name}.mp4, so without it the file would be
    # written next to the folder with the folder name as a prefix (found by the timing run of the monthly Slurm task)
    q = idl_mcsidc_animation.complete_parameters({
        'start_date': '2025-03-01T00', 'end_date': '2025-03-02T23', 'pixel_path': '/p', 'trackstats_file': '/s.nc',
        'figdir': '/x/frames', 'animation_dir': '/x/mp4',
    })
    assert q['figdir'] == '/x/frames/' and q['animation_dir'] == '/x/mp4/'
    assert idl_mcsidc_animation.complete_parameters({**{k: q[k] for k in ('start_date', 'end_date', 'pixel_path', 'trackstats_file')},
                                                     'figdir': '/x/frames///', 'animation_dir': '/x/mp4/'})['animation_dir'] == '/x/mp4/'
    # the files and the output folders have to be given: the data folders are read-only
    with pytest.raises(ValueError, match='fig_root'):
        idl_mcsidc_animation.complete_parameters({'start_date': 'a', 'end_date': 'b', 'pixel_path': '/p', 'trackstats_file': '/s'})
    with pytest.raises(ValueError, match='pixel_path'):
        idl_mcsidc_animation.complete_parameters({'start_date': 'a', 'end_date': 'b', 'fig_root': '/x'})


def test_wrapper_parameters_are_all_parameters_of_the_animation():
    """Every variable of the wrapper script is a parameter in DEFAULTS (a typo would be silently ignored otherwise)."""
    tree = ast.parse(open(os.path.join(IDL_DIR, 'make_idl_mcsidc_animation_mrms.py'), encoding='utf-8').read())
    names = [t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)]
    unknown = [n for n in names if not n.startswith('_') and n not in idl_mcsidc_animation.DEFAULTS]
    assert unknown == []


#-----------------------------------------------------------------------
@pytest.mark.parametrize("name", ['plot_idl_mcsidc_tracks.py', 'make_idl_mcsidc_animation_mrms.py'])
def test_entry_scripts_use_static_imports_only(name):
    """No sys.path edits, no subprocess, no importlib / dynamic import; the modules they import are in the same folder."""
    path = os.path.join(IDL_DIR, name)
    tree = ast.parse(open(path, encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not ({a.name.split('.')[0] for a in node.names} & {'subprocess', 'importlib', 'runpy'}), path
        if isinstance(node, ast.ImportFrom):
            assert node.module.split('.')[0] not in {'subprocess', 'importlib', 'runpy'}, path
            if node.module.startswith('idl_'):
                # a module of this folder, and the name that is imported exists in it
                assert os.path.isfile(os.path.join(IDL_DIR, node.module + '.py')), f"{path}: {node.module}"
                module = sys.modules[node.module]
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{path}: {node.module} has no {alias.name}"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            assert not (getattr(node.value.value, 'id', None) == 'sys' and node.value.attr == 'path'), f"{path}: sys.path edit"
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) in ('__import__', 'exec', 'eval'):
            pytest.fail(f"{path}: dynamic import / exec")


def test_the_new_files_do_not_edit_the_pyflextrkr_visualization_package():
    """The IDL maps are standalone: nothing of pyflextrkr/visualization imports from visualization/idl."""
    package = os.path.join(REPO, 'pyflextrkr', 'visualization')
    for path in glob.glob(os.path.join(package, '*.py')):
        text = open(path, encoding='utf-8').read()
        assert 'idl_mcsidc' not in text, path
