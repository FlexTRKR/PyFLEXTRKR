"""
Tests of the Slurm task generator for the monthly animations of the IDL FLEXTRKR US MCS-IDC tracking
(visualization/idl/make_idl_mcsidc_slurm_tasks.py): the months of the periods, the run folder and statistics file of each month,
the task lines, the job array script, and the messages when the data do not fit. This is for the IDL FLEXTRKR files only.

Only the standard library is used (no cartopy, no data): a synthetic data root with two run periods, as in MCS_IDC_MRMS:
20250101_20251231/ and 20260101_20260930/ with a few mcstrack_YYYYMMDD_HHMM.nc files (empty), and stats_linkpf/robust_mcs_tracks_<run>.nc.
"""
import os
import shlex
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
IDL_DIR = os.path.join(REPO, 'visualization', 'idl')
sys.path.insert(0, IDL_DIR)

import make_idl_mcsidc_slurm_tasks as G      # noqa: E402

RUNS = ['20250101_20251231', '20260101_20260930']
PERIODS = ['--periods', '2025-03', '2025-09', '--periods', '2026-03', '2026-09']


@pytest.fixture
def root(tmp_path):
    """A data root with the two run periods: the statistics files, and for March 2025 and September 2026 a few pixel-level files."""
    for run in RUNS:
        os.makedirs(tmp_path / run)
        os.makedirs(tmp_path / 'stats_linkpf', exist_ok=True)
        (tmp_path / 'stats_linkpf' / f'robust_mcs_tracks_{run}.nc').write_bytes(b'')
    for name in ('mcstrack_20250301_0000.nc', 'mcstrack_20250301_0100.nc'):
        (tmp_path / RUNS[0] / name).write_bytes(b'')
    (tmp_path / RUNS[1] / 'mcstrack_20260901_0000.nc').write_bytes(b'')
    return tmp_path


def generate(root, tmp_path, extra=(), periods=PERIODS):
    """Run the generator; returns the lines of the task list and the text of the Slurm script."""
    out = tmp_path / 'out'
    G.main([str(root)] + list(periods) + ['--frames_root', str(tmp_path / 'frames'), '--output_dir', str(out),
                                           '--python', '/env/bin/python'] + list(extra))
    return (out / 'tasklist_idl_mcsidc_monthly.txt').read_text().splitlines(), (out / 'slurm.submit_idl_mcsidc_monthly.sh').read_text()


#-----------------------------------------------------------------------
def test_the_periods_of_the_request_are_14_months():
    months = G.months_of([['2025-03', '2025-09'], ['2026-03', '2026-09']])
    assert len(months) == 14 and months[0] == (2025, 3) and months[6] == (2025, 9) and months[7] == (2026, 3) and months[-1] == (2026, 9)


def test_a_period_can_cross_a_year_and_is_sorted():
    assert G.months_of([['2025-11', '2026-02']]) == [(2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    assert G.months_of([['2026-03', '2026-03'], ['2025-03', '2025-03']]) == [(2025, 3), (2026, 3)]


@pytest.mark.parametrize("periods", [[['2025-09', '2025-03']], [['2025-03', '2025-05'], ['2025-05', '2025-06']], [['2025-13', '2025-14']], [['2025/03', '2025-04']]])
def test_wrong_periods_stop_with_a_message(periods):
    with pytest.raises(SystemExit) as err:
        G.months_of(periods)
    assert 'ERROR' in str(err.value)


def test_a_month_runs_from_the_first_00_to_the_last_day_23():
    assert G.month_period(2025, 3) == ('2025-03-01T00', '2025-03-31T23', '2025-03-01', '2025-03-31')
    assert G.month_period(2025, 9)[1] == '2025-09-30T23'
    assert G.month_period(2024, 2)[1] == '2024-02-29T23'        # leap year
    assert G.month_period(2025, 2)[1] == '2025-02-28T23'


#-----------------------------------------------------------------------
def test_the_run_folder_and_statistics_of_a_month_and_its_files(root):
    pixel_path, stats, n_files = G.find_run(str(root), 2025, 3)
    assert pixel_path == str(root / RUNS[0]) and stats == str(root / 'stats_linkpf' / f'robust_mcs_tracks_{RUNS[0]}.nc') and n_files == 2
    pixel_path, stats, n_files = G.find_run(str(root), 2026, 9)
    assert pixel_path == str(root / RUNS[1]) and stats.endswith(f'robust_mcs_tracks_{RUNS[1]}.nc') and n_files == 1


def test_a_month_outside_every_run_stops(root):
    # the 2026 run ends on 30 September: October 2026 and the year 2024 have no folder
    for year, month in ((2026, 10), (2024, 6)):
        with pytest.raises(SystemExit) as err:
            G.find_run(str(root), year, month)
        assert 'no run period' in str(err.value)


def test_two_runs_that_cover_a_month_stop(root):
    os.makedirs(root / '20250301_20250331')
    with pytest.raises(SystemExit) as err:
        G.find_run(str(root), 2025, 3)
    assert 'more than one run period' in str(err.value)


def test_a_missing_statistics_file_stops(root):
    os.remove(root / 'stats_linkpf' / f'robust_mcs_tracks_{RUNS[1]}.nc')
    with pytest.raises(SystemExit) as err:
        G.find_run(str(root), 2026, 5)
    assert 'statistics file' in str(err.value)


#-----------------------------------------------------------------------
def test_one_task_per_month_with_the_files_of_its_run(root, tmp_path, capsys):
    lines, _ = generate(root, tmp_path)
    assert len(lines) == 14
    # March 2025: the 2025 run, the whole month, the mp4 test; September 2026: the 2026 run
    first, last = shlex.split(lines[0]), shlex.split(lines[-1])
    assert first[0] == '/env/bin/python' and first[1] == G.WRAPPER and first[-4:-1] == ['&&', 'test', '-s'] and first[-1].endswith('.mp4')
    assert 'start_date=2025-03-01T00' in first and 'end_date=2025-03-31T23' in first
    assert f'pixel_path={root}/{RUNS[0]}' in first and f'trackstats_file={root}/stats_linkpf/robust_mcs_tracks_{RUNS[0]}.nc' in first
    assert 'start_date=2026-09-01T00' in last and 'end_date=2026-09-30T23' in last and f'pixel_path={root}/{RUNS[1]}' in last
    assert all('n_workers=128' in shlex.split(l) and 'plot_type=2panel' in shlex.split(l) for l in lines)
    # the wrapper names the mp4 of a period idl_mcsidc_<first day>_<last day>.mp4 in animation_dir
    assert first[-1] == f"{tmp_path}/frames/animations_idl_mcsidc_2panel/idl_mcsidc_2025-03-01_2025-03-31.mp4"
    assert f"animation_dir={tmp_path}/frames/animations_idl_mcsidc_2panel" in first and f'fig_root={tmp_path}/frames' in first
    # the files found are listed for each month, with the hourly files that are missing
    assert '2025-03' in capsys.readouterr().out


def test_the_mp4_folder_the_plot_type_and_the_workers_are_options(root, tmp_path):
    lines, _ = generate(root, tmp_path, ['--mp4_dir', '/cfs/mp4/', '--plot_type', '1panel', '--workers', '64'])
    first = shlex.split(lines[0])
    assert 'animation_dir=/cfs/mp4' in first and 'plot_type=1panel' in first and 'n_workers=64' in first
    assert first[-1] == '/cfs/mp4/idl_mcsidc_2025-03-01_2025-03-31.mp4'
    # the frames stay in the frames root
    assert f'fig_root={tmp_path}/frames' in first


def test_the_mp4_name_is_the_one_the_wrapper_makes():
    """idl_mcsidc_animation.main: {animation_dir}{fig_basename}{first day}_{last day}.mp4 with fig_basename 'idl_mcsidc_'."""
    source = open(os.path.join(IDL_DIR, 'idl_mcsidc_animation.py'), encoding='utf-8').read()
    assert "fig_basename='idl_mcsidc_'" in source
    assert 'animation_name = f"{p[\'animation_dir\']}{p[\'fig_basename\']}{start_date_str}_{end_date_str}"' in source
    assert G.FIG_BASENAME == 'idl_mcsidc_'


#-----------------------------------------------------------------------
def test_the_slurm_script_has_the_account_the_array_and_the_task_line(root, tmp_path):
    lines, script = generate(root, tmp_path, ['--account', 'm2637', '--qos', 'regular', '--constraint', 'cpu', '--time', '01:00:00'])
    assert script.startswith('#!/bin/bash\n')
    for expected in ('#SBATCH -J idl_mcsidc_monthly', '#SBATCH -A m2637', '#SBATCH -q regular', '#SBATCH -t 01:00:00', '#SBATCH -C cpu',
                     '#SBATCH -N 1', '#SBATCH --exclusive', '#SBATCH --array=1-14', 'ulimit -n 32000', 'export OMP_NUM_THREADS=1',
                     'eval "$LINE"', 'exit $STATUS'):
        assert expected in script, expected
    # the line of this job of the array is read from the task list; the log folder exists (a job without it fails silently)
    assert f'sed -n "$SLURM_ARRAY_TASK_ID"p {tmp_path}/out/tasklist_idl_mcsidc_monthly.txt' in script
    assert f'#SBATCH --output={tmp_path}/out/logs/log_%x_%A_%a.log' in script and (tmp_path / 'out' / 'logs').is_dir()


def test_only_the_cluster_options_that_were_given_are_written(root, tmp_path):
    _, script = generate(root, tmp_path)
    for flag in ('#SBATCH -A', '#SBATCH -q', '#SBATCH -C', '--mail-user'):
        assert flag not in script
    assert '#SBATCH -t 01:00:00' in script                 # the time has a default
    _, script = generate(root, tmp_path, ['--mail_user', 'me@example.org'])
    assert '#SBATCH --mail-user=me@example.org' in script and '--mail-type=END,FAIL' in script


def test_the_script_is_valid_bash_and_runs_the_line_of_its_task(root, tmp_path):
    """bash -n of the script, and a run with a stand-in task list: the job index picks the line and its status is the job status."""
    import subprocess
    _, script = generate(root, tmp_path)
    path = tmp_path / 'out' / 'slurm.submit_idl_mcsidc_monthly.sh'
    assert subprocess.run(['bash', '-n', str(path)]).returncode == 0
    # replace the task list by 2 stand-in lines (success, failure) and run the body for each task number
    tasks = tmp_path / 'out' / 'tasklist_idl_mcsidc_monthly.txt'
    tasks.write_text('true && echo first\nfalse && echo second\n')
    env = dict(os.environ)
    ok = subprocess.run(['bash', str(path)], env=dict(env, SLURM_ARRAY_TASK_ID='1'), capture_output=True, text=True)
    bad = subprocess.run(['bash', str(path)], env=dict(env, SLURM_ARRAY_TASK_ID='2'), capture_output=True, text=True)
    assert ok.returncode == 0 and 'first' in ok.stdout
    assert bad.returncode != 0
