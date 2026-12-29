"""
Tests of workflows/mcs_idc_conus: the configs and jobs that generate_mcs_idc_year_jobs.py writes, and the averaging of regrid_mrms_linearz.py.
Nothing is submitted, and no real data is needed.
"""
import glob
import importlib.util
import os
import shutil
import subprocess
import sys

import netCDF4
import numpy as np
import pytest
import yaml

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'workflows', 'mcs_idc_conus')


def load(name):
    """Import a script of the workflow folder."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(FOLDER, f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def generate(tmp_path, monkeypatch):
    """generate(argv) -> {file name: text} of the configs and jobs, for an input folder with 3 MRMS hours and one GridRad month."""
    (tmp_path / 'in' / 'MRMS_radar' / '202107').mkdir(parents=True)
    (tmp_path / 'in' / 'Gridradv4.2' / '201004').mkdir(parents=True)
    for h in range(3):
        (tmp_path / 'in' / 'MRMS_radar' / '202107' / f'MRMS_3d_20210701T{h:02d}0000Z.nc').touch()
    module = load('generate_mcs_idc_year_jobs')

    def _generate(argv):
        monkeypatch.setattr(sys, 'argv', ['x', '--root', str(tmp_path / 'out'), '--input-dir', str(tmp_path / 'in'), '--account', 'm0000'] + argv)
        module.main()
        return {os.path.basename(f): open(f).read() for f in glob.glob(f'{tmp_path}/out/*/*.*')}
    return _generate


def check_bash(text):
    """The job is valid bash."""
    if shutil.which('bash'):
        subprocess.run(['bash', '-n'], input=text, text=True, check=True)


def test_one_node_job_of_a_gridrad_year(generate, tmp_path):
    files = generate(['--sources', 'gridrad_v4', '--years', '2010'])
    config, job = yaml.safe_load(files['config_gridrad_v4_2010.yml']), files['job_gridrad_v4_2010.sh']
    assert config['run_parallel'] == 1 and (str(config['startdate']), str(config['enddate'])) == ('20100401.0000', '20100430.2300')
    assert config['input_sources']['radar']['path'] == f'{tmp_path}/in/Gridradv4.2/'
    assert '--nodes=1' in job and 'dask-scheduler' not in job and 'regrid' not in job
    # The job runs the code of this repository
    script = [w for w in job.split() if w.endswith('run_mcs_tbpf_unified.py')][0]
    assert os.path.exists(script)
    check_bash(job)


def test_two_node_job_with_the_linear_z_regridding(generate):
    files = generate(['--sources', 'mrms', '--period', '20210701.0000', '20210701.0300', '--nodes', '2', '--radar-dir', '/linear/MRMS_radar', '--regrid-mrms'])
    config, job = yaml.safe_load(files['config_mrms_20210701.yml']), files['job_mrms_20210701.sh']
    assert config['run_parallel'] == 2 and config['input_sources']['radar']['path'] == '/linear/MRMS_radar/'
    # The regridding comes first; the tracking waits for the 3 hours that exist
    assert '2021070100 2021070103 /linear/MRMS_radar --processes 30' in job and '[ $n -ge 3 ]' in job
    # Only the hours of the period are counted
    assert '$1 >= 2021070100 && $1 <= 2021070103' in job
    assert job.index('regrid_mrms_linearz.py') < job.index('$bin/dask-scheduler') < job.index('run_mcs_tbpf_unified.py')
    assert '--worker-port \\$((21000 + SLURM_LOCALID))' in job
    check_bash(job)


@pytest.mark.parametrize('argv', [
    ['--sources', 'mrms', '--regrid-mrms', '--nodes', '2'],                                  # no output folder
    ['--sources', 'mrms', '--regrid-mrms', '--radar-dir', '/x'],                             # one node
    ['--sources', 'gridrad_v4', '--regrid-mrms', '--radar-dir', '/x', '--nodes', '2'],       # not MRMS
    ['--sources', 'mrms', 'gridrad_v4', '--radar-dir', '/x']])                               # one folder for two data sets
def test_options_that_do_not_fit_together(generate, argv):
    with pytest.raises(SystemExit):
        generate(argv + ['--years', '2021'])


def test_regridding_averages_in_linear_z(tmp_path):
    """One output cell from 4 native cells: no echo is Z = 0, and cells that are not observed are left out."""
    module = load('regrid_mrms_linearz')
    path = str(tmp_path / 'native.nc')
    # Levels 1 km: 40 and 20 dBZ and two cells without echo; 2 km: 40 dBZ, 20 dBZ, not observed (2 x); 3 km: nothing observed; 4 km: no echo
    values = [[400, 200, -990, -990], [400, 200, -9990, -9990], [-9990] * 4, [-990] * 4]
    with netCDF4.Dataset(path, 'w') as d:
        for name, size in (('time', 1), ('heightAboveSea', 4), ('lat', 2), ('lon', 2)):
            d.createDimension(name, size)
        d.createVariable('heightAboveSea', 'f4', ('heightAboveSea',))[:] = [1000, 2000, 3000, 4000]
        d.createVariable('MergedReflectivityQC', 'i2', ('time', 'heightAboveSea', 'lat', 'lon'))[0] = np.array(values).reshape(4, 2, 2)
    module.W.update(nlat=1, nlon=1, blocks=[(0, module.csr_matrix(np.full((1, 4), 0.25)))])
    out = module.regrid(path, 'linear')[0][:, 0, 0]
    assert out[0] == pytest.approx(10 * np.log10((1e4 + 1e2) / 4), abs=0.06)
    assert out[1] == pytest.approx(10 * np.log10((1e4 + 1e2) / 2), abs=0.06)
    assert out[2] > 1e36 and out[3] == module.NOECHO


def test_regridding_fails_if_an_hour_has_no_file(tmp_path, monkeypatch):
    """The exit code is 1 if an hour could not be made, and 0 if all the files exist."""
    module = load('regrid_mrms_linearz')
    monkeypatch.setattr(module, 'load_weights', lambda: None)
    monkeypatch.setitem(sys.modules, 'regrid_mrms_linearz', module)      # the worker processes find the function by this name
    monkeypatch.setattr(sys, 'argv', ['x', '2021070100', '2021070101', str(tmp_path), '--combined', str(tmp_path / 'none_%Y%m%d%H.nc'), '--processes', '1'])
    (tmp_path / '202107').mkdir()
    (tmp_path / '202107' / 'MRMS_3d_20210701T000000Z.nc').touch()
    with pytest.raises(SystemExit) as stop:
        module.main()
    assert stop.value.code == 1
    (tmp_path / '202107' / 'MRMS_3d_20210701T010000Z.nc').touch()
    module.main()


def has_bash4():
    """True if bash is version 4 or later: settings.sh uses associative arrays, which the bash 3.2 of macOS does not have."""
    return bool(shutil.which('bash')) and subprocess.run(['bash', '-c', '[ "${BASH_VERSINFO[0]}" -ge 4 ]']).returncode == 0


@pytest.mark.skipif(not (has_bash4() and shutil.which('rsync')), reason='needs bash 4 or later and rsync')
def test_copy_needs_configs_and_sets_the_root_path(tmp_path):
    """copy_to_cfs.sh stops without a config; with one the copy has the new root_path and tracking/ is left out."""
    out = tmp_path / 'run' / 'mrms' / '2021'
    for name in ('stats', 'tracking'):
        (out / name).mkdir(parents=True)
        (out / name / 'file.nc').write_text(name)
    (tmp_path / 'run' / 'config').mkdir()
    env = dict(os.environ, RUN=str(tmp_path / 'run'), PROD=str(tmp_path / 'prod'), WORK=str(tmp_path / 'work'))
    copy = lambda: subprocess.run(['bash', os.path.join(FOLDER, 'copy_to_cfs.sh'), 'mrms'], env=env, capture_output=True, text=True)
    result = copy()
    assert result.returncode == 1 and 'no config' in result.stdout
    (tmp_path / 'run' / 'config' / 'config_mrms_2021.yml').write_text("root_path: '/old/'\n")
    result = copy()
    assert result.returncode == 0, result.stdout + result.stderr
    assert yaml.safe_load((tmp_path / 'prod' / 'config' / 'config_mrms_2021.yml').read_text())['root_path'] == f'{tmp_path}/prod/MRMS/2021/'
    assert (tmp_path / 'prod' / 'MRMS' / '2021' / 'stats' / 'file.nc').exists() and not (tmp_path / 'prod' / 'MRMS' / '2021' / 'tracking').exists()
