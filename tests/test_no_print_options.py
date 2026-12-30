"""
No module sets np.set_printoptions(threshold=np.inf).

With that setting, every text made from an array has all of its values. Dask puts a whole message buffer into the text of an error that it catches
itself (distributed.protocol.utils.merge_memoryviews), so the main process of a run stopped for hours when a step received large arrays from the
workers: the monthly maps of 2021 never got past the second month.
"""
import glob
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_no_module_prints_whole_arrays():
    files = glob.glob(os.path.join(REPO, 'pyflextrkr', '*.py')) + glob.glob(os.path.join(REPO, 'runscripts', '**', '*.py'), recursive=True)
    assert len(files) > 50
    bad = [os.path.relpath(f, REPO) for f in files if 'set_printoptions' in open(f, encoding='utf-8').read()]
    assert not bad, f'np.set_printoptions is set in {bad}'
