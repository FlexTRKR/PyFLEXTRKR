"""
Tests of pyflextrkr/dask_worker_imports.py: the workers of a LocalCluster (separate processes) have the modules imported before their first task,
also a worker started after the registration (a restart by its nanny); a serial run (client None) is a no-op.
"""
import sys

import pytest

distributed = pytest.importorskip("distributed")
from distributed import Client, LocalCluster  # noqa: E402

from pyflextrkr.dask_worker_imports import DEFAULT_MODULES, PreloadImports, preload_worker_imports  # noqa: E402

# A standard-library module that a fresh Dask worker does not import by itself
PROBE = "colorsys"


def imported(name):
    """
    Whether a module is imported in this process.

    Args:
        name: str
            Module name.

    Returns:
        bool
    """
    return name in sys.modules


@pytest.fixture
def client():
    """A LocalCluster of two worker processes and its client."""
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None)
    c = Client(cluster)
    yield c
    c.close()
    cluster.close()


def test_the_default_modules_are_dask_array_and_xarray():
    assert DEFAULT_MODULES == ("dask.array", "xarray")
    assert PreloadImports().modules == DEFAULT_MODULES


def test_the_connected_workers_import_the_modules(client):
    # Not imported before the registration, imported on every worker after it
    assert not any(client.run(imported, PROBE).values())
    preload_worker_imports(client, modules=(PROBE,))
    assert all(client.run(imported, PROBE).values())


def test_a_restarted_worker_imports_them_before_its_first_task(client):
    preload_worker_imports(client, modules=(PROBE,))
    # restart: new worker processes; the scheduler sets the plugin up on them when they register
    client.restart()
    client.wait_for_workers(2)
    assert all(client.run(imported, PROBE).values())
    assert client.submit(imported, PROBE, pure=False).result()


def test_no_client_does_nothing():
    assert preload_worker_imports(None) is None
