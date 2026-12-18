"""
Import modules on every Dask worker before it runs a task.

Why: a worker unpacks a task (pickle by reference: it imports the step module, which imports xarray) in its event-loop thread while its executor
thread may be running an earlier task that opens a file with chunks (xarray then imports ``dask.array`` for its chunk manager). Two threads
importing ``dask.array`` at the same time can make Python's import lock hand one of them the partially initialized module:

    ImportError: cannot import name 'Array' from partially initialized module 'dask.array.core' (most likely due to a circular import)

The task fails; when the failure happens while unpacking, the worker is lost and the scheduler waits for it before it runs its tasks elsewhere
(a stall of minutes in a track job). Importing these modules once, before any task, removes the race. The plugin is kept by the scheduler, so a
worker that starts later (a restart by its nanny, a worker that joins late) imports them too before its first task.
"""
import importlib
import logging

try:
    from distributed.diagnostics.plugin import WorkerPlugin
except ImportError:  # allow importing in serial / minimal environments without distributed
    WorkerPlugin = object

# The modules that the tasks import lazily from two threads: dask.array (xarray's dask chunk manager) and xarray itself
DEFAULT_MODULES = ("dask.array", "xarray")


class PreloadImports(WorkerPlugin):
    """
    Worker plugin that imports a list of modules when it is set up on a worker (before the worker's first task).

    Args:
        modules: sequence of str (default: DEFAULT_MODULES)
            Names of the modules to import, in order.
    """

    name = "pyflextrkr-preload-imports"

    def __init__(self, modules=DEFAULT_MODULES):
        """
        The plugin with its modules.

        Args:
            modules: sequence of str (default: DEFAULT_MODULES)
                Names of the modules to import, in order.
        """
        self.modules = tuple(modules)

    def setup(self, worker):
        """
        Import the modules on this worker.

        Args:
            worker: distributed.Worker
                The worker (not used).
        """
        # Loop over the modules: import each one (a module that is already imported costs nothing)
        for name in self.modules:
            importlib.import_module(name)


def preload_worker_imports(client, modules=DEFAULT_MODULES):
    """
    Register the PreloadImports plugin: the connected workers import the modules now, workers that start later before their first task.

    Call it right after the client is created and before the first task is submitted.

    Args:
        client: dask.distributed.Client or None
            Client of the run; None (a serial run) does nothing.
        modules: sequence of str (default: DEFAULT_MODULES)
            Names of the modules to import on every worker.

    Returns:
        None
    """
    if client is None:
        return
    # register_plugin runs setup on the connected workers and waits for them; the scheduler keeps the plugin for the workers to come
    plugin = PreloadImports(modules)
    if hasattr(client, "register_plugin"):
        client.register_plugin(plugin)
    else:
        client.register_worker_plugin(plugin)
    logging.getLogger(__name__).info(f"Workers import {', '.join(modules)} before their first task")
