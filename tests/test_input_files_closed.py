"""
The Dask tasks that read a netCDF file and then write one must close the input before they write: a file that is closed by the garbage collection
during a write can leave one of xarray's netCDF locks locked, and the task waits for ever (seen with GSMaP in idfeature).
"""
import ast
import inspect

import pytest


@pytest.mark.parametrize("module_name", ["idclouds_tbpf", "mapfeature_func", "trackstats_func"])
def test_input_is_opened_in_a_with_block(module_name):
    """
    Every xr.open_dataset of the step is in a with statement, or its result is closed by name.

    Args:
        module_name: string, module of the step in pyflextrkr.
    """
    module = pytest.importorskip(f"pyflextrkr.{module_name}")
    tree = ast.parse(inspect.getsource(module))

    def is_open(node):
        """True for a call of open_dataset."""
        return isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "open_dataset"

    # The calls in with blocks, and those assigned to a name on which close() is called
    closed = {id(item.context_expr) for n in ast.walk(tree) if isinstance(n, ast.With) for item in n.items}
    names = {n.func.value.id for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "close"
             and isinstance(n.func.value, ast.Name)}
    closed |= {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names}
    opened = [n for n in ast.walk(tree) if is_open(n)]
    assert opened and all(id(n) in closed for n in opened)
