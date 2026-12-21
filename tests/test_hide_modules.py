import pickle
import sys

import pytest


def test_hidden_module_cannot_be_imported(hide_modules):
    import json

    with hide_modules("json"):
        with pytest.raises(ModuleNotFoundError):
            import json
        with pytest.raises(ModuleNotFoundError):
            import json.decoder

    assert sys.modules["json"] is json
    import json.decoder


def test_reload_is_undone_for_from_import(hide_modules):
    # The parent package caches the submodule as an attribute. Unless that
    # attribute is dropped too, `from iminuit import cost` keeps returning the
    # module that was imported while numba was hidden.
    import iminuit.cost

    before = iminuit.cost

    with hide_modules("numba", reload="iminuit.cost"):
        from iminuit import cost

        hidden = cost
        assert hidden is not before

    from iminuit import cost

    assert cost is before


def test_reloaded_module_is_restored(hide_modules):
    # see item 54 in #1192
    import iminuit
    import iminuit.cost as before

    with hide_modules("numba", reload="iminuit.cost"):
        import iminuit.cost as during

        assert during is not before

    import iminuit.cost as after

    assert after is before
    assert iminuit.cost is before
    # A second copy of the module would have new classes, and the classes that
    # other test files imported earlier could not be pickled any more.
    assert pickle.loads(pickle.dumps(before.LeastSquares)) is before.LeastSquares


def test_modules_are_restored_on_exception(hide_modules):
    import json

    import iminuit.cost as before

    with pytest.raises(ValueError), hide_modules("json", reload="iminuit.cost"):
        raise ValueError

    assert sys.modules["json"] is json
    assert sys.modules["iminuit.cost"] is before


def test_module_first_imported_in_block_does_not_stay(hide_modules):
    name = "iminuit.testing"
    was_loaded = sys.modules.pop(name, None)
    try:
        with hide_modules("a_module_that_does_not_exist", reload=name):
            import iminuit.testing  # noqa: F401

            assert name in sys.modules
        assert name not in sys.modules
    finally:
        if was_loaded is not None:
            sys.modules[name] = was_loaded
