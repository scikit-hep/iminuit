.. include:: bibliography.txt

.. _contribute:

Contribute
==========

You can help
------------

Please open issues and feature requests on `Github`_. We respond quickly.

* Documentation. Tell us what's missing, what's incorrect or misleading.
* Tests. If you have an example that shows a bug or problem, please file an issue!
* Performance. If you are a C/cython/python hacker and see a way to make the code faster, let us know!

Direct contributions related to these items are welcome, too! If you want to contribute, please `fork the project on Github <https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo>`_, develop your change and then make a `pull request <https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request-from-a-fork>`_. This allows us to review and discuss the change with you, which makes the integration very smooth.

Development setup
-----------------

You need Git, `uv <https://docs.astral.sh/uv/>`_ and a C++ compiler: the Xcode command line tools, GCC or Visual Studio. Clone the repository from `Github`_ together with its submodule, which holds the C++ code of Minuit2, then build ``iminuit`` and run the tests:

.. code-block:: bash

    git clone --recurse-submodules https://github.com/scikit-hep/iminuit.git
    cd iminuit
    uv run pytest -n auto

``uv`` creates the environment ``.venv`` with everything the tests need.

.. note::

    If the build fails because ``extern/Minuit2/LICENSE`` did not match any file, the submodule is missing or empty. This happens after a plain ``git clone``, and after a ``git pull`` that adds or changes the submodule. To get it, run

    .. code-block:: bash

        git submodule update --init

By default, ``git pull`` and ``git checkout`` do not update the submodule. To let Git do this for your clone, run once

.. code-block:: bash

    git config submodule.recurse true
    git config submodule.active extern/Minuit2

It is a good idea to develop your feature in a separate branch, so that your develop branch remains clean and can follow our develop branch.

.. code-block:: bash

    git checkout -b my_cool_feature develop

Now you are in a feature branch, commit your edits here.

Development workflow
--------------------

After a change in the Python code, run the tests again. After a change in the C++ code, rebuild first:

.. code-block:: bash

    uv sync

To run the tests with another Python version, use for example ``uv run --python 3.13 pytest -n auto``.

Check the code style and the types before you open a pull request. We use `prek <https://prek.j178.dev>`_ for this, which ``uvx`` runs without installing it. This runs the same checks as our CI:

.. code-block:: bash

    uvx prek run -a

The hooks are configured in ``.pre-commit-config.yaml``, a format which ``prek`` shares with ``pre-commit``. To run them on the changed files every time you commit, run once

.. code-block:: bash

    uvx prek install

In VS Code, select the interpreter in ``.venv`` with *Python: Select Interpreter*. The settings for the type checkers mypy, ty and Pyrefly are in ``pyproject.toml``, so their editor extensions use them, too.

Some tasks need an environment of their own. We use ``nox`` for them, which ``uvx`` runs without installing it. ``uvx nox -l`` lists all tasks. For example, this runs the tests on the oldest supported Python and generates a coverage report:

.. code-block:: bash

    uvx nox -s mintest
    uvx nox -s cov
    <your-web-browser> build/htmlcov/index.html

For C++ development, install the build requirements in your active environment
so your editor can find the headers. You can omit CMake and Ninja if suitable
versions are already on your system.

.. code-block:: bash

    python -m pip install build scikit-build-core pybind11 cmake ninja

To build a distribution without installing it, run

.. code-block:: bash

    python -m build --no-isolation

For an editable install that also writes a compilation database, run

.. code-block:: bash

    python -m pip install --no-build-isolation -e . -C build-dir=build -C cmake.define.CMAKE_EXPORT_COMPILE_COMMANDS=ON

clangd finds ``build/compile_commands.json`` automatically. For the VS Code C/C++
extension, set ``C_Cpp.default.compileCommands`` to this path. An isolated build
installs ``pybind11`` in a temporary environment and removes it afterwards,
leaving the database pointing at missing headers. If you use ``uv``, replace
``python -m pip`` with ``uv pip`` in both install commands. A subsequent
``uv sync`` can remove the build requirements. See the
`scikit-build-core guide <https://scikit-build-core.readthedocs.io/en/stable/guide/debugging.html>`_
for more details.

The type checkers see the C++ module through ``src/iminuit/_core.pyi``. After you
change the Python bindings in ``src/*.cpp``, regenerate this file with

.. code-block:: bash

    uvx nox -s stubs

CI compares the file with the compiled module and fails if they differ.

If you need to debug the build, you can increase output by adding

.. code-block:: toml

    [tool.scikit-build]
    build.verbose = true

in ``pyproject.toml``. To debug crashes or other issues in the C++ code, you need to compile the wheel with debugging symbols. Add this to the ``pyproject.toml``

.. code-block:: toml

    [tool.scikit-build]
    cmake.build-type = "DEBUG"

compile again and install a debugger. On Linux and MacOS, you can use the GNU debugger

.. code-block:: bash

    gdb --args python -m pytest

On Windows, you can use the wsl shell.

Build the documentation
-----------------------

The documentation is automatically built by the CI/CD pipeline, but if there are issues, you need to build the documentation locally to debug them. You can do that with ``nox``.

.. code-block:: bash

   uvx nox -s doc
   <your-web-browser> build/html/index.html

Making a release
----------------

Maintainers who prepare a release should follow the instructions in `doc/release.md <https://github.com/scikit-hep/iminuit/blob/develop/doc/release.md>`_.

Misc
----

Check your ``iminuit`` version number and install location:

.. code-block:: bash

    $ python
    >>> import iminuit
    >>> iminuit
    # install location is printed
    >>> iminuit.__version__
    # version number is printed

.. _Github: https://github.com/scikit-hep/iminuit
