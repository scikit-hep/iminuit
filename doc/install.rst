.. include:: bibliography.txt

.. _install:

Installation
============

Note: iminuit is tested with PyPy, but we do not provide binary packages for it. ``pip`` then installs the source package, which requires a working C++ compiler.

pip
---

To install the latest stable version from https://pypi.org/project/iminuit/ with ``pip``:

.. code-block:: bash

    $ pip install iminuit

If your platform is not supported by a binary wheel, ``pip install`` requires that you
have a C++ compiler available but otherwise runs the compilation automatically.

Optional features need extra packages. Install them with extras, for example:

.. code-block:: bash

    $ pip install "iminuit[scipy,plot]"

Available extras are ``scipy``, ``plot`` (matplotlib), ``numba``, ``ipywidgets`` (interactive fitting in Jupyter), ``qt`` (interactive fitting outside of Jupyter, uses PySide6), ``interactive`` (both), ``unicode``, and ``all``.

Conda
-----

We also provide binary packages for ``conda`` users via https://anaconda.org/conda-forge/iminuit:

.. code-block:: bash

    $ conda install -c conda-forge iminuit

The ``conda`` packages are semi-automatically maintained and usually quickly support the latest Python version on all platforms.

Installing from source
----------------------

For users
+++++++++

If you need the latest unreleased version, you can download and install directly from GitHub. The easiest way is to use pip.

.. code-block:: bash

    $ pip install iminuit@git+https://github.com/scikit-hep/iminuit@develop

This requires a C++ compiler with C++17 support.

For contributors/developers
+++++++++++++++++++++++++++

See :ref:`contribute`.
