# Instructions for coding agents

Read [doc/contribute.rst](doc/contribute.rst) first. It explains the setup, the tests and the checks.

This file lists what coding agents tend to get wrong in this repository. It is short on purpose. When an agent does something that does not match our standards, add a line here.

- Put imports at the top of the file, also in tests. Import inside a function only if there is a reason, for example an optional dependency. In tests, use `pytest.importorskip` for those.
- Run `uvx prek run -a` before you push. It runs ruff and the type checkers mypy, ty and Pyrefly, as CI does.
- A fix needs a test that fails without it. CI requires 100 % line coverage; `uvx nox -s cov` shows the lines that are not covered.
- The cost functions have a NumPy and a Numba implementation. Test a change to them with and without Numba installed.
- Pickles only need to work within one version of iminuit. Do not add code or tests to read pickles that were written with an older version.
