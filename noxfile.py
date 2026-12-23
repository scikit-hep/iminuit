"""
Noxfile for iminuit.

Pass extra arguments to pytest after --
"""

import sys

import nox  # type:ignore

sys.path.append(".")
import python_releases

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "uv|virtualenv"

ENV = {
    "JUPYTER_PLATFORM_DIRS": "1",  # Hides warnings in Jupyter
    "COVERAGE_CORE": "sysmon",  # faster coverage on Python 3.12
}

PYPROJECT = nox.project.load_toml("pyproject.toml")
MINIMUM_PYTHON = PYPROJECT["project"]["requires-python"].strip(">=")
try:
    LATEST_PYTHON = python_releases.latest_str()
except OSError:
    # offline or python.org does not answer: use the Python that runs nox
    LATEST_PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
DEPS = {g: nox.project.dependency_groups(PYPROJECT, g) for g in ("test", "dev")}
DOC_DEPS = nox.project.dependency_groups(PYPROJECT, "doc", "notebook")

nox.options.sessions = ["test", "mintest", "maxtest"]


@nox.session(reuse_venv=True)
def test(session: nox.Session) -> None:
    """Run all tests."""
    session.install("--only-binary=:all:", "-e.", *DEPS["test"])
    extra_args = session.posargs if session.posargs else ("-n=auto",)
    session.run("pytest", *extra_args, env=ENV)


@nox.session(python=MINIMUM_PYTHON, venv_backend="uv")
def mintest(session: nox.Session) -> None:
    """Run tests on the minimum python version."""
    session.install("--only-binary=:all:", "-e.", "--resolution=lowest-direct")
    # only the test runner: the other test dependencies would also be pinned lowest
    session.install("pytest", "pytest-xdist")
    extra_args = session.posargs if session.posargs else ("-n=auto",)
    session.run("pytest", *extra_args, env=ENV)


@nox.session(python=LATEST_PYTHON)
def maxtest(session: nox.Session) -> None:
    """Run the unit and regular tests."""
    session.install(
        "--only-binary=:all:",
        "-e.",
        *DEPS["test"],
        "--pre",
    )
    extra_args = session.posargs if session.posargs else ("-n=auto",)
    session.run("pytest", *extra_args, env=ENV)


@nox.session(python="pypy3.11")
def pypy(session: nox.Session) -> None:
    """Run the unit and regular tests."""
    # group markers skip the CPython-only packages; PyPy has few wheels
    session.install("-e.", *DEPS["test"])
    extra_args = session.posargs if session.posargs else ("-n=auto",)
    session.run("pytest", *extra_args, env=ENV)


# Python-3.12 provides coverage info faster
@nox.session(venv_backend="uv", reuse_venv=True)
def cov(session: nox.Session) -> None:
    """Run coverage and place in 'htmlcov' directory."""
    session.install("--only-binary=:all:", "-e.", *DEPS["dev"])
    session.run("coverage", "run", "-m", "pytest", env=ENV)
    # Still show missing lines in the report below if coverage is too low (exit 2).
    session.run("coverage", "html", "-d", "build/htmlcov", success_codes=[0, 2])
    session.run("coverage", "report", "-m")


# 3.11 needed by Cython notebook
@nox.session(python="3.11", reuse_venv=True)
def doc(session: nox.Session) -> None:
    """Build html documentation."""
    session.install("--only-binary=:all:", "-e.", *DOC_DEPS)

    session.run(
        "sphinx-build",
        "-T",  # full tracebacks
        "-v",
        "-W",
        "-b=html",
        "doc",
        "build/html",
    )


@nox.session(python="3.11", reuse_venv=True)
def links(session: nox.Session) -> None:
    """Check all links in the documentation."""
    session.install("--only-binary=:all:", "-e.", *DOC_DEPS)

    session.run(
        "sphinx-build",
        "-b=linkcheck",
        "doc",
        "build/linkcheck",
    )


@nox.session(reuse_venv=True)
def stubs(session: nox.Session) -> None:
    """Generate the type stub of the C++ module and check it against the build."""
    from pathlib import Path

    session.install(".", "pybind11-stubgen", "mypy", "ruff")
    session.run("pybind11-stubgen", "iminuit._core", "-o", "build/stubs")
    stub = "build/stubs/iminuit/_core.pyi"
    session.run("ruff", "check", "--fix", "--quiet", stub)
    session.run("ruff", "format", "--quiet", stub)
    header = (
        "# Generated from the compiled C++ module with pybind11-stubgen, do not edit.\n"
        "# Run `nox -s stubs` to update this file.\n\n"
    )
    Path("src/iminuit/_core.pyi").write_text(header + Path(stub).read_text())
    session.run(
        "python",
        "-m",
        "mypy.stubtest",
        "iminuit._core",
        "--mypy-config-file",
        "pyproject.toml",
        "--allowlist",
        ".ci/stubtest-allowlist.txt",
    )
