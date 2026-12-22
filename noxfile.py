"""Test, lint, and typecheck sessions."""

import nox

nox.options.default_venv_backend = "uv"
nox.options.reuse_existing_virtualenvs = True

PYTHON_VERSIONS = ["3.12", "3.13", "3.14"]


def install_locked(session):
    """Install the project and its dev extra at the versions pinned in uv.lock."""
    session.run_install(
        "uv",
        "sync",
        "--locked",
        "--extra=dev",
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )


@nox.session(python=PYTHON_VERSIONS)
def tests(session):
    """Run the test suite against every supported Python version."""
    install_locked(session)
    session.run("pytest")


@nox.session(python="3.12")
def tests_oldest_great_tables(session):
    """Run the test suite against the oldest supported great-tables."""
    # The lock holds the newest release; this is the lower bound in pyproject.toml.
    install_locked(session)
    session.install("great-tables==0.22.0")
    session.run("pytest", "--no-cov")


@nox.session(python="3.12")
def lint(session):
    """Check formatting and lint rules."""
    session.install("ruff>=0.15")
    session.run("ruff", "check", "src", "tests")
    session.run("ruff", "format", "--check", "src", "tests")


@nox.session(python="3.12")
def typecheck(session):
    """Run the static type checker."""
    install_locked(session)
    session.run("ty", "check", "src", "tests")
