# Contributing to OSQP Python

## Development setup

Clone the repository and activate a Python virtual environment. Building from
source requires a C and C++ toolchain. CMake fetches the version of the OSQP C
library pinned in [CMakeLists.txt](CMakeLists.txt).

Install the package and its development dependencies from the repository root.
The `dev` extra includes pre-commit, pytest, and PyTorch for the optional neural
network integration tests.

```sh
python -m pip install -e ".[dev]"
pre-commit install
```

Run the tests and the same pre-commit checks used by CI.

```sh
python -m pytest
pre-commit run --all-files
```

## Releases

Maintainers publish the default `osqp` distribution by pushing a `vX.Y.Z` tag
for a tested commit on `master` to the upstream repository. Use that tag for the
corresponding GitHub release and its notes.

The [Build Default workflow](.github/workflows/build_default.yml) builds the
source distribution and platform wheels. On a tag push, its publishing job
uploads those artifacts to PyPI after the builds succeed. Check the workflow
run and the [PyPI release](https://pypi.org/project/osqp/#history) for the tagged
version.
