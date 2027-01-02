Continuous integration and testing
==================================

Workflow overview
-----------------

The GitHub Actions workflows cover testing, documentation, coverage, and
publishing:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Workflow
     - When it runs
     - What it checks or publishes
   * - ``CI`` (``.github/workflows/ci.yml``)
     - Pushes to ``main`` or ``develop``; pull requests targeting either branch; manual dispatch on any branch
     - Runs pytest with HTML coverage and executes the sample notebooks. A push to ``main`` also builds and publishes the documentation and HTML coverage report.
   * - ``Publish package to PyPI`` (``.github/workflows/publish-to-pypi.yml``)
     - Manual dispatch from ``main``
     - Builds the source and wheel distributions, publishes with PyPI Trusted Publishing (OIDC), then creates a versioned GitHub release.

The CI workflow runs ``doc/source/samples/run_notebook_samples.py``. That
script executes notebooks in the immediate subdirectories of
``doc/source/samples`` and skips ``large_problems.ipynb``. Pytest runs the
repository's test suite under ``tests/``. HTML coverage is published at
``https://rivacon.github.io/EAO/coverage/`` after successful pushes to
``main``; reports from other runs are available as workflow artifacts.

Configure the ``eaopack`` project on PyPI with this repository and
``.github/workflows/publish-to-pypi.yml`` as its trusted publisher before
running the publish workflow. The workflow is restricted to ``main`` and
requires no PyPI API token secret.

Run checks locally
------------------

Create the same Conda environment used by the test workflow and run the tests:

.. code-block:: bash

   conda env create --file environment.yml
   conda activate eao_env
   pytest

To run the full test suite with coverage and execute the notebook samples:

.. code-block:: bash

   pytest --cov=. --cov-report=term-missing --cov-report=html:htmlcov
   python -m ipykernel install --user --name=eao_env
   export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
   python doc/source/samples/run_notebook_samples.py
