Continuous integration and testing
==================================

Workflow overview
-----------------

The GitHub Actions workflows currently cover different events and checks:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Workflow
     - When it runs
     - What it checks or publishes
   * - ``Tests and notebook samples``
     - Pushes to ``develop``; pull requests targeting ``main`` or ``develop``; manual dispatch
     - Creates the ``eao_env`` Conda environment, runs the full pytest suite with coverage, then executes the sample notebooks.
   * - ``unittests_update_badges.yml``
     - Pushes to ``main``; manual dispatch
     - Runs pytest and publishes the test and coverage badges to ``gh-pages``. Notebook execution is not part of this workflow.
   * - ``unittests_only.yml``
     - Manual dispatch
     - Runs pytest and writes a test status file; it does not publish badges.
   * - ``makedocs.yml``
     - Pushes to ``main``; manual dispatch
     - Builds Sphinx HTML and publishes it to ``gh-pages``. It does not execute the notebook samples.
   * - ``publish-to-pypi.yml``
     - Manual dispatch
     - Builds source and wheel distributions and publishes them to PyPI.

The combined test workflow runs ``doc/source/samples/run_notebook_samples.py``.
That script executes notebooks in the immediate subdirectories of
``doc/source/samples`` and skips ``large_problems.ipynb``. Pytest runs the
repository's test suite under ``tests/``.

Run checks locally
------------------

Create the same Conda environment used by the test workflow and run the tests:

.. code-block:: bash

   conda env create --file environment.yml
   conda activate eao_env
   pytest

To run the full test suite with coverage and execute the notebook samples:

.. code-block:: bash

   pytest --cov=. --cov-report=term-missing
   python -m ipykernel install --user --name=eao_env
   export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
   python doc/source/samples/run_notebook_samples.py

Pipeline improvements
---------------------

The following changes would make the pipeline easier to maintain and faster to
diagnose:

* Consolidate the overlapping manual and badge-generating pytest workflows so
  there is one canonical unit-test job and one source of test status.
* Separate pull-request documentation validation from deployment. Build Sphinx
  without writing to ``gh-pages`` on pull requests, then deploy only from
  ``main``.
* Pin the Python version, Conda setup version, and documentation dependencies;
  avoid ``latest`` and automatic Conda updates so failures are reproducible.
* Cache Conda packages and separate fast unit tests from notebook execution so
  test failures surface quickly while notebook checks remain visible.
* Use least-privilege workflow permissions and a dedicated deployment action
  instead of embedding ``GITHUB_TOKEN`` in a clone URL. Publish packages through
  PyPI trusted publishing when repository configuration supports it.
