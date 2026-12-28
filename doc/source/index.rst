Welcome to the Energy Asset Optimization (EAO) documentation!
==============================================================


The EAO package is a modular Python framework, designed to enable practitioners to 
design, build and optimize energy and commodity trading portfolios using linear or mixed integer programming 
as well as stochastic linear programming. It provides an implementation of

* standard assets such as contracts, transport and storages
* addition of new asset types
* their combination to complex portfolios using network structures
* reserve marketing (FCR, SRL) alongside energy
* (de-) serialization to JSON
* basic input & output functionality

We found that the approach is useful for modeling very different problem settings, such as decentral and renewable power 
generation, green power supply and PPAs and sector coupling in ad-hoc analysis, market modeling or daily operation.

You can find the code along with some sample notebooks here:
`GitHub repository <https://github.com/RIVACON/EAO>`_

And an extensive technical report here:
`Report <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3842822>`_

Installation
------------

.. code-block:: bash

   pip install eaopack

Core concepts
-------------

* **Node**: a point in the network where one commodity balances.
* **Asset**: anything that takes from or delivers to nodes, such as a contract, storage, plant or transport.
* **Portfolio**: a set of assets connected through their nodes.
* **Timegrid**: the time steps of the optimization.
* **Prices**: a dictionary of time series that assets refer to by key.

Quick start
-----------

A battery trading against a market over one day:

.. code-block:: python

   import datetime as dt
   import numpy as np
   import eaopack as eao

   node = eao.assets.Node("power")
   battery = eao.assets.Storage("battery", node, size=2, cap_in=1, cap_out=1,
                                eff_in=0.9, start_level=0, end_level=0)
   market = eao.assets.SimpleContract(name="market", nodes=node, price="price",
                                      min_cap=-10, max_cap=10)
   portfolio = eao.portfolio.Portfolio([battery, market])

   timegrid = eao.assets.Timegrid(dt.datetime(2027, 1, 4), dt.datetime(2027, 1, 5), freq="h")
   prices = {"price": 50 + 20 * np.sin(np.linspace(0, 4 * np.pi, timegrid.T))}

   problem = portfolio.setup_optim_problem(prices, timegrid)
   result = problem.optimize()
   output = eao.io.extract_output(portfolio, problem, result, prices)

   print(result.value)
   print(output["dispatch"])

Solvers
-------

We are using CVXPY as an interface to LP / MIP solvers. See `CVXPY on GitHub <https://github.com/cvxpy/cvxpy>`_. You can find details on supported solvers here: `CVXPY solvers <https://www.cvxpy.org/tutorial/solvers>`_. The list includes open source solvers such as HighS and SCIP as well as commercial solvers such as Gurobi or CPLEX.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   samples
   eao
   ci
   


Indices and tables
==================

* :ref:`modindex`
* :ref:`search`
