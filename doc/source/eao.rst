EAO package
================================


Which asset for what?
------------------------------------

All assets are available via ``eaopack.assets``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You want to model
     - Start with
   * - buying or selling a commodity
     - ``SimpleContract``, ``Contract``
   * - transport or conversion between nodes
     - ``Transport``
   * - storage
     - ``Storage``, ``Battery``
   * - power plants and CHP
     - ``Plant``, ``CHPAsset``
   * - reserve marketing (e.g. FCR, aFRR)
     - ``ReserveLink``, ``ReserveBattery``

Assets
------------------------------------
collecting all assets from various submodules

.. automodule:: eaopack.assets
   :members:
   :undoc-members:
   :show-inheritance:

Basic assets
------------------------------------
available via eaopack.assets

.. automodule:: eaopack.assets_basic
   :members:
   :undoc-members:
   :show-inheritance:

Structured assets
------------------------------------
available via eaopack.assets

.. automodule:: eaopack.assets_structured
   :members:
   :undoc-members:
   :show-inheritance:

Power plant & CHP assets
------------------------------------
available via eaopack.assets

.. automodule:: eaopack.assets_plants
   :members:
   :undoc-members:
   :show-inheritance:

Decentral power assets
------------------------------------
available via eaopack.assets

.. automodule:: eaopack.assets_decentral_power
   :members:
   :undoc-members:
   :show-inheritance:

Reserve assets
------------------------------------
reserve capacity (FCR, aFRR) alongside energy, available via eaopack.assets

.. automodule:: eaopack.assets_reserve
   :members:
   :undoc-members:
   :show-inheritance:

Portfolio
------------------------------------

.. automodule:: eaopack.portfolio
   :members:
   :undoc-members:
   :show-inheritance:

Optimization
------------------------------------
.. automodule:: eaopack.optimization
   :members:
   :undoc-members:
   :show-inheritance:


Basic classes
------------------------------------
.. automodule:: eaopack.basic_classes
   :members:
   :undoc-members:
   :show-inheritance:   


Input and output
------------------------------------
.. automodule:: eaopack.io
   :members:
   :undoc-members:
   :show-inheritance:


Serialization
------------------------------------
.. automodule:: eaopack.serialization
   :members:
   :undoc-members:
   :show-inheritance:


Stochastic linear program
------------------------------------
.. automodule:: eaopack.stoch_lin_prog
   :members:
   :undoc-members:
   :show-inheritance:


Network graphs
------------------------------------
.. automodule:: eaopack.network_graphs
   :members:
   :undoc-members:
   :show-inheritance:   
