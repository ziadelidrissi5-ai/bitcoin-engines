"""Two computation engines for Bitcoin.

- :mod:`engines.double_spend`   -- critical payment of a single double spend
  (Grunspan & Perez-Marco, Zenodo v2, Algorithm 1).
- :mod:`engines.selfish_mining` -- optimal selfish-mining policy
  (Sapirshtein, Sompolinsky & Zohar, FC 2016, Algorithm 1).

The same files are executed locally (CPython) and in the browser (Pyodide).
"""

__version__ = "1.0.0"
