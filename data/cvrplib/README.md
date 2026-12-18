# Bundled CVRP benchmark instances

These are standard capacitated vehicle routing benchmarks from CVRPLIB
(http://vrp.galgos.inf.puc-rio.br). Each `.vrp` file has a matching `.sol`
file with the best known solution and its cost. For all of these the best
known cost is also the proven optimum.

| Instance | Customers | Truck capacity | Best known cost | Original set |
|---|---|---|---|---|
| E-n13-k4 | 12 | 6000 | 247 | Christofides and Eilon (1969) |
| P-n16-k8 | 15 | 35 | 450 | Augerat et al. (1995) |
| B-n31-k5 | 30 | 100 | 672 | Augerat et al. (1995) |
| A-n32-k5 | 31 | 100 | 784 | Augerat et al. (1995) |
| F-n72-k4 | 71 | 30000 | 237 | Fisher (1994) |
| M-n101-k10 | 100 | 200 | 820 | Christofides, Mingozzi and Toth (1979) |
| X-n101-k25 | 100 | 206 | 27591 | Uchoa et al. (2017) |
| X-n106-k14 | 105 | 600 | 26362 | Uchoa et al. (2017) |
| X-n110-k13 | 109 | 66 | 14971 | Uchoa et al. (2017) |

The files were copied unchanged from the PyVRP project's mirrors
(https://github.com/PyVRP/VRPLIB and https://github.com/PyVRP/Instances,
MIT licence).

Distances follow the TSPLIB rule: straight line distance rounded to the
nearest whole number. A test (`tests/test_instances.py`) checks that this
rule reproduces every best known cost exactly.
