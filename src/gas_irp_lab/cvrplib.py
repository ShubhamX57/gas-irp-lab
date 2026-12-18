"""Read standard CVRP benchmark files (the CVRPLIB / TSPLIB format).

These instances let us compare our solvers with published best known
solutions. A small set is bundled in data/cvrplib. Each .vrp file has a
matching .sol file with the best known routes and their cost.

Sources: the files were copied from the PyVRP "VRPLIB" and "Instances"
repositories (MIT licence), which mirror CVRPLIB
(http://vrp.galgos.inf.puc-rio.br). See data/cvrplib/README.md.

We support the two distance types used by the bundled files:

* EUC_2D: straight line distance, rounded to the nearest whole number.
* EXPLICIT with LOWER_ROW: the distances are written out as a triangle.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from gas_irp_lab.instance import Customer, Fleet, Instance

BUNDLED_DIR = Path(__file__).resolve().parents[2] / "data" / "cvrplib"

# The bundled instances, smallest first.
BUNDLED = [
    "E-n13-k4",
    "P-n16-k8",
    "B-n31-k5",
    "A-n32-k5",
    "F-n72-k4",
    "M-n101-k10",
    "X-n101-k25",
    "X-n106-k14",
    "X-n110-k13",
]


def _read_sections(path: Path) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    """Split a .vrp file into header fields and data sections."""
    header: dict[str, str] = {}
    sections: dict[str, list[list[str]]] = {}
    current: str | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        first = line.split()[0]
        if first.endswith("_SECTION"):
            current = first
            sections[current] = []
            continue
        if ":" in line and not (first[0].isdigit() or first[0] == "-"):
            key, _, value = line.partition(":")
            header[key.strip().upper()] = value.strip()
            current = None
            continue
        if current is not None:
            sections[current].append(line.split())
    return header, sections


def _lower_row_matrix(values: list[float], dim: int) -> list[list[float]]:
    """Rebuild a full matrix from a lower triangle without the diagonal."""
    m = np.zeros((dim, dim))
    k = 0
    for i in range(1, dim):
        for j in range(i):
            m[i, j] = m[j, i] = values[k]
            k += 1
    if k != len(values):
        raise ValueError(f"expected {k} distances, found {len(values)}")
    return m.tolist()


def read_vrp(path: str | Path) -> Instance:
    """Load one .vrp file. If a .sol file sits next to it, read its cost too."""
    path = Path(path)
    header, sections = _read_sections(path)
    dim = int(header["DIMENSION"])
    capacity = float(header["CAPACITY"])
    ewt = header.get("EDGE_WEIGHT_TYPE", "EUC_2D").upper()

    demand = {int(r[0]): float(r[1]) for r in sections["DEMAND_SECTION"]}
    depot_rows = [int(r[0]) for r in sections.get("DEPOT_SECTION", [["1"]]) if r[0] != "-1"]
    depot_id = depot_rows[0] if depot_rows else 1

    coords: dict[int, tuple[float, float]] = {}
    for r in sections.get("NODE_COORD_SECTION", []):
        coords[int(r[0])] = (float(r[1]), float(r[2]))

    explicit = None
    if ewt == "EXPLICIT":
        fmt = header.get("EDGE_WEIGHT_FORMAT", "").upper()
        if fmt != "LOWER_ROW":
            raise ValueError(f"unsupported EDGE_WEIGHT_FORMAT {fmt}")
        flat = [float(v) for row in sections["EDGE_WEIGHT_SECTION"] for v in row]
        explicit = _lower_row_matrix(flat, dim)
    elif ewt != "EUC_2D":
        raise ValueError(f"unsupported EDGE_WEIGHT_TYPE {ewt}")

    # Put the depot first, then the customers in file order.
    node_ids = [depot_id] + [i for i in range(1, dim + 1) if i != depot_id]
    if explicit is not None:
        order = [i - 1 for i in node_ids]
        explicit = np.asarray(explicit)[np.ix_(order, order)].tolist()

    def xy(i: int) -> tuple[float, float]:
        return coords.get(i, (0.0, 0.0))

    customers = [
        Customer(id=k, x=xy(nid)[0], y=xy(nid)[1], demand=demand[nid])
        for k, nid in enumerate(node_ids[1:], start=1)
    ]
    inst = Instance(
        name=header.get("NAME", path.stem),
        depot=xy(depot_id),
        customers=customers,
        fleet=Fleet(capacity=capacity),
        kind="cvrp",
        round_distances=True,
        explicit_dist=explicit,
        meta={"source": "CVRPLIB", "file": path.name, "has_coords": bool(coords)},
    )
    sol = path.with_suffix(".sol")
    if sol.exists():
        _, cost = read_sol(sol)
        inst.best_known = cost
    return inst


def read_sol(path: str | Path) -> tuple[list[list[int]], float]:
    """Read a .sol file: a list of routes and the total cost.

    Customer numbers in .sol files start at 1 and skip the depot, which
    matches our own numbering when the depot is node 1 in the .vrp file
    (true for every bundled instance).
    """
    routes: list[list[int]] = []
    cost = math.nan
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.lower().startswith("route"):
            _, _, rest = line.partition(":")
            routes.append([int(v) for v in rest.split()])
        elif line.lower().startswith("cost"):
            cost = float(line.split()[1])
    return routes, cost


def load_bundled(name: str) -> Instance:
    return read_vrp(BUNDLED_DIR / f"{name}.vrp")


def load_all_bundled() -> list[Instance]:
    return [load_bundled(n) for n in BUNDLED]
