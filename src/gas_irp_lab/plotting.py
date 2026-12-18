"""Route maps with matplotlib. Used by scripts and the dashboard."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from gas_irp_lab.instance import Instance  # noqa: E402


def plot_routes(inst: Instance, routes: list[list[int]], ax: Axes | None = None, title: str = ""):
    """Draw the depot, the customers and one coloured line per truck."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    xy = inst.coords
    cmap = plt.get_cmap("tab20")
    for k, r in enumerate(routes):
        path = [0, *r, 0]
        ax.plot(xy[path, 0], xy[path, 1], "-", color=cmap(k % 20), lw=1.6, alpha=0.9)
    ax.scatter(xy[1:, 0], xy[1:, 1], s=22, c="#333333", zorder=3)
    ax.scatter(*xy[0], marker="s", s=110, c="#d8453b", zorder=4, label="depot")
    ax.set_aspect("equal")
    ax.set_title(title)
    return ax
