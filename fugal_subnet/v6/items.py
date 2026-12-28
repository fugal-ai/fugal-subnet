"""Protocol v6's integer utility (D8): linear, in real dollars.

Per request a user's net value is (worth of a right answer) x (right or not) - price;
divided by the worth, u = y - L * cost with L = 1 / worth in answers per dollar. In exact
integers, for one cell (a question and the entry a head picked for it):

    u = U_PER_Y * y - (L_NUM * c) // (COST_DIV * L_DEN)

with y in {0, Y_SCALE} (the cell's median label), c its cost in nanodollars and
L = L_NUM / L_DEN (constants; the pilot sets them). One right answer is
U_PER_Y * Y_SCALE = 10^8 units and a dollar costs L * 10^8, so a sum of u is
10^8 * (right answers - L * dollars), each cell's cost term floored (so u is at most one
unit, 10^-8 of an answer, above its exact value). One point (1%) is UNITS_PER_POINT = 10^6
units, the item unit of seat_bound.

An item compares two heads on one question: x = u_X - u_Y, where X's and Y's cells are the
cells of their picks (the same cell when they pick the same entry, so x = 0). Each cell's u
depends on that cell alone, so x(X, Y) = -x(Y, X) exactly, odd and negative values included.
"""
from __future__ import annotations

from fugal_subnet.v6 import constants as K


def _int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        try:
            import numpy as np
            if isinstance(v, np.integer):
                return int(v)
        except ImportError:  # pragma: no cover
            pass
        raise ValueError(f"{name} must be an integer, got {v!r}")
    return v


def cell_u(y: int, c_nd: int, l_num: int = K.L_NUM, l_den: int = K.L_DEN) -> int:
    """One cell's utility in units of 10^-8 of an answer (module docstring)."""
    y, c_nd = _int(y, "y"), _int(c_nd, "c_nd")
    l_num, l_den = _int(l_num, "l_num"), _int(l_den, "l_den")
    if y not in (0, K.Y_SCALE):
        raise ValueError(f"y must be 0 or {K.Y_SCALE}, got {y}")
    if c_nd < 0:
        raise ValueError(f"a cost cannot be negative, got {c_nd}")
    if l_num <= 0 or l_den <= 0:
        raise ValueError("L_NUM and L_DEN must be positive")
    return K.U_PER_Y * y - (l_num * c_nd) // (K.COST_DIV * l_den)


def label_units(right: int) -> int:
    """A grader's y in {0, 1} as a cell label in {0, Y_SCALE}."""
    right = _int(right, "right")
    if right not in (0, 1):
        raise ValueError(f"a grader returns 0 or 1, got {right}")
    return right * K.Y_SCALE


def cost_nd_of_pd(cost_pd: int) -> int:
    """A cell's cost in picodollars (attested tokens at list prices) as nanodollars, rounded
    up: the one conversion every vote, day-0 row and dataset row uses."""
    cost_pd = _int(cost_pd, "cost_pd")
    if cost_pd < 0:
        raise ValueError(f"a cost cannot be negative, got {cost_pd}")
    return -(-cost_pd // 1000)


def vote_units(right: int, cost_pd: int) -> tuple[int, int]:
    """A TD's cell result (grader's 0 or 1, cost in picodollars) as a vote's (label in
    {0, Y_SCALE}, cost in nanodollars)."""
    return label_units(right), cost_nd_of_pd(cost_pd)


def item(u_x: int, u_y: int) -> int:
    """The paired item of head X against head Y on one question: u_X - u_Y."""
    return _int(u_x, "u_x") - _int(u_y, "u_y")


def item_of_cells(y_x: int, c_x: int, y_y: int, c_y: int,
                  l_num: int = K.L_NUM, l_den: int = K.L_DEN) -> int:
    """`item` of the two picks' cells, each (y, cost in nanodollars)."""
    return cell_u(y_x, c_x, l_num, l_den) - cell_u(y_y, c_y, l_num, l_den)
