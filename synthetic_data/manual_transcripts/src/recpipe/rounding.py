"""Exact integer dealing: matrix rounding by minimum-cost flow, and largest-remainder splitting.

``matrix_round(rows, cols)`` returns an integer matrix whose row sums are ``rows`` and whose column sums are ``cols``, where every
cell is the floor or the ceiling of its proportional ideal ``rows[i] * cols[j] / total`` (such a rounding always exists). Among all
such matrices it rounds up the cells with the largest fractional parts. All arithmetic is exact (fractions), so the result is
deterministic and identical on every machine.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from fractions import Fraction


class RoundingError(ValueError):
    """The totals cannot be dealt (row and column sums differ, or a negative total)."""


class _Edge:
    __slots__ = ("to", "cap", "cost", "rev")

    def __init__(self, to: int, cap: int, cost: Fraction, rev: int) -> None:
        self.to, self.cap, self.cost, self.rev = to, cap, cost, rev


def _add_edge(graph: list[list[_Edge]], a: int, b: int, cap: int, cost: Fraction) -> _Edge:
    forward = _Edge(b, cap, cost, len(graph[b]))
    backward = _Edge(a, 0, -cost, len(graph[a]))
    graph[a].append(forward)
    graph[b].append(backward)
    return forward


def _min_cost_flow(graph: list[list[_Edge]], source: int, sink: int, need: int) -> int:
    """Successive shortest paths (SPFA). Returns the flow pushed, at most ``need``."""
    flow = 0
    while flow < need:
        dist: list[Fraction | None] = [None] * len(graph)
        dist[source] = Fraction(0)
        previous: list[tuple[int, int] | None] = [None] * len(graph)
        queue = deque([source])
        queued = [False] * len(graph)
        queued[source] = True
        while queue:
            u = queue.popleft()
            queued[u] = False
            du = dist[u]
            assert du is not None
            for i, e in enumerate(graph[u]):
                if e.cap > 0 and (dist[e.to] is None or du + e.cost < dist[e.to]):  # type: ignore[operator]
                    dist[e.to] = du + e.cost
                    previous[e.to] = (u, i)
                    if not queued[e.to]:
                        queue.append(e.to)
                        queued[e.to] = True
        if dist[sink] is None:
            break
        push = need - flow
        v = sink
        while v != source:
            u, i = previous[v]  # type: ignore[misc]
            push = min(push, graph[u][i].cap)
            v = u
        v = sink
        while v != source:
            u, i = previous[v]  # type: ignore[misc]
            graph[u][i].cap -= push
            graph[v][graph[u][i].rev].cap += push
            v = u
        flow += push
    return flow


def matrix_round(rows: Sequence[int], cols: Sequence[int]) -> list[list[int]]:
    if any(r < 0 for r in rows) or any(c < 0 for c in cols):
        raise RoundingError("totals must not be negative")
    total = sum(rows)
    if total != sum(cols):
        raise RoundingError(f"row sums {total} and column sums {sum(cols)} differ")
    n_r, n_c = len(rows), len(cols)
    if total == 0:
        return [[0] * n_c for _ in range(n_r)]
    ideal = [[Fraction(r * c, total) for c in cols] for r in rows]
    floor = [[x.numerator // x.denominator for x in row] for row in ideal]
    frac = [[ideal[i][j] - floor[i][j] for j in range(n_c)] for i in range(n_r)]
    supply = [rows[i] - sum(floor[i]) for i in range(n_r)]
    demand = [cols[j] - sum(floor[i][j] for i in range(n_r)) for j in range(n_c)]
    need = sum(supply)
    out = [row[:] for row in floor]
    if need == 0:
        return out
    source, sink = n_r + n_c, n_r + n_c + 1
    graph: list[list[_Edge]] = [[] for _ in range(n_r + n_c + 2)]
    for i in range(n_r):
        if supply[i]:
            _add_edge(graph, source, i, supply[i], Fraction(0))
    cells: dict[tuple[int, int], _Edge] = {}
    for i in range(n_r):
        for j in range(n_c):
            if frac[i][j] > 0:
                cells[(i, j)] = _add_edge(graph, i, n_r + j, 1, -frac[i][j])
    for j in range(n_c):
        if demand[j]:
            _add_edge(graph, n_r + j, sink, demand[j], Fraction(0))
    if _min_cost_flow(graph, source, sink, need) != need:
        raise RoundingError("no exact rounding exists for these totals")  # cannot happen for consistent totals
    for (i, j), edge in cells.items():
        if edge.cap == 0:
            out[i][j] += 1
    return out


def distinct_assignment(supply: Sequence[int], capacity: Sequence[int], gain: Sequence[Sequence[int]]) -> list[list[int]]:
    """Give each row ``supply[i]`` DISTINCT columns (a 0/1 matrix) so column j is used exactly ``capacity[j]`` times, maximising total gain.

    Used to hand every scenario its own set of distinct moments while the moments stay exactly balanced. Raises ``RoundingError`` when
    the totals cannot be met (for example a column capacity above the number of rows).
    """
    n_r, n_c = len(supply), len(capacity)
    if sum(supply) != sum(capacity):
        raise RoundingError(f"supply {sum(supply)} and capacity {sum(capacity)} differ")
    if any(s > n_c for s in supply):
        raise RoundingError("a row needs more distinct columns than exist")
    source, sink = n_r + n_c, n_r + n_c + 1
    graph: list[list[_Edge]] = [[] for _ in range(n_r + n_c + 2)]
    for i in range(n_r):
        _add_edge(graph, source, i, supply[i], Fraction(0))
    cells: dict[tuple[int, int], _Edge] = {}
    for i in range(n_r):
        for j in range(n_c):
            cells[(i, j)] = _add_edge(graph, i, n_r + j, 1, Fraction(-gain[i][j]))
    for j in range(n_c):
        _add_edge(graph, n_r + j, sink, capacity[j], Fraction(0))
    if _min_cost_flow(graph, source, sink, sum(supply)) != sum(supply):
        raise RoundingError("no assignment of distinct columns meets these capacities")
    out = [[0] * n_c for _ in range(n_r)]
    for (i, j), edge in cells.items():
        if edge.cap == 0:
            out[i][j] = 1
    return out


def largest_remainder(total: int, shares: dict[str, float]) -> dict[str, int]:
    """Split ``total`` over ``shares`` so the parts sum exactly. Ties go to the earlier key."""
    if total < 0:
        raise RoundingError("total must not be negative")
    keys = list(shares)
    weights = [Fraction(str(shares[k])) for k in keys]
    norm = sum(weights)
    if norm <= 0:
        raise RoundingError("shares must be positive")
    ideal = [total * w / norm for w in weights]
    out = [x.numerator // x.denominator for x in ideal]
    left = total - sum(out)
    for i in sorted(range(len(keys)), key=lambda i: (-(ideal[i] - out[i]), i))[:left]:
        out[i] += 1
    return dict(zip(keys, out))
