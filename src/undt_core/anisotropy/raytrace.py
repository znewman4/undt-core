"""Graph ray tracing through an anisotropic weld (Nowers et al. 2014, 2016), times, paths and ray angles.

Network: random nodes (Nowers 2014: 4 per mm^2) plus fixed nodes (array elements, defect centres); a directed
edge joins every pair closer than the jump radius (Nowers 2014: r = Q sqrt(2) a = 2.8 mm). Edge cost (Nowers 2016
Eq. 9): t_12 = d_12 / c(phi_1, theta_12), the velocity of the START node's sub-region in the edge direction
(isotropic ``c_parent`` outside the weld). Shortest times from each source to every node: Dijkstra
(``scipy.sparse.csgraph.dijkstra``). A* with an admissible heuristic (Nowers: eta = 0.8 with c_ref = parent
speed) returns the same optimum for one target; Dijkstra gives every target at once (Nowers 2014), which is
what an array needs. Ray angles at a node (Nowers 2016 Eq. 13): mean direction of the connections from the last
J path nodes to that node (J = 4). See docs/anisotropy_raytracing.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass
class RayNetwork:
    nodes: np.ndarray                    # (n, 2) (x, z)
    n_fixed: int                         # the first n_fixed nodes are the fixed ones, in the given order
    graph: sp.csr_matrix                 # directed edge costs (s)
    jump_radius: float
    meta: dict = field(default_factory=dict)

    @classmethod
    def build(cls, fixed_xz, x_range, z_range, *, density_per_mm2: float = 4.0, jump_radius: float = 2.8e-3,
              orientation=None, ti_velocity=None, c_parent: float = 5800.0, seed: int = 0):
        """``orientation(x, z)`` -> grain angle (NaN = parent); ``ti_velocity(theta, axis)`` -> weld speed."""
        rng = np.random.default_rng(seed)
        area_mm2 = (x_range[1] - x_range[0]) * (z_range[1] - z_range[0]) * 1e6
        n_rand = int(round(density_per_mm2 * area_mm2))
        rand = np.column_stack([rng.uniform(*x_range, n_rand), rng.uniform(*z_range, n_rand)])
        fixed = np.asarray(fixed_xz, float).reshape(-1, 2)
        nodes = np.vstack([fixed, rand])
        pairs = cKDTree(nodes).query_pairs(jump_radius, output_type="ndarray")
        i = np.concatenate([pairs[:, 0], pairs[:, 1]])
        j = np.concatenate([pairs[:, 1], pairs[:, 0]])
        d = nodes[j] - nodes[i]
        dist = np.hypot(d[:, 0], d[:, 1])
        theta = np.arctan2(d[:, 1], d[:, 0])
        c = np.full(dist.size, float(c_parent))
        if orientation is not None:
            phi = orientation(nodes[:, 0], nodes[:, 1])[i]
            w = np.isfinite(phi)
            c[w] = ti_velocity(theta[w], phi[w])
        g = sp.csr_matrix((dist / c, (i, j)), shape=(len(nodes), len(nodes)))
        return cls(nodes, fixed.shape[0], g, jump_radius,
                   {"density_per_mm2": density_per_mm2, "n_random": n_rand, "n_edges": int(dist.size), "seed": seed,
                    "c_parent": c_parent})

    def solve(self, sources):
        """``(times, predecessors)`` from each source node index to every node: (n_src, n_nodes)."""
        return dijkstra(self.graph, directed=True, indices=np.atleast_1d(sources), return_predecessors=True)

    def path(self, pred_row, target) -> np.ndarray:
        """Node indices from the source to ``target`` along the predecessor tree."""
        out = [int(target)]
        while pred_row[out[-1]] >= 0:
            out.append(int(pred_row[out[-1]]))
        return np.array(out[::-1])

    def end_angle(self, path, J: int = 4) -> float:
        """Propagation-direction angle (from +x towards +z) at the path's last node: mean of the directions
        from each of the J preceding nodes to it (Nowers 2016 Eq. 13), averaged as unit vectors."""
        p = self.nodes[path]
        prev = p[max(0, len(p) - 1 - J):-1]
        v = p[-1] - prev
        v = v / np.hypot(v[:, 0], v[:, 1])[:, None]
        m = v.mean(axis=0)
        return float(np.arctan2(m[1], m[0]))

    def start_angle(self, path, J: int = 4) -> float:
        """Propagation-direction angle leaving the path's first node (mean over the next J nodes)."""
        p = self.nodes[path]
        nxt = p[1:1 + J]
        v = nxt - p[0]
        v = v / np.hypot(v[:, 0], v[:, 1])[:, None]
        m = v.mean(axis=0)
        return float(np.arctan2(m[1], m[0]))


def ray_quantities(net: RayNetwork, sources, targets, J: int = 4) -> dict:
    """Times, path lengths and start/end propagation angles from every source to every target (node indices).
    Returns arrays of shape (n_src, n_tgt) and the paths as a nested list."""
    t, pred = net.solve(sources)
    out = {k: np.zeros((len(sources), len(targets))) for k in ("time", "length", "start_angle", "end_angle")}
    paths = []
    for a in range(len(sources)):
        row = []
        for b, tg in enumerate(targets):
            p = net.path(pred[a], tg)
            seg = np.diff(net.nodes[p], axis=0)
            out["time"][a, b] = t[a, tg]
            out["length"][a, b] = np.hypot(seg[:, 0], seg[:, 1]).sum()
            out["start_angle"][a, b] = net.start_angle(p, J)
            out["end_angle"][a, b] = net.end_angle(p, J)
            row.append(p)
        paths.append(row)
    out["paths"] = paths
    out["all_times"] = t
    return out
