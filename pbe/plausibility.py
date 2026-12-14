"""AGM plausibility order induced by a profile (Alg. B.4 of PBE-CFR).

Faithful implementation of ConstructOrderGivenProfile (Konicki,
Chakraborty & Wellman, AAMAS 2026, App. B): for each decision node h and
action a, sigma(a) > 0 adds h ~ ha (ha in V), sigma(a) = 0 adds h < ha
(ha in W); then v < w for all (v, w) in V x W; chance edges add h ~ hx.

The relation is materialized as integer levels: ~ classes are merged by
union-find and < edges are layered by Kahn topological sort with longest
path. ``level_of[h]`` (0 = most plausible) equals the number of
zero-probability decision edges on the root-to-h path.
"""
import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from pbe.efg import CHANCE, TERMINAL, EFGTree

logger = logging.getLogger(__name__)

__all__ = [
    "PlausibilityOrder",
    "construct_order_given_profile",
]


@dataclass(frozen=True)
class PlausibilityOrder:
    """Level representation of the plausibility order induced by sigma.

    Attributes:
        level_of: hist_id -> level (0 = most plausible; comparisons are
            meaningful within an infoset).
        n_classes: number of ~ equivalence classes.
        theta_supp: support threshold (sigma(a) > theta_supp counts as
            positive; the paper uses theta_supp = 0).
    """

    level_of: Dict[int, int]
    n_classes: int
    theta_supp: float = 0.0

    def min_level_nodes(self, hist_ids: Sequence[int]) -> List[int]:
        """Nodes of minimum level (most plausible) among ``hist_ids``."""
        levels = [self.level_of[h] for h in hist_ids]
        m = min(levels)
        return [h for h, lv in zip(hist_ids, levels) if lv == m]


class _UnionFind:
    """Union-find with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def construct_order_given_profile(
    tree: EFGTree,
    sigma: Dict[int, np.ndarray],
    theta_supp: float = 0.0,
) -> PlausibilityOrder:
    """Alg. B.4 ConstructOrderGivenProfile followed by topological layering.

    Args:
        tree: explicit EFG tree.
        sigma: infoset_id -> action probability vector.
        theta_supp: sigma(a) > theta_supp gives a ~ edge, otherwise a <
            edge. The paper uses theta_supp = 0.

    Returns:
        PlausibilityOrder with ``level_of`` covering all histories.

    Raises:
        ValueError: the < relation on classes has a cycle (impossible for
            valid input; each < edge adds one zero edge on the path).

    Pseudocode lines of Alg. B.4: L5-12 split children of h into V / W
    and add h~ha / h<ha; L14-16 add v<w for (v, w) in V x W; L19-22 add
    h~hx at chance nodes. V/W are formed per decision node.
    """
    n = tree.n_histories
    uf = _UnionFind(n)
    prec_edges: List[Tuple[int, int]] = []  # (more, less plausible)

    for node in tree.histories:
        if node.player == TERMINAL:
            continue
        if node.player == CHANCE:
            for cid in node.children:  # Alg B.4 L19-22: h ∼ hx
                uf.union(node.id, cid)
            continue
        probs = sigma[node.infoset_id]
        v_nodes: List[int] = []
        w_nodes: List[int] = []
        for k, cid in enumerate(node.children):
            if float(probs[k]) > theta_supp:  # L6-8: h ∼ ha, ha ∈ V
                uf.union(node.id, cid)
                v_nodes.append(cid)
            else:  # L9-11: h ≺ ha, ha ∈ W
                prec_edges.append((node.id, cid))
                w_nodes.append(cid)
        for v in v_nodes:  # L14-16: V x W pairs
            for w in w_nodes:
                prec_edges.append((v, w))

    # --- Kahn topological sort + longest-path layering on classes ---
    roots = [uf.find(i) for i in range(n)]
    class_ids = sorted(set(roots))
    class_index = {c: i for i, c in enumerate(class_ids)}
    n_cls = len(class_ids)
    adj: List[List[int]] = [[] for _ in range(n_cls)]
    indeg = [0] * n_cls
    seen_edges: set = set()
    for a, b in prec_edges:
        ca, cb = class_index[roots[a]], class_index[roots[b]]
        if ca == cb:
            raise ValueError(f"< edge inside one class: hist {a} < {b}")
        if (ca, cb) in seen_edges:
            continue
        seen_edges.add((ca, cb))
        adj[ca].append(cb)
        indeg[cb] += 1

    level = [0] * n_cls
    queue = [i for i in range(n_cls) if indeg[i] == 0]
    processed = 0
    while queue:
        cur = queue.pop()
        processed += 1
        for nxt in adj[cur]:
            if level[cur] + 1 > level[nxt]:
                level[nxt] = level[cur] + 1
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if processed != n_cls:
        raise ValueError("cycle in plausibility class DAG")

    level_of = {i: level[class_index[roots[i]]] for i in range(n)}
    logger.debug("construct_order: %d histories, %d classes, max level %d",
                 n, n_cls, max(level) if level else 0)
    return PlausibilityOrder(level_of=level_of, n_classes=n_cls,
                             theta_supp=theta_supp)
