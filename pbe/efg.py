"""Explicit extensive-form game tree (two-player zero-sum with chance).

A game object exposing the minimal API below is expanded once into an
explicit tree, which the PBE-CFR, plausibility-order and belief modules use.

Minimal game API (duck typing; see ``pbe/games.py``):
    initial_state() -> state
    is_terminal(state) -> bool
    is_chance(state) -> bool
    chance_outcomes(state) -> List[Tuple[outcome, prob]]
    current_player(state) -> int              # 0 / 1
    legal_actions(state) -> List[str]
    step(state, action) -> state              # at chance nodes action = outcome
    info_key(state) -> str                    # infoset key of the acting player
    returns(state) -> List[float]             # terminal payoffs [p0, p1]

Reference: Konicki, Chakraborty & Wellman, "Computing Perfect Bayesian
Equilibria, with Application to EGTA", AAMAS 2026 (PBE-CFR). The tree
representation matches the full-tree recursion of their Alg. C.2.
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# special values of the ``player`` field
CHANCE: int = -1
TERMINAL: int = -2

__all__ = [
    "CHANCE",
    "TERMINAL",
    "HistNode",
    "InfoSet",
    "EFGTree",
    "build_tree",
    "reach_probs",
    "uniform_sigma",
]


@dataclass
class HistNode:
    """A history node (children filled during construction only).

    Attributes:
        id: index in ``EFGTree.histories``.
        player: acting player (0/1), CHANCE (-1) or TERMINAL (-2).
        infoset_id: infoset id of a decision node; -1 otherwise.
        parent_id: parent id; -1 for the root.
        incoming_action: action/outcome leading here (None at the root).
        children: child ids (same order as actions / chance outcomes).
        chance_probs: child probabilities at chance nodes; None otherwise.
        payoff: player-0 payoff at terminal nodes; 0.0 otherwise.
        depth: number of edges from the root.
    """

    id: int
    player: int
    infoset_id: int = -1
    parent_id: int = -1
    incoming_action: Optional[Any] = None
    children: List[int] = field(default_factory=list)
    chance_probs: Optional[List[float]] = None
    payoff: float = 0.0
    depth: int = 0


@dataclass
class InfoSet:
    """A player information set.

    Attributes:
        id: infoset id.
        player: owning player (0/1).
        hist_ids: member history ids (construction order).
        n_actions: number of actions (checked equal across members).
        key: unique key with player prefix, ``"P0|<game info_key>"``.
        actions: action labels (aligned with each member's children).
    """

    id: int
    player: int
    hist_ids: List[int] = field(default_factory=list)
    n_actions: int = 0
    key: str = ""
    actions: List[str] = field(default_factory=list)


@dataclass
class EFGTree:
    """Explicit EFG tree: list of histories plus dict of infosets."""

    histories: List[HistNode] = field(default_factory=list)
    infosets: Dict[int, InfoSet] = field(default_factory=dict)

    @property
    def n_histories(self) -> int:
        return len(self.histories)

    def terminal_ids(self) -> List[int]:
        return [h.id for h in self.histories if h.player == TERMINAL]

    def path_to_root(self, hist_id: int) -> List[int]:
        """Node ids from the root to ``hist_id`` (both inclusive)."""
        path: List[int] = []
        cur = hist_id
        while cur != -1:
            path.append(cur)
            cur = self.histories[cur].parent_id
        return list(reversed(path))


def build_tree(game: Any) -> EFGTree:
    """Expand a game implementing the minimal API into an explicit tree (DFS).

    Raises:
        ValueError: inconsistent action counts inside an infoset, chance
            probabilities not summing to one, or non-zero-sum payoffs.
    """
    tree = EFGTree()
    key_to_isid: Dict[str, int] = {}

    def _expand(state: Any, parent_id: int, action: Optional[Any],
                depth: int) -> int:
        nid = len(tree.histories)
        if game.is_terminal(state):
            rets = game.returns(state)
            if abs(rets[0] + rets[1]) > 1e-9:
                raise ValueError(f"terminal payoffs not zero-sum: {rets}")
            node = HistNode(id=nid, player=TERMINAL, parent_id=parent_id,
                            incoming_action=action, payoff=float(rets[0]),
                            depth=depth)
            tree.histories.append(node)
            return nid

        if game.is_chance(state):
            node = HistNode(id=nid, player=CHANCE, parent_id=parent_id,
                            incoming_action=action, chance_probs=[],
                            depth=depth)
            tree.histories.append(node)
            outcomes = game.chance_outcomes(state)
            total = sum(p for _, p in outcomes)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(f"chance probabilities sum to {total}")
            for outcome, prob in outcomes:
                cid = _expand(game.step(state, outcome), nid, outcome,
                              depth + 1)
                node.children.append(cid)
                assert node.chance_probs is not None
                node.chance_probs.append(float(prob))
            return nid

        player = game.current_player(state)
        actions = game.legal_actions(state)
        key = f"P{player}|{game.info_key(state)}"
        if key not in key_to_isid:
            isid = len(tree.infosets)
            key_to_isid[key] = isid
            tree.infosets[isid] = InfoSet(id=isid, player=player,
                                          n_actions=len(actions), key=key,
                                          actions=[str(a) for a in actions])
        isid = key_to_isid[key]
        iset = tree.infosets[isid]
        if iset.n_actions != len(actions) or iset.player != player:
            raise ValueError(f"infoset {key}: inconsistent actions/player")
        node = HistNode(id=nid, player=player, infoset_id=isid,
                        parent_id=parent_id, incoming_action=action,
                        depth=depth)
        tree.histories.append(node)
        iset.hist_ids.append(nid)
        for a in actions:
            cid = _expand(game.step(state, a), nid, a, depth + 1)
            node.children.append(cid)
        return nid

    _expand(game.initial_state(), -1, None, 0)
    logger.info("build_tree: |H|=%d, |I|=%d, terminals=%d",
                tree.n_histories, len(tree.infosets),
                len(tree.terminal_ids()))
    return tree


def reach_probs(tree: EFGTree, sigma: Dict[int, np.ndarray]) -> np.ndarray:
    """Top-down reach decomposition of every history.

    Returns:
        Array of shape (n_histories, 3) with columns
        (own_reach_p0, own_reach_p1, chance_reach); the full reach
        r(h, sigma) is the product of the three columns.
    """
    out = np.zeros((tree.n_histories, 3), dtype=np.float64)
    out[0] = (1.0, 1.0, 1.0)
    for node in tree.histories:  # DFS order: parents before children
        if not node.children:
            continue
        base = out[node.id]
        if node.player == CHANCE:
            assert node.chance_probs is not None
            for cid, p in zip(node.children, node.chance_probs):
                out[cid] = base
                out[cid, 2] = base[2] * p
        else:
            probs = sigma[node.infoset_id]
            for k, cid in enumerate(node.children):
                out[cid] = base
                out[cid, node.player] = base[node.player] * float(probs[k])
    return out


def uniform_sigma(tree: EFGTree) -> Dict[int, np.ndarray]:
    """Uniform strategy at every infoset."""
    return {
        isid: np.full(iset.n_actions, 1.0 / iset.n_actions)
        for isid, iset in tree.infosets.items()
    }
