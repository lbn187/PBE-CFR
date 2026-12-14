"""Tabular PBE-CFR, vanilla CFR and exact best response / exploitability.

PBE-CFR follows Konicki, Chakraborty & Wellman (AAMAS 2026), Alg. 3.1/C.1
with TraverseWithBeliefs (Alg. C.2). It differs from CFR in two places:

1. believed regret replaces counterfactual regret:
   U^B_j(sigma, mu | I) = sum_{h in I} mu(h|I) U^E_j(sigma | h), where U^E
   is the history-conditional expected utility (no opponent reach factor);
   R(I, a) += U^B(I -> a) - sum_a' sigma(a') U^B(I -> a').
2. the average strategy is a simple (unweighted) average of sigma^t;
   plain regret matching is used.

After every iteration beliefs are rebuilt from sigma^{t+1} with
``construct_order_given_profile`` + ``update_beliefs`` (``rebuild_every=k``
rebuilds every k iterations; k = 1 is the paper's algorithm).
"""
import logging
from typing import Dict, List, Tuple

import numpy as np

from pbe.beliefs import update_beliefs
from pbe.efg import CHANCE, TERMINAL, EFGTree, reach_probs, uniform_sigma
from pbe.plausibility import construct_order_given_profile

logger = logging.getLogger(__name__)

__all__ = [
    "regret_matching",
    "uniform_beliefs",
    "PBECFRTab",
    "VanillaCFR",
    "best_response_value",
    "exploitability",
    "utility_range",
]


def regret_matching(cum_regret: np.ndarray) -> np.ndarray:
    """Plain regret matching: normalize the positive part, else uniform."""
    pos = np.maximum(cum_regret, 0.0)
    s = pos.sum()
    if s <= 0.0:
        return np.full(len(cum_regret), 1.0 / len(cum_regret))
    return pos / s


def uniform_beliefs(tree: EFGTree) -> Dict[int, np.ndarray]:
    """Uniform belief inside every infoset (initialization mu^1)."""
    return {
        isid: np.full(len(iset.hist_ids), 1.0 / len(iset.hist_ids))
        for isid, iset in tree.infosets.items()
    }


def _expected_utilities_inplace(tree: EFGTree,
                                sigma: Dict[int, np.ndarray],
                                out: np.ndarray) -> None:
    """Bottom-up U^E(sigma | h) for all h (player-0 view), written to out."""
    for node in reversed(tree.histories):  # reverse DFS: children first
        if node.player == TERMINAL:
            out[node.id] = node.payoff
        elif node.player == CHANCE:
            assert node.chance_probs is not None
            acc = 0.0
            for p, c in zip(node.chance_probs, node.children):
                acc += p * out[c]
            out[node.id] = acc
        else:
            probs = sigma[node.infoset_id]
            acc = 0.0
            for k, c in enumerate(node.children):
                acc += float(probs[k]) * out[c]
            out[node.id] = acc


class PBECFRTab:
    """Tabular PBE-CFR (Alg. 3.1/C.1).

    Args:
        tree: explicit EFG tree.
        rebuild_every: rebuild beliefs every k iterations (1 = paper).
        theta_supp: support threshold for plausibility/beliefs (0 = paper).
    """

    def __init__(self, tree: EFGTree, rebuild_every: int = 1,
                 theta_supp: float = 0.0) -> None:
        if rebuild_every < 1:
            raise ValueError("rebuild_every must be >= 1")
        self.tree = tree
        self.rebuild_every = rebuild_every
        self.theta_supp = theta_supp
        self.sigma: Dict[int, np.ndarray] = uniform_sigma(tree)  # sigma^t
        self.mu: Dict[int, np.ndarray] = uniform_beliefs(tree)   # mu^t
        self.cum_regret: Dict[int, np.ndarray] = {
            isid: np.zeros(iset.n_actions)
            for isid, iset in tree.infosets.items()
        }
        self.strategy_sum: Dict[int, np.ndarray] = {
            isid: np.zeros(iset.n_actions)
            for isid, iset in tree.infosets.items()
        }
        self.t = 0
        self.node_touches = 0
        self.rebuild_touches = 0
        self._u = np.zeros(tree.n_histories, dtype=np.float64)

    def iteration(self) -> None:
        """U^E pass -> believed regrets -> regret matching -> UpdateBeliefs."""
        tree = self.tree
        self.t += 1
        _expected_utilities_inplace(tree, self.sigma, self._u)
        self.node_touches += tree.n_histories
        for isid, iset in tree.infosets.items():
            sign = 1.0 if iset.player == 0 else -1.0
            bel = self.mu[isid]
            ub_a = np.zeros(iset.n_actions)
            for w, hid in zip(bel, iset.hist_ids):
                if w == 0.0:
                    continue
                node = tree.histories[hid]
                for k, cid in enumerate(node.children):
                    ub_a[k] += float(w) * sign * self._u[cid]
            probs = self.sigma[isid]
            ub_sigma = float(np.dot(probs, ub_a))
            self.cum_regret[isid] += ub_a - ub_sigma
            self.strategy_sum[isid] += probs  # simple average
        for isid in tree.infosets:
            self.sigma[isid] = regret_matching(self.cum_regret[isid])
        if self.t % self.rebuild_every == 0:
            self._rebuild_beliefs()

    def _rebuild_beliefs(self) -> None:
        order = construct_order_given_profile(self.tree, self.sigma,
                                              self.theta_supp)
        self.mu = update_beliefs(self.tree, self.sigma, order,
                                 self.theta_supp)
        self.rebuild_touches += 2 * self.tree.n_histories

    def avg_sigma(self) -> Dict[int, np.ndarray]:
        """Simple average strategy (1/T) sum_t sigma^t."""
        out: Dict[int, np.ndarray] = {}
        for isid, s in self.strategy_sum.items():
            tot = s.sum()
            if tot <= 0.0:
                out[isid] = np.full(len(s), 1.0 / len(s))
            else:
                out[isid] = s / tot
        return out


class VanillaCFR:
    """Vanilla CFR on the same tree.

    Counterfactual regrets (opponent x chance reach), reach-weighted
    average strategy, plain regret matching, simultaneous updates.
    """

    def __init__(self, tree: EFGTree) -> None:
        self.tree = tree
        self.sigma: Dict[int, np.ndarray] = uniform_sigma(tree)
        self.cum_regret: Dict[int, np.ndarray] = {
            isid: np.zeros(iset.n_actions)
            for isid, iset in tree.infosets.items()
        }
        self.strategy_sum: Dict[int, np.ndarray] = {
            isid: np.zeros(iset.n_actions)
            for isid, iset in tree.infosets.items()
        }
        self.t = 0
        self.node_touches = 0
        self.rebuild_touches = 0
        self._u = np.zeros(tree.n_histories, dtype=np.float64)

    def iteration(self) -> None:
        tree = self.tree
        self.t += 1
        reach = reach_probs(tree, self.sigma)
        _expected_utilities_inplace(tree, self.sigma, self._u)
        self.node_touches += 2 * tree.n_histories
        for isid, iset in tree.infosets.items():
            p = iset.player
            sign = 1.0 if p == 0 else -1.0
            opp = 1 - p
            cf_a = np.zeros(iset.n_actions)
            cf_sigma = 0.0
            own_reach = 0.0
            for hid in iset.hist_ids:
                node = tree.histories[hid]
                w = reach[hid, opp] * reach[hid, 2]  # opponent x chance
                own_reach = reach[hid, p]  # identical within I
                for k, cid in enumerate(node.children):
                    cf_a[k] += w * sign * self._u[cid]
                cf_sigma += w * sign * self._u[hid]
            self.cum_regret[isid] += cf_a - cf_sigma
            self.strategy_sum[isid] += own_reach * self.sigma[isid]
        for isid in tree.infosets:
            self.sigma[isid] = regret_matching(self.cum_regret[isid])

    def avg_sigma(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for isid, s in self.strategy_sum.items():
            tot = s.sum()
            if tot <= 0.0:
                out[isid] = np.full(len(s), 1.0 / len(s))
            else:
                out[isid] = s / tot
        return out


# ---------------------------------------------------------------------------
# Exact best response / exploitability
# ---------------------------------------------------------------------------


def _infosets_by_depth(tree: EFGTree) -> List[Tuple[int, List[int]]]:
    """(depth, [isid, ...]) in decreasing depth; checks equal member depth."""
    by_depth: Dict[int, List[int]] = {}
    for isid, iset in tree.infosets.items():
        depths = {tree.histories[h].depth for h in iset.hist_ids}
        if len(depths) != 1:
            raise ValueError(f"infoset {iset.key} has mixed depths: {depths}")
        by_depth.setdefault(depths.pop(), []).append(isid)
    return sorted(by_depth.items(), key=lambda kv: -kv[0])


def best_response_value(tree: EFGTree, sigma: Dict[int, np.ndarray],
                        br_player: int) -> float:
    """Exact best-response value of ``br_player`` against sigma_{-br}.

    Processes depths bottom-up; at br infosets picks the action maximizing
    the opponent x chance reach weighted value over the whole infoset.
    """
    sign = 1.0 if br_player == 0 else -1.0
    reach = reach_probs(tree, sigma)
    w = reach[:, 1 - br_player] * reach[:, 2]
    val = np.zeros(tree.n_histories, dtype=np.float64)  # player-0 view
    br_isets = _infosets_by_depth(tree)
    for node in tree.histories:
        if node.player == TERMINAL:
            val[node.id] = node.payoff
    max_depth = max(h.depth for h in tree.histories)
    br_by_depth = {d: [i for i in ids
                       if tree.infosets[i].player == br_player]
                   for d, ids in br_isets}
    nodes_by_depth: Dict[int, List[int]] = {}
    for node in tree.histories:
        nodes_by_depth.setdefault(node.depth, []).append(node.id)
    for d in range(max_depth, -1, -1):
        for isid in br_by_depth.get(d, []):
            iset = tree.infosets[isid]
            qa = np.zeros(iset.n_actions)
            for hid in iset.hist_ids:
                node = tree.histories[hid]
                for k, cid in enumerate(node.children):
                    qa[k] += w[hid] * sign * val[cid]
            best = int(np.argmax(qa))
            for hid in iset.hist_ids:
                node = tree.histories[hid]
                val[hid] = val[node.children[best]]
        for nid in nodes_by_depth.get(d, []):
            node = tree.histories[nid]
            if node.player == TERMINAL or (node.player == br_player
                                           and node.infoset_id >= 0):
                continue
            if node.player == CHANCE:
                assert node.chance_probs is not None
                val[nid] = sum(p * val[c] for p, c in
                               zip(node.chance_probs, node.children))
            else:
                probs = sigma[node.infoset_id]
                val[nid] = sum(float(probs[k]) * val[c]
                               for k, c in enumerate(node.children))
    return sign * val[0]


def exploitability(tree: EFGTree, sigma: Dict[int, np.ndarray]) -> float:
    """Exploitability = NashConv / 2 = (br0 + br1) / 2 (zero-sum)."""
    br0 = best_response_value(tree, sigma, br_player=0)
    br1 = best_response_value(tree, sigma, br_player=1)
    return (br0 + br1) / 2.0


def utility_range(tree: EFGTree) -> float:
    """Delta_u: range of terminal payoffs."""
    pays = [h.payoff for h in tree.histories if h.player == TERMINAL]
    return float(max(pays) - min(pays))
