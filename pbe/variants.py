"""Repair variants of PBE-CFR studied in the paper.

- ``PBECFRAvgBelief``: beliefs rebuilt from the running average sigma-bar^t.
- ``PBECFRTab(rebuild_every=k)`` / ``PBECFRGrowWindow``: sparse rebuilds
  (fixed period, or at t in {1, 2, 4, 8, ...}).
- ``PBECFRVariant`` switches (all off = paper PBE-CFR):
  * ``avg="reach"``: reach-weighted average strategy;
  * ``avg_power`` gamma: average weights t^gamma (1 = CFR+, 2 = DCFR);
  * ``rm_plus``: regret matching+ (cumulative regrets clipped at 0);
  * ``discount=(alpha, beta)``: DCFR discounting of positive / negative
    regrets by t^a/(t^a+1), t^b/(t^b+1);
  * ``belief_damp`` b: mu^{t+1} = (1-b) mu^t + b mu(sigma^{t+1});
  * ``regret_reach_weight``: believed-regret increments scaled by the
    opponent x chance reach of the infoset;
  * ``track``: accumulate sum_t U^E and sum_t mu^t, giving the returned
    time-average belief mu-bar (``mu_bar``) used by the "return mu-bar"
    variant and by the decomposition in ``pbe.metrics``.
- Last iterate: evaluate ``solver.sigma`` instead of ``avg_sigma()``
  (see ``pbe.metrics.evaluate``).
- ``VanillaCFRSimpleAvg``: vanilla CFR with a simple average strategy.

PBE-CFR+ is ``PBECFRVariant(rm_plus=True, avg_power=1.0)`` and PBE-DCFR is
``PBECFRVariant(discount=(1.5, 0.0), avg_power=2.0)``; see ``ARMS``.
"""
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

from pbe.beliefs import update_beliefs
from pbe.efg import EFGTree, reach_probs
from pbe.pbe_cfr import (
    PBECFRTab,
    VanillaCFR,
    _expected_utilities_inplace,
    regret_matching,
)
from pbe.plausibility import construct_order_given_profile

logger = logging.getLogger(__name__)

__all__ = ["PBECFRVariant", "PBECFRAvgBelief", "PBECFRGrowWindow",
           "VanillaCFRSimpleAvg", "ARMS", "make_solver"]


class PBECFRVariant(PBECFRTab):
    """PBE-CFR with switches (see module docstring)."""

    def __init__(self, tree: EFGTree, avg: str = "simple",
                 avg_power: float = 0.0, rm_plus: bool = False,
                 discount: Optional[Tuple[float, float]] = None,
                 belief_damp: Optional[float] = None,
                 regret_reach_weight: bool = False,
                 track: bool = True) -> None:
        super().__init__(tree, rebuild_every=1)
        if avg not in ("simple", "reach"):
            raise ValueError(f"avg must be simple/reach, got {avg}")
        self.avg = avg
        self.avg_power = float(avg_power)
        self.rm_plus = rm_plus
        self.discount = discount
        self.belief_damp = belief_damp
        self.regret_reach_weight = regret_reach_weight
        self.track = track
        self.u_sum = np.zeros(tree.n_histories, dtype=np.float64)
        self.mu_sum: Dict[int, np.ndarray] = {
            isid: np.zeros(len(iset.hist_ids))
            for isid, iset in tree.infosets.items()
        }

    def _needs_reach(self) -> bool:
        return self.avg == "reach" or self.regret_reach_weight

    def iteration(self) -> None:
        tree = self.tree
        self.t += 1
        t = self.t
        _expected_utilities_inplace(tree, self.sigma, self._u)
        self.node_touches += tree.n_histories
        reach = reach_probs(tree, self.sigma) if self._needs_reach() else None
        if reach is not None:
            self.node_touches += tree.n_histories
        if self.track:
            self.u_sum += self._u
        for isid, iset in tree.infosets.items():
            sign = 1.0 if iset.player == 0 else -1.0
            bel = self.mu[isid]
            if self.track:
                self.mu_sum[isid] += bel
            ub_a = np.zeros(iset.n_actions)
            for w, hid in zip(bel, iset.hist_ids):
                if w == 0.0:
                    continue
                node = tree.histories[hid]
                for k, cid in enumerate(node.children):
                    ub_a[k] += float(w) * sign * self._u[cid]
            probs = self.sigma[isid]
            inc = ub_a - float(np.dot(probs, ub_a))
            if self.regret_reach_weight:
                assert reach is not None
                opp = 1 - iset.player
                wsum = sum(reach[h, opp] * reach[h, 2] for h in iset.hist_ids)
                inc = inc * wsum
            self._update_regret(isid, inc, t)
            w_avg = 1.0 if self.avg_power == 0.0 else float(t) ** self.avg_power
            if self.avg == "reach":
                assert reach is not None
                w_avg *= float(reach[iset.hist_ids[0], iset.player])
            self.strategy_sum[isid] += w_avg * probs
        for isid in tree.infosets:
            self.sigma[isid] = regret_matching(self.cum_regret[isid])
        self._rebuild_beliefs()

    def _update_regret(self, isid: int, inc: np.ndarray, t: int) -> None:
        cum = self.cum_regret[isid] + inc
        if self.discount is not None:
            a, b = self.discount
            ta, tb = float(t) ** a, float(t) ** b
            pos_w = ta / (ta + 1.0)
            neg_w = tb / (tb + 1.0)
            cum = np.where(cum > 0.0, cum * pos_w, cum * neg_w)
        if self.rm_plus:
            cum = np.maximum(cum, 0.0)
        self.cum_regret[isid] = cum

    def _rebuild_beliefs(self) -> None:
        if self.belief_damp is None:
            super()._rebuild_beliefs()
            return
        order = construct_order_given_profile(self.tree, self.sigma,
                                              self.theta_supp)
        fresh = update_beliefs(self.tree, self.sigma, order, self.theta_supp)
        self.rebuild_touches += 2 * self.tree.n_histories
        b = float(self.belief_damp)
        self.mu = {isid: (1.0 - b) * self.mu[isid] + b * fresh[isid]
                   for isid in fresh}

    def mu_bar(self) -> Dict[int, np.ndarray]:
        """Time-average belief (1/T) sum_t mu^t of the beliefs actually used."""
        if not self.track or self.t == 0:
            raise RuntimeError("requires track=True and at least one iteration")
        return {isid: s / float(self.t) for isid, s in self.mu_sum.items()}

    def u_bar(self) -> np.ndarray:
        """Time-average U^E: (1/T) sum_t U^E(sigma^t) per history (p0 view)."""
        if not self.track or self.t == 0:
            raise RuntimeError("requires track=True and at least one iteration")
        return self.u_sum / float(self.t)


class PBECFRAvgBelief(PBECFRTab):
    """Average-strategy beliefs: mu^t = mu(sigma-bar^t) at every rebuild."""

    def _rebuild_beliefs(self) -> None:
        sigma_bar = self.avg_sigma()
        order = construct_order_given_profile(self.tree, sigma_bar,
                                              self.theta_supp)
        self.mu = update_beliefs(self.tree, sigma_bar, order,
                                 self.theta_supp)
        self.rebuild_touches += 2 * self.tree.n_histories


class PBECFRGrowWindow(PBECFRTab):
    """Sparse rebuilds at t in {1, 2, 4, 8, ...} from the current sigma^{t+1}."""

    def __init__(self, tree: EFGTree, theta_supp: float = 0.0) -> None:
        super().__init__(tree, rebuild_every=1, theta_supp=theta_supp)
        self._next_rebuild_t: int = 1

    def _rebuild_beliefs(self) -> None:
        if self.t < self._next_rebuild_t:
            return
        super()._rebuild_beliefs()
        while self._next_rebuild_t <= self.t:
            self._next_rebuild_t *= 2


class VanillaCFRSimpleAvg(VanillaCFR):
    """Vanilla CFR whose average strategy is the simple average of sigma^t."""

    def __init__(self, tree: EFGTree) -> None:
        super().__init__(tree)
        self.strategy_sum_simple: Dict[int, np.ndarray] = {
            isid: np.zeros(iset.n_actions)
            for isid, iset in tree.infosets.items()
        }

    def iteration(self) -> None:
        prev = {isid: s.copy() for isid, s in self.sigma.items()}
        super().iteration()
        for isid, s in prev.items():
            self.strategy_sum_simple[isid] += s

    def avg_sigma(self) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for isid, s in self.strategy_sum_simple.items():
            tot = s.sum()
            out[isid] = (np.full(len(s), 1.0 / len(s)) if tot <= 0.0
                         else s / tot)
        return out


# Solver configurations used in the paper's repair experiments.
ARMS: Dict[str, Dict[str, Any]] = {
    "paper": {"cls": "variant", "kw": {}},
    "paper_reachavg": {"cls": "variant", "kw": {"avg": "reach"}},
    "vanilla": {"cls": "vanilla", "kw": {}},
    "vanilla_simple": {"cls": "vanilla_simple", "kw": {}},
    "avg_belief": {"cls": "avg_belief", "kw": {}},
    "grow_window": {"cls": "grow_window", "kw": {}},
    "pbe_cfr_plus": {"cls": "variant",
                     "kw": {"rm_plus": True, "avg_power": 1.0}},
    "pbe_dcfr": {"cls": "variant",
                 "kw": {"discount": (1.5, 0.0), "avg_power": 2.0}},
    "damp0.1": {"cls": "variant", "kw": {"belief_damp": 0.1}},
    "damp0.3": {"cls": "variant", "kw": {"belief_damp": 0.3}},
    "damp0.5": {"cls": "variant", "kw": {"belief_damp": 0.5}},
    "reach_regret": {"cls": "variant", "kw": {"regret_reach_weight": True}},
}


def make_solver(arm: str, tree: EFGTree) -> Tuple[Any, bool]:
    """Instantiate the solver for ``arm``; returns (solver, is_pbe)."""
    spec = ARMS[arm]
    cls = spec["cls"]
    if cls == "variant":
        return PBECFRVariant(tree, **spec["kw"]), True
    if cls == "vanilla":
        return VanillaCFR(tree), False
    if cls == "vanilla_simple":
        return VanillaCFRSimpleAvg(tree), False
    if cls == "avg_belief":
        return PBECFRAvgBelief(tree, rebuild_every=1), True
    if cls == "grow_window":
        return PBECFRGrowWindow(tree), True
    raise ValueError(arm)
