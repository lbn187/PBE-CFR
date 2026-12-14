"""Regret metrics: internal regret, output regret R*, decomposition, bound.

- Local believed regret at I: max_a U^B(sigma|_{I->a}, mu | I) - U^B(sigma, mu | I),
  with U^B(sigma, mu | I) = sum_{h in I} mu(h|I) U^E(sigma | h).
- Output regret R* = max_I of the local believed regret of the returned
  pair (sigma-bar, mu(sigma-bar)), with mu(sigma-bar) from Alg. B.4 + C.3.
- Internal regret R^T_imm = max_I max_a cum_regret / T.
- ``decompose``: per-infoset split of the gap R* - R^T_imm into a belief
  (Jensen) term, a multilinearity term and a cross term.
- ``bound_value``: the claimed bound Delta_u * |A| / sqrt(T).
"""
import logging
import math
from typing import Any, Dict, Sequence

import numpy as np

from pbe.beliefs import update_beliefs
from pbe.efg import CHANCE, TERMINAL, EFGTree, reach_probs
from pbe.pbe_cfr import exploitability, utility_range
from pbe.plausibility import construct_order_given_profile

logger = logging.getLogger(__name__)

__all__ = ["expected_utilities", "local_believed_regret", "posterior_beliefs",
           "output_regret", "internal_regret", "infoset_reach",
           "decision_below", "decompose", "evaluate", "bound_value",
           "loglog_slope"]


def expected_utilities(tree: EFGTree,
                       sigma: Dict[int, np.ndarray]) -> np.ndarray:
    """Bottom-up U^E(sigma | h) for every history (player-0 view)."""
    u = np.zeros(tree.n_histories, dtype=np.float64)
    for node in reversed(tree.histories):
        if node.player == TERMINAL:
            u[node.id] = node.payoff
        elif node.player == CHANCE:
            assert node.chance_probs is not None
            u[node.id] = sum(p * u[c] for p, c in
                             zip(node.chance_probs, node.children))
        else:
            probs = sigma[node.infoset_id]
            u[node.id] = sum(float(probs[k]) * u[c]
                             for k, c in enumerate(node.children))
    return u


def local_believed_regret(tree: EFGTree, sigma: Dict[int, np.ndarray],
                          mu: Dict[int, np.ndarray]) -> Dict[int, float]:
    """Per-infoset local believed regret max_a U^B(I->a) - U^B(I) (>= 0)."""
    u = expected_utilities(tree, sigma)
    out: Dict[int, float] = {}
    for isid, iset in tree.infosets.items():
        sign = 1.0 if iset.player == 0 else -1.0
        bel = mu[isid]
        ub_a = np.zeros(iset.n_actions)
        for w, hid in zip(bel, iset.hist_ids):
            node = tree.histories[hid]
            for k, cid in enumerate(node.children):
                ub_a[k] += float(w) * sign * u[cid]
        probs = np.asarray(sigma[isid], dtype=float)
        ub_sigma = float(np.dot(probs, ub_a))
        out[isid] = float(ub_a.max() - ub_sigma)
    return out


def posterior_beliefs(tree: EFGTree,
                      sigma: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """mu(sigma) = Alg. B.4 + C.3 with theta = 0."""
    order = construct_order_given_profile(tree, sigma, 0.0)
    return update_beliefs(tree, sigma, order, 0.0)


def output_regret(tree: EFGTree, sigma: Dict[int, np.ndarray]) -> float:
    """R*(sigma, mu(sigma)) = max_I local believed regret."""
    return max(local_believed_regret(tree, sigma,
                                     posterior_beliefs(tree, sigma)).values())


def internal_regret(solver: Any) -> float:
    """R^T_imm = max_I max_a cum_regret(I, a) / T."""
    return float(max(float(np.max(r)) / float(solver.t)
                     for r in solver.cum_regret.values()))


def infoset_reach(tree: EFGTree,
                  sigma: Dict[int, np.ndarray]) -> Dict[int, float]:
    """pi(I) = sum_{h in I} r(h, sigma) (chance and both players)."""
    r = reach_probs(tree, sigma)
    full = r[:, 0] * r[:, 1] * r[:, 2]
    return {isid: float(sum(full[h] for h in iset.hist_ids))
            for isid, iset in tree.infosets.items()}


def decision_below(tree: EFGTree) -> Dict[int, Dict[str, bool]]:
    """Whether any (resp. own) decision node lies below each infoset."""
    out: Dict[int, Dict[str, bool]] = {}
    for isid, iset in tree.infosets.items():
        any_dec = False
        own_dec = False
        stack = [c for h in iset.hist_ids for c in tree.histories[h].children]
        while stack:
            nid = stack.pop()
            node = tree.histories[nid]
            if node.player not in (CHANCE, TERMINAL):
                any_dec = True
                if node.player == iset.player:
                    own_dec = True
            stack.extend(node.children)
        out[isid] = {"any": any_dec, "own": own_dec}
    return out


def _believed_action_values(tree: EFGTree, u: np.ndarray, isid: int,
                            mu: np.ndarray) -> np.ndarray:
    iset = tree.infosets[isid]
    sign = 1.0 if iset.player == 0 else -1.0
    ub_a = np.zeros(iset.n_actions)
    for w, hid in zip(mu, iset.hist_ids):
        node = tree.histories[hid]
        for k, cid in enumerate(node.children):
            ub_a[k] += float(w) * sign * u[cid]
    return ub_a


def decompose(tree: EFGTree, solver: Any) -> Dict[str, Dict[str, Any]]:
    """Per-infoset regrets (each a max over actions) for a tracked solver.

    a = max_a cum_regret_a / T            internal regret (sigma^t, mu^t)
    b = max_a sum_h mu-bar(h)[u-bar(ha) - u-bar(h)]
    c = R(sigma-bar, mu-bar)
    d = R(sigma-bar, mu(sigma-bar))        output regret
    d - a = (d - c) [Jensen / belief] + (c - b) [multilinear] + (b - a) [cross].
    """
    T = float(solver.t)
    mu_bar = solver.mu_bar()
    u_bar = solver.u_bar()
    sbar = solver.avg_sigma()
    mu_sbar = posterior_beliefs(tree, sbar)
    u_sbar = expected_utilities(tree, sbar)
    below = decision_below(tree)
    out: Dict[str, Dict[str, Any]] = {}
    for isid, iset in tree.infosets.items():
        sign = 1.0 if iset.player == 0 else -1.0
        a = float(np.max(solver.cum_regret[isid]) / T)
        ub_bar = _believed_action_values(tree, u_bar, isid, mu_bar[isid])
        ub_bar_sigma = float(sum(float(w) * sign * u_bar[h]
                                 for w, h in zip(mu_bar[isid], iset.hist_ids)))
        b = float(ub_bar.max() - ub_bar_sigma)
        ub_c = _believed_action_values(tree, u_sbar, isid, mu_bar[isid])
        c = float(ub_c.max() - float(np.dot(sbar[isid], ub_c)))
        ub_d = _believed_action_values(tree, u_sbar, isid, mu_sbar[isid])
        d = float(ub_d.max() - float(np.dot(sbar[isid], ub_d)))
        out[iset.key] = {"player": iset.player, "a": a, "b": b, "c": c,
                         "d": d, "jensen": d - c, "multilinear": c - b,
                         "cross": b - a,
                         "decision_below_any": below[isid]["any"],
                         "decision_below_own": below[isid]["own"]}
    return out


def evaluate(tree: EFGTree, solver: Any, is_pbe: bool) -> Dict[str, Any]:
    """All assessment quantities at the solver's current T.

    rstar_max: R*(sigma-bar, mu(sigma-bar)); rstar_last_max: last iterate
    R*(sigma^T, mu(sigma^T)); internal_rt_max: R^T_imm; expl / expl_last:
    exploitability. For tracked PBE solvers also rstar_mubar_max
    (R*(sigma-bar, mu-bar), the "return mu-bar" repair), its consistency
    cost max_I ||mu-bar - mu(sigma-bar)||_1 and the decomposition.
    """
    sbar = solver.avg_sigma()
    mu_sbar = posterior_beliefs(tree, sbar)
    reg = local_believed_regret(tree, sbar, mu_sbar)
    reach = infoset_reach(tree, sbar)
    keys = {isid: tree.infosets[isid].key for isid in tree.infosets}
    vals = np.array(list(reg.values()))
    rec: Dict[str, Any] = {
        "T": int(solver.t),
        "rstar_max": float(vals.max()), "rstar_mean": float(vals.mean()),
        "rstar_by_infoset": {keys[i]: float(v) for i, v in reg.items()},
        "reach_by_infoset": {keys[i]: reach[i] for i in reach},
        "expl": float(exploitability(tree, sbar)),
    }
    last = solver.sigma
    reg_last = local_believed_regret(tree, last, posterior_beliefs(tree, last))
    rec["rstar_last_max"] = float(max(reg_last.values()))
    rec["expl_last"] = float(exploitability(tree, last))
    rec["internal_rt_max"] = internal_regret(solver)
    if is_pbe and getattr(solver, "track", False):
        mu_bar = solver.mu_bar()
        reg_mb = local_believed_regret(tree, sbar, mu_bar)
        rec["rstar_mubar_max"] = float(max(reg_mb.values()))
        rec["consistency_cost_max"] = float(max(
            float(np.abs(mu_bar[i] - mu_sbar[i]).sum()) for i in mu_bar))
        rec["decomp"] = decompose(tree, solver)
    return rec


def bound_value(tree: EFGTree, t: int) -> float:
    """Claimed bound Delta_u * max_I |A(I)| / sqrt(T)."""
    delta_u = utility_range(tree)
    max_actions = max(iset.n_actions for iset in tree.infosets.values())
    return float(delta_u * max_actions / math.sqrt(float(t)))


def loglog_slope(ts: Sequence[int], ys: Sequence[float]) -> float:
    """Least-squares slope in log-log space (nan if any y <= 0)."""
    y = np.asarray(ys, dtype=np.float64)
    if np.any(y <= 0.0):
        return float("nan")
    coef = np.polyfit(np.log(np.asarray(ts, dtype=np.float64)), np.log(y), 1)
    return float(coef[0])
