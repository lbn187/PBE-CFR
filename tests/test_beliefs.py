"""UpdateBeliefs: hand-computed on-path Bayes and off-path uniformity."""
import logging
from typing import Dict, List

import numpy as np

from pbe.beliefs import update_beliefs
from pbe.plausibility import (
    construct_order_given_profile,
)
from pbe.efg import (
    EFGTree,
    build_tree,
    reach_probs,
    uniform_sigma,
)
from pbe.games import (
    KuhnPoker,
    LeducAdapter,
    LeducConfig,
)

logger = logging.getLogger("test_beliefs")

SEED = 42


def _sigma_by_key(tree: EFGTree, table: Dict[str, List[float]]):
    sigma = uniform_sigma(tree)
    for isid, iset in tree.infosets.items():
        if iset.key in table:
            sigma[isid] = np.asarray(table[iset.key], dtype=float)
    return sigma


def _iset_by_key(tree: EFGTree, key: str):
    for iset in tree.infosets.values():
        if iset.key == key:
            return iset
    raise KeyError(key)


def test_onpath_bayes_manual() -> None:
    """On-path Bayes: Kuhn, P1 holds Q facing a bet.

    P0 bets with J 1/3, Q 0, K 1. Infoset P1|1|b has (J,Q)b and (K,Q)b,
    chance 1/6 each: mu ~ (1/6 * 1/3, 1/6 * 1) => (0.25, 0.75).
    """
    tree = build_tree(KuhnPoker())
    table = {
        "P0|0|": [2 / 3, 1 / 3],  # J: bet 1/3
        "P0|1|": [1.0, 0.0],      # Q: never bets
        "P0|2|": [0.0, 1.0],      # K: always bets
    }
    sigma = _sigma_by_key(tree, table)
    order = construct_order_given_profile(tree, sigma)
    mu = update_beliefs(tree, sigma, order)
    iset = _iset_by_key(tree, "P1|1|b")
    # recover each node's deal from the path
    cards = []
    for hid in iset.hist_ids:
        path = tree.path_to_root(hid)
        cards.append(tree.histories[path[1]].incoming_action)
    want = {(0, 1): 0.25, (2, 1): 0.75}
    for card, p in zip(cards, mu[iset.id]):
        assert abs(p - want[tuple(card)]) < 1e-12, \
            f"Bayes mismatch: deal={card}, μ={p}, want={want[tuple(card)]}"
    logger.info("test_onpath_bayes_manual PASS")


def test_offpath_uniform_manual() -> None:
    """Off-path: P0 never bets, so P1|1|b is off-path.

    Both nodes are at level 1 (one zero-probability bet edge): mu = [0.5, 0.5].
    """
    tree = build_tree(KuhnPoker())
    table = {f"P0|{c}|": [1.0, 0.0] for c in range(3)}
    sigma = _sigma_by_key(tree, table)
    order = construct_order_given_profile(tree, sigma)
    mu = update_beliefs(tree, sigma, order)
    iset = _iset_by_key(tree, "P1|1|b")
    assert np.allclose(mu[iset.id], [0.5, 0.5]), mu[iset.id]
    logger.info("test_offpath_uniform_manual PASS")


def _random_sparse_sigma(tree: EFGTree, rng, p_zero: float = 0.5):
    sigma = {}
    for isid, iset in tree.infosets.items():
        w = rng.random(iset.n_actions) + 1e-3
        mask = rng.random(iset.n_actions) < p_zero
        if mask.all():
            mask[int(rng.integers(iset.n_actions))] = False
        w[mask] = 0.0
        sigma[isid] = w / w.sum()
    return sigma


def test_belief_properties() -> None:
    """Properties on Kuhn and Leduc-3 with random sparse sigma.

    mu sums to one and is nonnegative; on-path mu(h) ~ r(h, sigma);
    off-path support is exactly the minimum level, with equal weights.
    """
    games = [("Kuhn", build_tree(KuhnPoker())),
             ("Leduc-3", build_tree(LeducAdapter(LeducConfig(n_ranks=3))))]
    rng = np.random.default_rng(SEED)
    n_on = n_off = 0
    for name, tree in games:
        for _ in range(5):
            sigma = _random_sparse_sigma(tree, rng)
            order = construct_order_given_profile(tree, sigma)
            mu = update_beliefs(tree, sigma, order)
            reach = reach_probs(tree, sigma)
            full = reach[:, 0] * reach[:, 1] * reach[:, 2]
            for isid, iset in tree.infosets.items():
                bel = mu[isid]
                assert abs(bel.sum() - 1.0) < 1e-9, f"{name}:{iset.key}"
                assert (bel >= 0).all()
                r_h = np.array([full[h] for h in iset.hist_ids])
                if r_h.sum() > 0:
                    n_on += 1
                    assert np.allclose(bel, r_h / r_h.sum()), \
                        f"{name}:{iset.key} on-path Bayes mismatch"
                else:
                    n_off += 1
                    lv = np.array([order.level_of[h]
                                   for h in iset.hist_ids])
                    support = bel > 0
                    assert (lv[support] == lv.min()).all(), \
                        f"{name}:{iset.key} off-path support beyond min level"
                    assert (support == (lv == lv.min())).all(), \
                        f"{name}:{iset.key} off-path support misses min level"
                    vals = bel[support]
                    assert np.allclose(vals, vals[0]), \
                        f"{name}:{iset.key} off-path not uniform"
    assert n_off > 0, "no off-path infoset covered"
    logger.info("test_belief_properties PASS (on=%d, off=%d)", n_on, n_off)

