"""UpdateBeliefs (Alg. C.3 of PBE-CFR): on-path Bayes, off-path uniform
over the most plausible nodes of the infoset.

For each infoset I with r(I, sigma) = sum_{h in I} r(h, sigma):
  r(I) > 0 (on-path):  mu(h|I) = r(h, sigma) / r(I, sigma);
  otherwise (off-path): uniform over the minimum-level nodes of I under
  the plausibility order (``pbe.plausibility``).

``theta_supp`` generalizes the on/off test to treat edges with
sigma <= theta as zero; theta = 0 (default) is the paper's algorithm.
"""
import logging
from typing import Dict

import numpy as np

from pbe.plausibility import PlausibilityOrder
from pbe.efg import EFGTree, reach_probs

logger = logging.getLogger(__name__)

__all__ = ["update_beliefs"]


def update_beliefs(
    tree: EFGTree,
    sigma: Dict[int, np.ndarray],
    order: PlausibilityOrder,
    theta_supp: float = 0.0,
) -> Dict[int, np.ndarray]:
    """Compute the belief system mu as in Alg. C.3.

    Args:
        tree: explicit EFG tree.
        sigma: infoset_id -> action probability vector.
        order: plausibility order built from the same sigma / theta_supp.
        theta_supp: support threshold; edges with sigma <= theta count as 0.

    Returns:
        infoset_id -> belief vector aligned with InfoSet.hist_ids,
        summing to one within each infoset.
    """
    reach = reach_probs(tree, sigma)  # (n, 3): own_p0, own_p1, chance
    full_reach = reach[:, 0] * reach[:, 1] * reach[:, 2]

    # support reach: with theta > 0, decision edges sigma <= theta count as 0
    if theta_supp > 0.0:
        supp_pos = np.ones(tree.n_histories, dtype=bool)
        for node in tree.histories:
            if node.infoset_id < 0:
                continue
            probs = sigma[node.infoset_id]
            for k, cid in enumerate(node.children):
                if float(probs[k]) <= theta_supp:
                    supp_pos[cid] = False
        # propagate top-down (DFS order: parents first)
        for node in tree.histories:
            if node.parent_id >= 0 and not supp_pos[node.parent_id]:
                supp_pos[node.id] = False
        on_mass = np.where(supp_pos, full_reach, 0.0)
    else:
        on_mass = full_reach

    mu: Dict[int, np.ndarray] = {}
    n_off = 0
    for isid, iset in tree.infosets.items():
        r_i = float(sum(on_mass[h] for h in iset.hist_ids))
        if r_i > 0.0:
            # on-path: Bayes (Alg. C.3 L19-20). By perfect recall the own
            # reach is a common factor in I, so this equals normalizing
            # opponent x chance reach.
            vec = np.array([full_reach[h] for h in iset.hist_ids])
            mu[isid] = vec / vec.sum()
        else:
            # off-path: uniform over the most plausible level (L5-18)
            n_off += 1
            levels = np.array([order.level_of[h] for h in iset.hist_ids])
            mask = (levels == levels.min()).astype(np.float64)
            mu[isid] = mask / mask.sum()
    logger.debug("update_beliefs: %d infosets, %d off-path",
                 len(tree.infosets), n_off)
    return mu
