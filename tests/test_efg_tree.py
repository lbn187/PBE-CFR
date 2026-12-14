"""EFG tree construction: exact Kuhn counts and Leduc-3 consistency.

Kuhn: root chance + 6 deals, each with 4 decision nodes and 5 terminals,
so |H| = 1 + 6 * 9 = 55, 30 terminals, 12 infosets.
"""
import logging

import numpy as np

from pbe.efg import (
    CHANCE,
    build_tree,
    reach_probs,
    uniform_sigma,
)
from pbe.games import (
    KuhnPoker,
    KuhnState,
    LeducAdapter,
    LeducConfig,
)

logger = logging.getLogger("test_efg_tree")

SEED = 42


def random_sparse_sigma(tree, rng, p_zero: float = 0.4):
    """Random sparse strategy (some actions exactly 0, at least one > 0)."""
    sigma = {}
    for isid, iset in tree.infosets.items():
        w = rng.random(iset.n_actions) + 1e-3
        mask = rng.random(iset.n_actions) < p_zero
        if mask.all():
            mask[int(rng.integers(iset.n_actions))] = False
        w[mask] = 0.0
        sigma[isid] = w / w.sum()
    return sigma


def check_tree_consistency(tree, name: str) -> None:
    """Terminal reach sums to 1 (uniform and sparse sigma); pointers agree."""
    rng = np.random.default_rng(SEED)
    for tag, sigma in (("uniform", uniform_sigma(tree)),
                       ("sparse", random_sparse_sigma(tree, rng))):
        reach = reach_probs(tree, sigma)
        full = reach[:, 0] * reach[:, 1] * reach[:, 2]
        total = sum(full[t] for t in tree.terminal_ids())
        assert abs(total - 1.0) < 1e-9, \
            f"{name}/{tag}: terminal reach sum = {total} != 1"
    for node in tree.histories:
        for cid in node.children:
            assert tree.histories[cid].parent_id == node.id
        if node.infoset_id >= 0:
            iset = tree.infosets[node.infoset_id]
            assert len(node.children) == iset.n_actions
            assert node.id in iset.hist_ids
    logger.info("%s: consistent (|H|=%d, |I|=%d, terminals=%d)",
                name, tree.n_histories, len(tree.infosets),
                len(tree.terminal_ids()))


def test_kuhn() -> None:
    game = KuhnPoker()
    tree = build_tree(game)
    assert tree.n_histories == 55, f"Kuhn |H|={tree.n_histories} != 55"
    assert len(tree.terminal_ids()) == 30
    assert len(tree.infosets) == 12
    n_p0 = sum(1 for i in tree.infosets.values() if i.player == 0)
    assert n_p0 == 6 and len(tree.infosets) - n_p0 == 6
    assert tree.histories[0].player == CHANCE
    # spot-check payoffs (player-0 view)
    assert game.returns(KuhnState(cards=(2, 0), history="cc")) == [1.0, -1.0]
    assert game.returns(KuhnState(cards=(0, 2), history="bc")) == [-2.0, 2.0]
    assert game.returns(KuhnState(cards=(2, 0), history="bf")) == [1.0, -1.0]
    assert game.returns(KuhnState(cards=(2, 0), history="cbf")) == \
        [-1.0, 1.0]
    check_tree_consistency(tree, "Kuhn")


def test_leduc3() -> None:
    tree = build_tree(LeducAdapter(LeducConfig(n_ranks=3)))
    check_tree_consistency(tree, "Leduc-3")
    n_infosets = len(tree.infosets)
    # Suits are aggregated (OpenSpiel distinguishes suits: 936). By hand:
    # round 1: 3 hands x 6 contexts; round 2: 3 hands x 3 boards x 5
    # round-1 lines x 6 contexts; 18 + 270 = 288.
    assert n_infosets == 288, f"Leduc-3 |I|={n_infosets} != 288"
    logger.info("Leduc-3 infosets=%d", n_infosets)
    terms = tree.terminal_ids()
    assert len(terms) > 0
    assert any(tree.histories[t].payoff != 0.0 for t in terms)

