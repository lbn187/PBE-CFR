"""PBE-CFR on Kuhn poker: the paper's counterexample behaviour.

Internal believed regret R^T_imm decays like O(1/sqrt(T)), but the output
regret R*(sigma-bar, mu(sigma-bar)) of the returned assessment stays near
0.45, far above the claimed bound Delta_u * |A| / sqrt(T). Vanilla CFR on
the same tree converges, which validates the tree, metric and
best-response code.
"""
import numpy as np

from pbe.efg import build_tree
from pbe.games import KuhnPoker
from pbe.metrics import bound_value, internal_regret, output_regret
from pbe.pbe_cfr import PBECFRTab, VanillaCFR, exploitability

T_FULL = 10_000


def test_kuhn_counterexample() -> None:
    tree = build_tree(KuhnPoker())
    solver = PBECFRTab(tree)
    for _ in range(T_FULL):
        solver.iteration()
    sigma_avg = solver.avg_sigma()
    for vec in sigma_avg.values():
        assert np.all(vec >= -1e-12) and abs(vec.sum() - 1.0) < 1e-9
    bound = bound_value(tree, T_FULL)
    assert abs(bound - 0.08) < 1e-12
    assert internal_regret(solver) < bound
    rstar = output_regret(tree, sigma_avg)
    assert 0.40 < rstar < 0.50, rstar
    assert rstar > 5 * bound


def test_vanilla_cfr_kuhn_converges() -> None:
    tree = build_tree(KuhnPoker())
    vanilla = VanillaCFR(tree)
    for _ in range(T_FULL):
        vanilla.iteration()
    assert exploitability(tree, vanilla.avg_sigma()) < 5e-3
