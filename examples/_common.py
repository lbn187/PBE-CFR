"""Shared helper for the examples: run PBE-CFR and print R* vs the bound."""
import time
from typing import Any, Sequence

from pbe.efg import build_tree
from pbe.metrics import bound_value, internal_regret, output_regret
from pbe.pbe_cfr import PBECFRTab


def run_and_report(game: Any, checkpoints: Sequence[int]) -> float:
    """Run paper PBE-CFR; print R*, R^T_imm and the bound at checkpoints."""
    tree = build_tree(game)
    solver = PBECFRTab(tree)
    print(f"|H|={tree.n_histories} |I|={len(tree.infosets)}")
    print(f"{'T':>8} {'R*(out)':>10} {'R^T_imm':>10} {'bound':>10} "
          f"{'R*/bound':>9}")
    t0 = time.time()
    rstar = float("nan")
    for target in sorted(checkpoints):
        while solver.t < target:
            solver.iteration()
        rstar = output_regret(tree, solver.avg_sigma())
        bound = bound_value(tree, solver.t)
        print(f"{solver.t:>8} {rstar:>10.5f} {internal_regret(solver):>10.5f}"
              f" {bound:>10.5f} {rstar / bound:>9.2f}")
    print(f"wall {time.time() - t0:.1f}s")
    return rstar
