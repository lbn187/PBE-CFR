"""Repair variants on Kuhn / G_CE / Leduc-3 at T = 1e4 (checkpoint grid
500, 1000, 2000, 5000, 10000).

Prints, per arm: R*(sigma-bar, mu(sigma-bar)), R*(sigma-bar, mu-bar) for
tracked PBE arms ("return mu-bar"), last-iterate R*, exploitability and the
log-log slope of R*.
"""
import argparse
import time

from pbe.efg import build_tree
from pbe.games import GCE, KuhnPoker, LeducAdapter, LeducConfig
from pbe.metrics import bound_value, evaluate, loglog_slope
from pbe.variants import ARMS, make_solver

GAMES = {"kuhn": KuhnPoker, "gce": GCE,
         "leduc3": lambda: LeducAdapter(LeducConfig(n_ranks=3))}
T_GRID = (500, 1000, 2000, 5000, 10000)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", default="kuhn,gce")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--T", type=int, default=10_000)
    a = ap.parse_args()
    grid = [t for t in T_GRID if t < a.T] + [a.T]
    for g in a.games.split(","):
        tree = build_tree(GAMES[g]())
        print(f"== {g}: bound at T={a.T} is {bound_value(tree, a.T):.4f}")
        print(f"{'arm':>16} {'R*':>9} {'R*(mubar)':>10} {'R*last':>9} "
              f"{'expl':>9} {'slope':>7} {'sec':>6}")
        for arm in a.arms.split(","):
            solver, is_pbe = make_solver(arm, tree)
            t0 = time.time()
            recs = []
            for target in grid:
                while solver.t < target:
                    solver.iteration()
                recs.append(evaluate(tree, solver, is_pbe))
            r = recs[-1]
            mb = r.get("rstar_mubar_max")
            slope = loglog_slope([c["T"] for c in recs],
                                 [c["rstar_max"] for c in recs])
            print(f"{arm:>16} {r['rstar_max']:>9.4f} "
                  f"{'-' if mb is None else f'{mb:.4f}':>10} "
                  f"{r['rstar_last_max']:>9.4f} {r['expl']:>9.5f} "
                  f"{slope:>7.2f} {time.time() - t0:>6.1f}")
