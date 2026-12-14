"""PBE-CFR on 12 random generated games (paper appendix).

Seeds 20260708..20260719: four per stochastic-round group
(0,), (0,1), (0,1,2); one round played; T = 1e4. Reports R* / bound with
bound = Delta_u * 4 / sqrt(T). Paper: 5/12 violate, max factor 4.77.
"""
import argparse

from pbe.efg import build_tree
from pbe.metrics import bound_value, output_regret
from pbe.pbe_cfr import PBECFRTab
from pbe.random_games import (
    DEFAULT_GROUPS,
    RandomDomainGame,
    generate_random_domain_params,
)

BASE_SEED = 20260708

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=10_000)
    ap.add_argument("--per-group", type=int, default=4)
    a = ap.parse_args()
    seed = BASE_SEED
    factors = []
    for gi, group in enumerate(DEFAULT_GROUPS, start=1):
        for _ in range(a.per_group):
            tree = build_tree(RandomDomainGame(
                generate_random_domain_params(seed, list(group))))
            solver = PBECFRTab(tree)
            for _ in range(a.T):
                solver.iteration()
            rstar = output_regret(tree, solver.avg_sigma())
            factor = rstar / bound_value(tree, a.T)
            factors.append(factor)
            print(f"G{gi} seed={seed} R*={rstar:.4f} factor={factor:.3f}"
                  f"{'  VIOLATES' if factor > 1 else ''}", flush=True)
            seed += 1
    print(f"{sum(f > 1 for f in factors)}/{len(factors)} violate; "
          f"max factor {max(factors):.2f}")
