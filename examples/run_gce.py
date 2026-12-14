"""PBE-CFR on the bluff game G_CE (L, G, F) = (2, 2, 1): R* vs the bound."""
import argparse

from _common import run_and_report
from pbe.games import GCE, GCEConfig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=10_000)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--G", type=int, default=2)
    ap.add_argument("--F", type=int, default=1)
    a = ap.parse_args()
    grid = [t for t in (100, 1000, a.T) if t <= a.T]
    run_and_report(GCE(GCEConfig(a.L, a.G, a.F)), grid)
