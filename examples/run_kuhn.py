"""PBE-CFR on Kuhn poker: output regret R* vs the claimed bound.

Paper: R* ~ 0.454 at T = 1e4 against the bound 4*2/sqrt(T) = 0.08.
"""
import argparse

from _common import run_and_report
from pbe.games import KuhnPoker

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=10_000)
    a = ap.parse_args()
    grid = [t for t in (100, 1000, a.T) if t <= a.T]
    run_and_report(KuhnPoker(), grid)
