"""PBE-CFR on Leduc hold'em (3 ranks): R* vs the claimed bound.

Paper: R* ~ 5.71 at T = 1e4 against the bound 0.78. Takes a few minutes.
"""
import argparse

from _common import run_and_report
from pbe.games import LeducAdapter, LeducConfig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=10_000)
    a = ap.parse_args()
    grid = [t for t in (100, 1000, a.T) if t <= a.T]
    run_and_report(LeducAdapter(LeducConfig(n_ranks=3)), grid)
