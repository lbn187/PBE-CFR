"""Certified lower bounds on R* of PBE-CFR on G_CE (interval arithmetic).

Paper: R* >= 0.14836 for all T in [1e3, 1e5] and >= 0.17284 for all T in
[1e4, 1e5]. Takes about 40 s at T = 1e5 (800 digits).
"""
import argparse
import logging

from pbe.certified import CertConfig, certified_window_min, run_certified

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tmax", type=int, default=100_000)
    ap.add_argument("--dps", type=int, default=800,
                    help="decimal precision (paper run: 800)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    eng, dps = run_certified(CertConfig(t_max=a.tmax, dps=a.dps,
                                        max_dps=max(1600, a.dps)))
    print(f"precision {dps} digits, max interval width {eng.max_width:.2e}")
    for t_lo in (1000, 10000):
        if t_lo <= a.tmax:
            res = certified_window_min(eng.r_i1_lo, t_lo, a.tmax)
            print(f"min R*(I1) over T in [{t_lo}, {a.tmax}] >= "
                  f"{res['min_lo']:.6f} (attained at T={res['argmin_T']})")
    print(f"R*(I1) at T={a.tmax} in [{eng.r_i1_lo[-1]:.6f}, "
          f"{eng.r_i1_hi[-1]:.6f}]")
