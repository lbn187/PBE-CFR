# Averaging Beliefs Is Not Believing the Average: A Counterexample to PBE-CFR

Code for the AAAI 2027 paper by Boning Li and Longbo Huang (Tsinghua University).

PBE-CFR (Konicki, Chakraborty & Wellman, AAMAS 2026) runs CFR with believed
regrets and rebuilds beliefs from the current strategy every iteration, and
claims that the returned assessment (average strategy sigma-bar with beliefs
mu(sigma-bar)) has regret O(Delta_u |A| / sqrt(T)).
We show that the internal regret does decay at this rate while the regret of
the returned assessment, R\*, does not: the average of the per-iteration
beliefs differs from the belief induced by the average strategy.
This repository contains a reference implementation of PBE-CFR, the games
and metrics used in the paper, the repair variants, and an
interval-arithmetic certificate of the failure on the bluff game G_CE.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Requires Python >= 3.8, NumPy and mpmath.

## Package layout

| Module | Contents |
|---|---|
| `pbe/efg.py` | explicit game tree, reach probabilities |
| `pbe/games.py`, `pbe/leduc.py` | Kuhn poker, Leduc hold'em (3 ranks), bluff game G_CE |
| `pbe/random_games.py` | random generated games of the PBE-CFR paper's domain |
| `pbe/plausibility.py` | plausibility order (PBE-CFR Alg. B.4) |
| `pbe/beliefs.py` | UpdateBeliefs (PBE-CFR Alg. C.3) |
| `pbe/pbe_cfr.py` | PBE-CFR, vanilla CFR, exact exploitability |
| `pbe/variants.py` | repair variants |
| `pbe/metrics.py` | internal regret, output regret R\*, decomposition, bound |
| `pbe/certified.py` | interval-arithmetic lower bounds on R\* for G_CE |

## Reproducing the paper

Run from the repository root (each script has `--help`).

| Script | Paper result | Expected output | Time |
|---|---|---|---|
| `python examples/run_kuhn.py` | Kuhn poker, R\* vs bound at T = 1e4 | R\* = 0.454, bound 0.08 | seconds |
| `python examples/run_gce.py` | G_CE, R\* vs bound | R\* = 0.180 at T = 1e4, bound 0.08 | seconds |
| `python examples/run_leduc3.py` | Leduc-3, R\* vs bound at T = 1e4 | R\* = 5.71, bound 0.78 | ~2 min |
| `python examples/certify_gce.py` | certified lower bounds on G_CE | R\* >= 0.14836 on T in [1e3, 1e5], >= 0.17284 on [1e4, 1e5] | ~40 s |
| `python examples/run_random_games.py` | 12 random games (appendix) | 5/12 violate the bound, max factor 4.77 | ~1 min |
| `python examples/run_variants.py` | repair variants (Kuhn, G_CE; add `--games leduc3`) | table of R\*, R\*(sigma-bar, mu-bar), last-iterate R\*, exploitability | minutes |

Variant names in `pbe/variants.py`: `avg_belief` (average-strategy beliefs),
`grow_window` and `PBECFRTab(rebuild_every=k)` (sparse rebuilds),
`pbe_cfr_plus` (PBE-CFR+), `pbe_dcfr` (PBE-DCFR), `damp0.1/0.3/0.5`
(damped beliefs), the `rstar_mubar_max` column (return mu-bar),
the `rstar_last_max` column (last iterate) and `reach_regret`
(reach-weighted regret).

## Citation

```bibtex
@inproceedings{li2027averaging,
  title     = {Averaging Beliefs Is Not Believing the Average: A Counterexample to {PBE-CFR}},
  author    = {Li, Boning and Huang, Longbo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`.
