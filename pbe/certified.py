"""Certified lower bounds on R* of PBE-CFR on G_CE via interval arithmetic.

On G_CE, PBE-CFR (``PBECFRTab``, Alg. C.1 timing) reduces exactly to a
deterministic map on 6 cumulative regrets and 3 strategy sums: s = P(S bets),
x = P(W bets), y = P(call), and the P1 belief mu = s / (s + x). ``IvEngine``
runs this map in ``mpmath.iv`` interval arithmetic (outward rounding), so
every iterate is enclosed by an interval. At each T it encloses
R*(sigma-bar^T, I1), the output regret at P1's infoset, and converts the
lower endpoint to the largest binary64 number not above it. A failed
branch decision (interval straddling a regret-matching branch) or an
interval wider than ``width_tol`` triggers a rerun at doubled precision.
"""
import logging
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mpmath import iv

logger = logging.getLogger(__name__)

__all__ = ["CertConfig", "PrecisionLoss", "IvEngine", "run_certified",
           "certified_window_min", "directed_float_lo", "directed_float_hi"]


@dataclass(frozen=True)
class CertConfig:
    """Configuration (main G_CE parameters (L, G, F) = (2, 2, 1))."""

    L: int = 2
    G: int = 2
    F: int = 1
    t_max: int = 100_000
    dps: int = 60
    max_dps: int = 480
    width_tol: float = 1e-12

    def __post_init__(self) -> None:
        if self.t_max < 1 or self.dps < 2 or self.max_dps < self.dps:
            raise ValueError("require t_max>=1 and 2<=dps<=max_dps")
        if self.width_tol < 0:
            raise ValueError("width_tol must be nonnegative")


class PrecisionLoss(RuntimeError):
    """An interval branch is undecidable at the current precision."""


# --- exact directed conversion of mpmath endpoints to binary64 -------------

_MAX_FLOAT = sys.float_info.max
_MAX_Q = Fraction.from_float(_MAX_FLOAT)


def _mpf_fraction(raw: tuple) -> Fraction:
    """Decode a normalized finite mpmath (sign, man, exp, bc) tuple exactly."""
    sign, mantissa, exponent, _ = raw
    if mantissa == 0:
        return Fraction(0)
    magnitude = (Fraction(mantissa << exponent) if exponent >= 0 else
                 Fraction(mantissa, 1 << -exponent))
    return -magnitude if sign else magnitude


def _nearest(exact: Fraction) -> Optional[float]:
    try:
        nearest = float(exact)
    except OverflowError:
        return None
    return nearest if math.isfinite(nearest) else None


def directed_float_lo(raw: tuple) -> float:
    """Largest finite binary64 not above the exact endpoint."""
    exact = _mpf_fraction(raw)
    nearest = _nearest(exact)
    if nearest is None:
        if exact >= _MAX_Q:
            return _MAX_FLOAT
        raise OverflowError("no finite binary64 lower enclosure")
    if Fraction.from_float(nearest) > exact:
        return math.nextafter(nearest, -math.inf)
    return nearest


def directed_float_hi(raw: tuple) -> float:
    """Smallest finite binary64 not below the exact endpoint."""
    exact = _mpf_fraction(raw)
    nearest = _nearest(exact)
    if nearest is None:
        if exact <= -_MAX_Q:
            return -_MAX_FLOAT
        raise OverflowError("no finite binary64 upper enclosure")
    if Fraction.from_float(nearest) < exact:
        return math.nextafter(nearest, math.inf)
    return nearest


def f_lo(v: Any) -> float:
    return directed_float_lo(v.a._mpi_[0])


def f_hi(v: Any) -> float:
    return directed_float_hi(v.b._mpi_[1])


# --- interval engine --------------------------------------------------------


class IvEngine:
    """Reduced PBE-CFR dynamics on G_CE in interval arithmetic.

    Saturated regret-matching branches return the exact intervals [0,0],
    [1,1] or [1/2,1/2] to avoid dependency widening.
    """

    def __init__(self, cfg: CertConfig) -> None:
        self.cfg = cfg
        self._zero = iv.mpf(0)
        self._one = iv.mpf(1)
        self._half = iv.mpf(0.5)
        z = self._zero
        self.rsb = self.rsc = self.rwb = self.rwc = z
        self.ric = self.rif = z
        self.ssum = self.xsum = self.ysum = z
        self.s = self.x = self.y = self.mu = self._half  # uniform sigma^1
        self.t = 0
        self.r_i1_lo: List[float] = []
        self.r_i1_hi: List[float] = []
        self.max_width = 0.0

    def _pos(self, v: Any) -> Any:
        if v.b <= 0:
            return self._zero
        if v.a >= 0:
            return v
        return iv.mpf([v.a * 0, v.b])  # straddles 0: enclose by [0, hi]

    def _rm(self, a: Any, b: Any) -> Any:
        if a.a > 0 and b.b <= 0:
            return self._one
        if b.a > 0 and a.b <= 0:
            return self._zero
        ap, bp = self._pos(a), self._pos(b)
        if ap.b <= 0 and bp.b <= 0:
            return self._half
        den = ap + bp
        if not den.a > 0:
            raise PrecisionLoss(f"RM denominator contains 0 @ t={self.t}")
        return ap / den

    def _rstar_i1(self, tt: Any) -> Any:
        cfg = self.cfg
        mu_bar = self.ssum / (self.ssum + self.xsum)   # mu(sigma-bar)_S
        gbar = (cfg.F + cfg.L) - (cfg.G + cfg.L) * mu_bar
        ybar = self.ysum / tt
        return self._pos(gbar) * (1 - ybar) + self._pos(-gbar) * ybar

    def run(self) -> None:
        """Run ``cfg.t_max`` iterations, recording R*(I1) bounds per T."""
        cfg = self.cfg
        for _ in range(cfg.t_max):
            self.t += 1
            s, x, y, mu = self.s, self.x, self.y, self.mu
            vs = cfg.G * y + cfg.F * (1 - y)            # U^E(Sb)
            vw = cfg.F - (cfg.F + cfg.L) * y            # U^E(Wb)
            g = (cfg.F + cfg.L) - (cfg.G + cfg.L) * mu  # ub(call) - ub(fold)
            self.rsb += (1 - s) * vs
            self.rsc += -s * vs
            self.rwb += (1 - x) * vw
            self.rwc += -x * vw
            self.ric += (1 - y) * g
            self.rif += -y * g
            self.ssum += s
            self.xsum += x
            self.ysum += y
            self.s = self._rm(self.rsb, self.rsc)
            self.x = self._rm(self.rwb, self.rwc)
            self.y = self._rm(self.ric, self.rif)
            den = self.s + self.x
            if not den.a > 0:
                raise PrecisionLoss(f"belief denominator contains 0 @ t={self.t}")
            self.mu = self.s / den
            r = self._rstar_i1(iv.mpf(self.t))
            self.r_i1_lo.append(f_lo(r))
            self.r_i1_hi.append(f_hi(r))
            w = max(float(self.x.delta.b), float(self.y.delta.b),
                    float(r.delta.b))
            if w > self.max_width:
                self.max_width = w


def run_certified(cfg: CertConfig) -> Tuple[IvEngine, int]:
    """Run the engine, doubling precision on failure or excess width.

    Returns:
        (successful engine, decimal precision used).

    Raises:
        PrecisionLoss: still failing at ``cfg.max_dps``.
    """
    dps = cfg.dps
    while True:
        iv.dps = dps
        eng: Optional[IvEngine] = IvEngine(cfg)
        t0 = time.time()
        try:
            eng.run()
        except PrecisionLoss as exc:
            logger.warning("dps=%d failed: %s", dps, exc)
            eng = None
        if eng is not None and eng.max_width <= cfg.width_tol:
            logger.info("IvEngine: T=%d @ dps=%d, max width=%.3e, %.1fs",
                        cfg.t_max, dps, eng.max_width, time.time() - t0)
            return eng, dps
        if eng is not None:
            logger.warning("dps=%d interval too wide (%.3e), raising precision",
                           dps, eng.max_width)
        if dps >= cfg.max_dps:
            raise PrecisionLoss(f"still failing at dps={dps}")
        dps = min(dps * 2, cfg.max_dps)


def certified_window_min(r_lo: Sequence[float], t_lo: int,
                         t_hi: int) -> Dict[str, Any]:
    """Certified min_{T in [t_lo, t_hi]} R*(I1) lower bound and its argmin T.

    ``r_lo[i]`` is the certified lower bound at T = i + 1.
    """
    if not 1 <= t_lo <= t_hi <= len(r_lo):
        raise ValueError("window outside the computed horizon")
    window = r_lo[t_lo - 1:t_hi]
    k = min(range(len(window)), key=window.__getitem__)
    return {"min_lo": window[k], "argmin_T": t_lo + k}
