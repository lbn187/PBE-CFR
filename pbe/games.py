"""Games used in the paper: Kuhn poker, Leduc-3 and the bluff game G_CE.

All implement the minimal game API documented in ``pbe/efg.py``.
Leduc lives in ``pbe/leduc.py`` and is re-exported here.
"""
from dataclasses import dataclass, replace
from typing import Any, List, Optional, Tuple

from pbe.leduc import LeducAdapter, LeducConfig

__all__ = ["KuhnState", "KuhnPoker", "LeducAdapter", "LeducConfig",
           "GCEConfig", "GCEState", "GCE"]

# ---------------------------------------------------------------------------
# Kuhn poker
# ---------------------------------------------------------------------------

_KUHN_TERMINALS = frozenset({"cc", "cbf", "cbc", "bf", "bc"})


@dataclass(frozen=True)
class KuhnState:
    """Kuhn state; ``cards=None`` is the initial deal chance node.

    ``history`` is an action string: "c"=check/call, "b"=bet(1), "f"=fold.
    """

    cards: Optional[Tuple[int, int]] = None
    history: str = ""


class KuhnPoker:
    """Standard Kuhn poker: cards {0,1,2}=J/Q/K, ante 1, one bet of size 1.

    Payoffs are net chips after the ante (cc: +-1, cbc/bc: +-2, fold: +-1).
    """

    N_CARDS = 3

    def initial_state(self) -> KuhnState:
        return KuhnState()

    def is_terminal(self, state: KuhnState) -> bool:
        return state.history in _KUHN_TERMINALS

    def is_chance(self, state: KuhnState) -> bool:
        return state.cards is None

    def chance_outcomes(
        self, state: KuhnState
    ) -> List[Tuple[Tuple[int, int], float]]:
        if not self.is_chance(state):
            raise ValueError("not a chance node")
        deals = [(a, b) for a in range(self.N_CARDS)
                 for b in range(self.N_CARDS) if a != b]
        p = 1.0 / len(deals)
        return [(deal, p) for deal in deals]

    def current_player(self, state: KuhnState) -> int:
        return len(state.history) % 2

    def legal_actions(self, state: KuhnState) -> List[str]:
        if self.is_terminal(state) or self.is_chance(state):
            return []
        if state.history in ("", "c"):
            return ["c", "b"]  # check or bet
        return ["f", "c"]  # facing a bet: fold or call

    def step(self, state: KuhnState, action: Any) -> KuhnState:
        if self.is_chance(state):
            return KuhnState(cards=tuple(action), history="")
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action} @ {state}")
        return replace(state, history=state.history + action)

    def info_key(self, state: KuhnState) -> str:
        assert state.cards is not None
        return f"{state.cards[self.current_player(state)]}|{state.history}"

    def returns(self, state: KuhnState) -> List[float]:
        if not self.is_terminal(state):
            raise ValueError("state is not terminal")
        assert state.cards is not None
        h = state.history
        if h == "bf":
            return [1.0, -1.0]
        if h == "cbf":
            return [-1.0, 1.0]
        stake = 1.0 if h == "cc" else 2.0
        win0 = state.cards[0] > state.cards[1]
        return [stake, -stake] if win0 else [-stake, stake]


# ---------------------------------------------------------------------------
# G_CE: minimal bluff game
# ---------------------------------------------------------------------------

_GCE_TERMINALS = frozenset({"check", "bet/call", "bet/fold"})


@dataclass(frozen=True)
class GCEConfig:
    """G_CE payoffs (positive integers; main parameters L=2, G=2, F=1).

    Chance picks P0's type theta in {S, W} with probability 1/2 each; P0
    sees theta and bets or checks (check -> 0); after a bet, P1 at a single
    infoset I1 = {Sb, Wb} calls or folds. P0 payoffs: S-bet-call +G,
    W-bet-call -L, bet-fold +F. With (2,2,1) the unique NE is
    s=1, x=P(W bets)=1/3, y=P(call)=1/3 and P1's indifference belief is
    mu* = (L+F)/(G+L) = 3/4.
    """

    L: int = 2
    G: int = 2
    F: int = 1

    def __post_init__(self) -> None:
        if min(self.L, self.G, self.F) <= 0:
            raise ValueError(f"L/G/F must be positive: "
                             f"{(self.L, self.G, self.F)}")


@dataclass(frozen=True)
class GCEState:
    """G_CE state; ``theta=None`` is the type chance node."""

    theta: Optional[str] = None
    history: str = ""


class GCE:
    """Minimal bluff game G_CE (see ``GCEConfig``)."""

    def __init__(self, cfg: Optional[GCEConfig] = None) -> None:
        self.cfg = cfg or GCEConfig()

    def initial_state(self) -> GCEState:
        return GCEState()

    def is_terminal(self, state: GCEState) -> bool:
        return state.history in _GCE_TERMINALS

    def is_chance(self, state: GCEState) -> bool:
        return state.theta is None

    def chance_outcomes(self, state: GCEState) -> List[Tuple[str, float]]:
        if not self.is_chance(state):
            raise ValueError("not a chance node")
        return [("S", 0.5), ("W", 0.5)]

    def current_player(self, state: GCEState) -> int:
        if self.is_terminal(state) or self.is_chance(state):
            raise ValueError(f"not a decision node: {state}")
        return 0 if state.history == "" else 1

    def legal_actions(self, state: GCEState) -> List[str]:
        if self.is_terminal(state) or self.is_chance(state):
            return []
        if state.history == "":
            return ["bet", "check"]
        return ["call", "fold"]

    def step(self, state: GCEState, action: Any) -> GCEState:
        if self.is_chance(state):
            if action not in ("S", "W"):
                raise ValueError(f"illegal chance outcome {action}")
            return GCEState(theta=str(action), history="")
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action} @ {state}")
        sep = "/" if state.history else ""
        return GCEState(theta=state.theta,
                        history=state.history + sep + str(action))

    def info_key(self, state: GCEState) -> str:
        assert state.theta is not None
        if self.current_player(state) == 0:
            return f"{state.theta}|"  # P0 observes its type
        return "P1|b"  # single P1 infoset I1

    def returns(self, state: GCEState) -> List[float]:
        if not self.is_terminal(state):
            raise ValueError("state is not terminal")
        assert state.theta is not None
        h = state.history
        if h == "check":
            v = 0.0
        elif h == "bet/fold":
            v = float(self.cfg.F)
        else:
            v = float(self.cfg.G) if state.theta == "S" else -float(self.cfg.L)
        return [v, -v]
