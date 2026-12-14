"""Leduc Hold'em engine (configurable ranks) and its minimal-API adapter.

Standard Leduc: 3 ranks (J, Q, K), 2 suits each = 6 cards. Hands are
represented by rank only, so suits are aggregated (288 infosets for
3 ranks). ``LeducAdapter`` makes both the initial deal and the public
card explicit chance nodes.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["LeducConfig", "LeducState", "LeducPoker", "LeducAdapter"]


@dataclass(frozen=True)
class LeducConfig:
    n_ranks: int = 3
    n_suits: int = 2
    max_raises_per_round: int = 2
    round1_raise: int = 2
    round2_raise: int = 4
    ante: int = 1


@dataclass
class LeducState:
    current_player: int = 0
    is_terminal: bool = False
    is_chance: bool = False
    terminal_payoffs: Optional[List[float]] = None
    hands: Tuple[int, int] = (0, 0)
    community: Optional[int] = None
    pot: int = 2
    contributions: Tuple[int, int] = (1, 1)
    round1_actions: Tuple[str, ...] = ()
    round2_actions: Tuple[str, ...] = ()
    round_num: int = 0
    round_raises: int = 0
    last_action_was_raise: bool = False


class LeducPoker:
    """Leduc Hold'em rules (ante, two betting rounds, one public card)."""

    def __init__(self, cfg: Optional[LeducConfig] = None) -> None:
        self.cfg = cfg or LeducConfig()
        self.deck: List[int] = []
        for rank in range(self.cfg.n_ranks):
            for _ in range(self.cfg.n_suits):
                self.deck.append(rank)

    def reset_with_cards(self, hand0: int, hand1: int) -> LeducState:
        return LeducState(
            hands=(hand0, hand1), community=None,
            pot=2 * self.cfg.ante,
            contributions=(self.cfg.ante, self.cfg.ante),
            current_player=0, is_terminal=False, is_chance=False,
        )

    def _n_acted(self, state: LeducState) -> int:
        if state.round_num == 0:
            return len(state.round1_actions)
        return len(state.round2_actions)

    def legal_actions(self, state: LeducState) -> List[str]:
        if state.is_terminal or state.is_chance:
            return []
        actions = []
        if state.last_action_was_raise:
            actions.extend(["f", "c"])
        else:
            actions.append("c")
        if state.round_raises < self.cfg.max_raises_per_round:
            actions.append("r")
        return actions

    def step(self, state: LeducState, action: str) -> LeducState:
        if state.is_terminal:
            raise ValueError("Game is already terminal")
        p = state.current_player
        opp = 1 - p
        raise_size = (self.cfg.round1_raise if state.round_num == 0
                      else self.cfg.round2_raise)
        c = list(state.contributions)
        pot = state.pot
        if state.round_num == 0:
            r1, r2 = state.round1_actions + (action,), state.round2_actions
        else:
            r1, r2 = state.round1_actions, state.round2_actions + (action,)
        common = dict(hands=state.hands, community=state.community,
                      round1_actions=r1, round2_actions=r2)

        if action == "f":
            payoffs = [0.0, 0.0]
            payoffs[opp] = float(c[p])
            payoffs[p] = float(-c[p])
            return LeducState(**common, pot=pot, contributions=tuple(c),
                              round_num=state.round_num,
                              round_raises=state.round_raises,
                              current_player=p, is_terminal=True,
                              terminal_payoffs=payoffs)

        if action == "r":
            if state.last_action_was_raise:
                call_amt = c[opp] - c[p]
                c[p] += call_amt
                pot += call_amt
            c[p] += raise_size
            pot += raise_size
            return LeducState(**common, pot=pot, contributions=tuple(c),
                              round_num=state.round_num,
                              round_raises=state.round_raises + 1,
                              last_action_was_raise=True,
                              current_player=opp)

        if action == "c":
            if state.last_action_was_raise:
                call_amt = c[opp] - c[p]
                c[p] += call_amt
                pot += call_amt
                round_over = True
            else:
                round_over = self._n_acted(state) >= 1
            if not round_over:
                return LeducState(**common, pot=pot, contributions=tuple(c),
                                  round_num=state.round_num,
                                  round_raises=state.round_raises,
                                  current_player=opp)
            if state.round_num == 0:
                return LeducState(**common, pot=pot, contributions=tuple(c),
                                  current_player=0, is_chance=True)
            payoffs = self._showdown(state.hands, state.community, c)
            return LeducState(**common, pot=pot, contributions=tuple(c),
                              round_num=state.round_num,
                              round_raises=state.round_raises,
                              current_player=p, is_terminal=True,
                              terminal_payoffs=payoffs)

        raise ValueError(f"Unknown action: {action}")

    def deal_community(self, state: LeducState, card: int) -> LeducState:
        return LeducState(
            hands=state.hands, community=card, pot=state.pot,
            contributions=state.contributions,
            round1_actions=state.round1_actions, round2_actions=(),
            round_num=1, current_player=0,
        )

    @staticmethod
    def _showdown(hands: Tuple[int, int], community: Optional[int],
                  c: List[int]) -> List[float]:
        pair0 = hands[0] == community
        pair1 = hands[1] == community
        if pair0 and not pair1:
            winner = 0
        elif pair1 and not pair0:
            winner = 1
        elif hands[0] > hands[1]:
            winner = 0
        elif hands[1] > hands[0]:
            winner = 1
        else:
            return [0.0, 0.0]
        loser = 1 - winner
        payoffs = [0.0, 0.0]
        payoffs[winner] = float(c[loser])
        payoffs[loser] = float(-c[loser])
        return payoffs

    def get_info_set_key(self, player: int, state: LeducState) -> str:
        comm = state.community if state.community is not None else -1
        return (f"{state.hands[player]}|{comm}|"
                f"{''.join(state.round1_actions)}|"
                f"{''.join(state.round2_actions)}")

    def chance_outcomes(self, state: LeducState) -> List[Tuple[int, float]]:
        """Public-card outcomes after removing both private cards."""
        count: Dict[int, int] = {}
        removed = list(state.hands)
        for card in self.deck:
            if card in removed:
                removed.remove(card)
            else:
                count[card] = count.get(card, 0) + 1
        total = sum(count.values())
        return [(card, cnt / total) for card, cnt in sorted(count.items())]


_ROOT_SENTINEL = "__LEDUC_ROOT__"


class LeducAdapter:
    """Wrap ``LeducPoker`` into the minimal game API of ``pbe.efg``.

    The initial state is a sentinel chance node whose outcomes are all
    ordered (hand0, hand1) rank pairs with their deal probabilities.
    """

    def __init__(self, cfg: Optional[LeducConfig] = None) -> None:
        self.engine = LeducPoker(cfg or LeducConfig())

    def initial_state(self) -> Any:
        return _ROOT_SENTINEL

    def _is_root(self, state: Any) -> bool:
        return isinstance(state, str) and state == _ROOT_SENTINEL

    def is_terminal(self, state: Any) -> bool:
        return (not self._is_root(state)) and state.is_terminal

    def is_chance(self, state: Any) -> bool:
        return self._is_root(state) or state.is_chance

    def chance_outcomes(self, state: Any) -> List[Tuple[Any, float]]:
        if self._is_root(state):
            deck = self.engine.deck
            n = len(deck)
            counts: Dict[int, int] = {}
            for c in deck:
                counts[c] = counts.get(c, 0) + 1
            outs: List[Tuple[Any, float]] = []
            for a in sorted(counts):
                for b in sorted(counts):
                    cnt = counts[a] * (counts[b] - (1 if a == b else 0))
                    if cnt > 0:
                        outs.append(((a, b), cnt / (n * (n - 1))))
            return outs
        return list(self.engine.chance_outcomes(state))

    def current_player(self, state: Any) -> int:
        return int(state.current_player)

    def legal_actions(self, state: Any) -> List[str]:
        return list(self.engine.legal_actions(state))

    def step(self, state: Any, action: Any) -> Any:
        if self._is_root(state):
            h0, h1 = action
            return self.engine.reset_with_cards(h0, h1)
        if isinstance(state, LeducState) and state.is_chance:
            return self.engine.deal_community(state, card=action)
        return self.engine.step(state, action)

    def info_key(self, state: Any) -> str:
        return self.engine.get_info_set_key(self.current_player(state), state)

    def returns(self, state: Any) -> List[float]:
        if not self.is_terminal(state):
            raise ValueError("state is not terminal")
        payoffs = state.terminal_payoffs
        assert payoffs is not None
        return [float(payoffs[0]), float(payoffs[1])]
