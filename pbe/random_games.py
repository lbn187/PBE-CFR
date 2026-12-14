"""Random two-player generated games (random domain of the anchor paper).

Self-contained reimplementation of the GenGoof-style random game recipe
used by Konicki, Chakraborty & Wellman (AAMAS 2026): per-round prize-card
chance events with random integer weights and uniform random payoffs in
[0, 10] for each (card, p1_action, p2_action). Payoffs are centered
(minus 5) to make the game zero-sum.
"""
import itertools as it
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

PAY_MIN = 0.0
PAY_MAX = 10.0
NUM_ROUNDS = 4
PRIZE_CARDS: Tuple[str, ...] = (
    "A", "B", "C", "D", "E", "F", "H", "I", "J", "K", "L", "M"
)
BIT_LENGTH = 5
P1_ACTIONS: Tuple[str, ...] = tuple(
    "".join(seq) for seq in it.product("01", repeat=BIT_LENGTH)
)[:NUM_ROUNDS]
P2_ACTIONS: Tuple[str, ...] = tuple(
    "".join(seq) for seq in it.product("01", repeat=BIT_LENGTH)
)[NUM_ROUNDS:2 * NUM_ROUNDS]
CHANCE_EVENTS: Tuple[str, ...] = PRIZE_CARDS[:NUM_ROUNDS]
DEFAULT_GROUPS: Tuple[Tuple[int, ...], ...] = ((0,), (0, 1), (0, 1, 2))

PayoffKey = Tuple[str, str, str]


@dataclass(frozen=True)
class RandomDomainParams:
    """Generated game parameters matching the anchor random-domain recipe."""

    seed: int
    included_stochastic_rounds: Tuple[int, ...]
    card_weights: Dict[str, float]
    payoff_map: Dict[PayoffKey, float]
    rounds_to_play: int = 1
    num_rounds: int = NUM_ROUNDS
    p1_actions: Tuple[str, ...] = P1_ACTIONS
    p2_actions: Tuple[str, ...] = P2_ACTIONS
    chance_events: Tuple[str, ...] = CHANCE_EVENTS


@dataclass(frozen=True)
class RandomDomainState:
    """History for the random domain.

    ``history`` stores triples ``(event, p1_action, p2_action)`` for completed
    rounds, plus the prefix of the current round.
    """

    history: Tuple[str, ...] = ()


def generate_random_domain_params(
    seed: int,
    included_stochastic_rounds: Sequence[int],
    rounds_to_play: int = 1,
) -> RandomDomainParams:
    """Generate one random-domain game instance deterministically."""
    if rounds_to_play < 1 or rounds_to_play >= NUM_ROUNDS:
        raise ValueError("rounds_to_play must be in {1, 2, 3} for NUM_ROUNDS=4")
    rng = random.Random(seed)
    card_weights = {
        card: float(rng.randint(1, 10)) for card in CHANCE_EVENTS
    }
    payoff_map: Dict[PayoffKey, float] = {}
    for card in CHANCE_EVENTS:
        for p1_action in P1_ACTIONS:
            for p2_action in P2_ACTIONS:
                payoff_map[(card, p1_action, p2_action)] = rng.uniform(
                    PAY_MIN, PAY_MAX
                )
    return RandomDomainParams(
        seed=seed,
        included_stochastic_rounds=tuple(included_stochastic_rounds),
        card_weights=card_weights,
        payoff_map=payoff_map,
        rounds_to_play=rounds_to_play,
    )


class RandomDomainGame:
    """Explicit random game implementing the minimal API of ``pbe.efg``."""

    def __init__(self, params: RandomDomainParams) -> None:
        self.params = params

    def initial_state(self) -> RandomDomainState:
        return RandomDomainState()

    def is_terminal(self, state: RandomDomainState) -> bool:
        return len(state.history) == 3 * self.params.rounds_to_play

    def is_chance(self, state: RandomDomainState) -> bool:
        return (not self.is_terminal(state)) and len(state.history) % 3 == 0

    def chance_outcomes(
        self,
        state: RandomDomainState,
    ) -> List[Tuple[str, float]]:
        if not self.is_chance(state):
            raise ValueError("non-chance state")
        used = set(state.history[0::3])
        available = [
            card for card in self.params.chance_events if card not in used
        ]
        denom = sum(self.params.card_weights[card] for card in available)
        return [
            (card, self.params.card_weights[card] / denom)
            for card in available
        ]

    def current_player(self, state: RandomDomainState) -> int:
        phase = len(state.history) % 3
        if phase == 1:
            return 0
        if phase == 2:
            return 1
        raise ValueError("chance or terminal state has no current player")

    def legal_actions(self, state: RandomDomainState) -> List[str]:
        if self.is_terminal(state) or self.is_chance(state):
            return []
        if self.current_player(state) == 0:
            return list(self.params.p1_actions)
        return list(self.params.p2_actions)

    def step(self, state: RandomDomainState, action: str) -> RandomDomainState:
        if self.is_terminal(state):
            raise ValueError("cannot step terminal state")
        if self.is_chance(state):
            valid = {outcome for outcome, _ in self.chance_outcomes(state)}
            if action not in valid:
                raise ValueError(f"illegal chance outcome {action}")
        elif action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action} @ {state}")
        return RandomDomainState(history=state.history + (str(action),))

    def _empirical_observation(self, state: RandomDomainState,
                               player: int) -> Tuple[str, ...]:
        """Anchor-style empirical observation for the current decision.

        The upstream helper returns ``empir_history[:-1]`` for player 1
        (our player 0) and ``empir_history[:-2] + last_action`` for
        player 2 (our player 1).  In the one-round slice this hides the
        current stochastic event from both players; player 1 observes only
        player 0's action.  For later rounds, completed included-round
        events are retained, while the current event is never leaked before
        the action at that decision node.
        """
        phase = len(state.history) % 3
        completed_rounds = len(state.history) // 3
        obs: List[str] = []
        for round_idx in range(completed_rounds):
            base = 3 * round_idx
            if round_idx in self.params.included_stochastic_rounds:
                obs.append(state.history[base])
            obs.extend(state.history[base + 1:base + 3])
        if phase == 2 and player == 1:
            obs.append(state.history[-1])
        return tuple(obs)

    def info_key(self, state: RandomDomainState) -> str:
        if self.is_terminal(state) or self.is_chance(state):
            raise ValueError("no information set for terminal/chance state")
        player = self.current_player(state)
        completed_rounds = len(state.history) // 3
        obs = self._empirical_observation(state, player)
        return f"r{completed_rounds}|p{player}|obs={obs}"

    def returns(self, state: RandomDomainState) -> List[float]:
        if not self.is_terminal(state):
            raise ValueError("non-terminal state")
        total = 0.0
        for round_idx in range(self.params.rounds_to_play):
            triple = tuple(state.history[3 * round_idx:3 * (round_idx + 1)])
            if len(triple) != 3:
                raise ValueError(f"incomplete round {round_idx}: {triple}")
            payoff = self.params.payoff_map[triple] - PAY_MAX / 2.0
            total += payoff
        return [float(total), float(-total)]


__all__ = [
    "CHANCE_EVENTS",
    "DEFAULT_GROUPS",
    "NUM_ROUNDS",
    "P1_ACTIONS",
    "P2_ACTIONS",
    "RandomDomainGame",
    "RandomDomainParams",
    "RandomDomainState",
    "generate_random_domain_params",
]
