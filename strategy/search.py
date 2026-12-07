"""Phase 4B: bounded simultaneous-move maximin search.

A depth-limited search over joint plies. A single utility perspective is
maintained throughout: every returned value is from *my* perspective, and the
opponent node applies ``min`` (worst case) while my node applies ``max``. There
is no negamax sign inversion.

A strict node budget bounds work so the search can never exceed the per-turn
deadline. On exhaustion the current best move is returned.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .simulation import (
    DIRECTIONS,
    LOSS,
    WIN,
    SimState,
    evaluate_leaf,
    legal_moves,
    resolve_joint,
    terminal_value,
)

_INF = float("inf")

DEFAULT_DEPTH = 2
DEFAULT_NODE_BUDGET = 2000


@dataclass
class NodeBudget:
    """Strict node counter plus an optional wall-clock deadline.

    ``deadline`` is an absolute ``time.monotonic()`` instant. When provided, the
    search stops as soon as either the node counter is spent or the clock passes
    the deadline, so it can never stall a live turn.

    ``truncated`` is set once a search is stopped early, so a caller can tell a
    complete search (safe to trust) from a cut-off one (fall back instead).
    """

    remaining: int
    deadline: float | None = None
    _ticks: int = 0
    truncated: bool = False

    def spend(self) -> None:
        self.remaining -= 1

    def exhausted(self) -> bool:
        if self.remaining <= 0:
            self.truncated = True
            return True
        if self.truncated:
            return True
        if self.deadline is not None:
            self._ticks += 1
            if self._ticks >= 16:
                self._ticks = 0
                if time.monotonic() >= self.deadline:
                    # Latch: once the deadline passes every later call is
                    # exhausted, so callers unwind promptly instead of sampling
                    # the clock again every few ticks.
                    self.truncated = True
                    return True
        return False


def _search(state: SimState, depth: int, budget: NodeBudget) -> float:
    """Return the maximin value of ``state`` from my perspective."""

    budget.spend()
    terminal = terminal_value(state)
    if terminal is not None:
        return terminal
    if depth <= 0 or budget.exhausted():
        return evaluate_leaf(state)

    my_moves = legal_moves(state, "me")
    if not my_moves:
        return LOSS
    if state.opp is not None and not legal_moves(state, "opp"):
        return WIN

    opp_moves: tuple[str | None, ...]
    if state.opp is None:
        opp_moves = (None,)
    else:
        opp_moves = legal_moves(state, "opp")

    best = -_INF
    for my_dir in my_moves:
        worst = _INF
        for opp_dir in opp_moves:
            child = resolve_joint(state, my_dir, opp_dir)
            value = _search(child, depth - 1, budget)  # my perspective
            if value < worst:
                worst = value  # adversary picks my worst outcome
            if budget.exhausted():
                break
        if worst > best:
            best = worst
        if budget.exhausted():
            break
    return best


def choose_move(
    state: SimState,
    *,
    depth: int = DEFAULT_DEPTH,
    node_budget: int = DEFAULT_NODE_BUDGET,
    deadline: float | None = None,
    budget: NodeBudget | None = None,
) -> str | None:
    """Choose a direction via bounded maximin. Deterministic; ``None`` if stuck.

    Args:
        state: Root simulation state.
        depth: Joint-ply lookahead depth.
        node_budget: Node cap when ``budget`` is not supplied.
        deadline: Absolute ``time.monotonic()`` wall-clock cutoff.
        budget: Pre-built :class:`NodeBudget`; lets a caller inspect whether the
            search was truncated by the node cap or the deadline.
    """

    my_moves = legal_moves(state, "me")
    if not my_moves:
        return None

    if budget is None:
        budget = NodeBudget(node_budget, deadline=deadline)
    if state.opp is None:
        opp_moves: tuple[str | None, ...] = (None,)
    else:
        opp_moves = legal_moves(state, "opp")

    best_dir = my_moves[0]
    best_val = -_INF
    for my_dir in my_moves:
        worst = _INF
        for opp_dir in opp_moves:
            child = resolve_joint(state, my_dir, opp_dir)
            value = _search(child, depth - 1, budget)
            if value < worst:
                worst = value
            if budget.exhausted():
                break
        if worst > best_val:  # strict '>' keeps canonical order on ties
            best_val = worst
            best_dir = my_dir
        if budget.exhausted():
            break
    return best_dir


def adversarial_move(
    *,
    size: int,
    me: tuple[int, int],
    opp: tuple[int, int] | None,
    trails: object,
    obstacles: object,
    depth: int = DEFAULT_DEPTH,
    node_budget: int = DEFAULT_NODE_BUDGET,
) -> str | None:
    """Convenience entry point building a :class:`SimState` from raw coordinates."""

    state = SimState(
        me=me,
        opp=opp,
        trails=frozenset(trails),  # type: ignore[arg-type]
        obstacles=frozenset(obstacles),  # type: ignore[arg-type]
        size=size,
    )
    return choose_move(state, depth=depth, node_budget=node_budget)


__all__ = [
    "DIRECTIONS",
    "NodeBudget",
    "adversarial_move",
    "choose_move",
]
