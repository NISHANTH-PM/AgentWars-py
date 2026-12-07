"""AgentWars Python starter entry point.

Edit `setup_match`, `on_turn`, and `on_match_end` below to implement your bot.
Configure SERVER_URL, TEAM_NAME, TEAM_TOKEN, and VIEWER_PORT via env vars.
Do NOT modify anything inside `client/`.

Available Actions (returned by `on_turn`):

1. `move(direction)`
    Moves your agent 1 tile in the given compass direction:
    `'N'`, `'NE'`, `'E'`, `'SE'`, `'S'`, `'SW'`, `'W'`, or `'NW'`.
    - Leaves a permanent trail on the tile you moved from.
    - Cannot move out of bounds, into obstacles, into existing trails,
      or onto the opponent's current tile (`state.board.legal_moves()` lists valid moves).
    - Stepping onto the center tile `(4, 4)` when `state.pickup` is `True`
      picks up the bomb (`state.has_bomb` becomes `True`).

2. `place_bomb(countdown)`
    Places a bomb on your current tile with a fuse of `2`, `3`, `4`, or `5` turns.
    - Requires `state.has_bomb` to be `True` (otherwise the server rejects it).
    - Consumes your turn: you stay in place and do not leave a new trail.
    - When the countdown reaches `0`, it detonates in a 3x3 blast centered on
      the bomb's tile, destroying trails and obstacles and eliminating any agent
      caught inside (hitting both agents results in a draw).
"""

from __future__ import annotations

import logging
from typing import Any

from client import (
    Action,
    BoardState,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)
from core.decision_types import DecisionKind, DecisionResult
from strategy.agent import Agent

logger = logging.getLogger(__name__)

# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}


def _action_from_decision(result: DecisionResult) -> Action:
    """Convert a transport-independent decision into a client action.

    All protocol conversion lives at this runtime boundary; the strategy layer
    never constructs wire actions.
    """
    decision = result.selected_action
    if decision.kind is DecisionKind.BOMB:
        countdown = decision.countdown
        if countdown is None:
            raise ValueError("BOMB decision is missing a countdown")
        return place_bomb(countdown)
    direction = decision.direction
    if direction is None:
        raise ValueError("MOVE decision is missing a direction")
    return move(direction)


def _fallback_action(board: BoardState) -> Action:
    """Return a safe best-effort action when a decision cannot be produced.

    Prefers the first legal movement (in canonical direction order) and falls
    back to a deterministic ``move("N")`` when no legal move exists.
    """
    legal = board.legal_moves()
    if legal:
        return move(legal[0])
    return move("N")


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return your per-match state."""
    return {
        "match_id": start.match_id,
        "you": start.you,
        "agent": Agent(),
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    agent = match_state.get("agent")
    if agent is not None:
        try:
            return _action_from_decision(agent.decide(state.board))
        except Exception:
            logger.exception(
                "Agent decision failed on turn %s; using fallback move",
                getattr(state, "t", None),
            )
    return _fallback_action(state.board)


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Update `tournament_state` across matches."""
    agent = match_state.get("agent")
    if agent is not None:
        agent.reset()
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
