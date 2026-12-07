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
import os
import time
from typing import Any

from client import (
    DIR_DELTAS,
    Action,
    AgentConfig,
    BoardState,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)
from client.viewer import LocalViewer as _LocalViewer
import client.runner as client_runner
from core.decision_types import DecisionKind, DecisionResult
from strategy.agent import Agent
from strategy.movement import bomb_danger_at

logger = logging.getLogger(__name__)

# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}

# Default time (seconds) the local viewer is kept alive after a match ends.
DEFAULT_VIEWER_HOLD_SECONDS = 300


class BrowserCompatibleViewer(_LocalViewer):
    """Expose browser-facing aliases without removing the Python viewer schema."""

    def __init__(self, port: int = 3000) -> None:
        self._browser_end_info: dict[str, Any] | None = None
        super().__init__(port=port)
        self._sync_browser_schema()

    def _sync_browser_schema(self) -> None:
        with self._lock:
            self._state["frames"] = [
                {
                    **frame,
                    "knownTrails": frame.get("knownTrails", frame.get("trails", [])),
                    "chosenAction": frame.get("chosenAction"),
                    "legalMoves": frame.get("legalMoves", []),
                }
                for frame in self._state["history"]
            ]
            for event in self._state["events"]:
                event.setdefault("ts", event.get("time", ""))
                event.setdefault("type", "INFO")
                event.setdefault("message", event.get("msg", ""))
            self._state["endInfo"] = self._browser_end_info
            self._broadcast_locked()

    def log_event(self, message: str) -> None:
        super().log_event(message)
        self._sync_browser_schema()

    def on_match_start(self, start: StartInfo, board: BoardState, mode: str) -> None:
        self._browser_end_info = None
        super().on_match_start(start, board, mode)
        self._sync_browser_schema()

    def on_turn(self, state: TurnState) -> None:
        super().on_turn(state)
        self._sync_browser_schema()

    def on_match_end(
        self,
        winner: str | None,
        reason: str,
        turn: int,
        final_board: dict[str, Any] | None = None,
    ) -> None:
        super().on_match_end(winner, reason, turn, final_board=final_board)
        with self._lock:
            you = self._state["you"]
            self._browser_end_info = {
                "winner": winner,
                "won": winner is not None and winner == you,
                "draw": winner is None,
                "reason": reason,
                "t": turn,
                "result": self._state["result"],
                "finalBoard": self._state["finalBoard"],
            }
        self._sync_browser_schema()


LocalViewer = BrowserCompatibleViewer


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


def _onward_mobility(board: BoardState, destination: tuple[int, int]) -> int:
    """Count legal onward moves from ``destination`` with the origin as trail.

    This is a lightweight, side-effect-free mobility estimate used only by the
    fallback path; it mirrors the movement rules without mutating the board.
    """
    origin = board.pos
    count = 0
    for delta_row, delta_col in DIR_DELTAS.values():
        row = destination[0] + delta_row
        col = destination[1] + delta_col
        if not board.in_bounds(row, col):
            continue
        cell = (row, col)
        if cell == origin or cell in board.obstacles or cell in board.trails:
            continue
        if board.opp is not None and cell == board.opp:
            continue
        count += 1
    return count


def _fallback_action(board: BoardState) -> Action:
    """Return the safest best-effort action when a decision cannot be produced.

    Among the legal moves it prefers one that is not caught by an active bomb
    blast at detonation and that leaves the most onward mobility, breaking ties
    by canonical direction order so the choice is deterministic. It never
    fabricates a move: when no legal move exists it returns a deterministic
    ``move("N")`` per the established fallback contract.
    """
    legal = board.legal_moves()
    if not legal:
        return move("N")

    order = {direction: index for index, direction in enumerate(legal)}
    best_direction = legal[0]
    best_key: tuple[int, int, int] | None = None
    for direction in legal:
        destination = board.simulate_move(direction)
        if destination is None:
            continue
        danger = 1 if bomb_danger_at(board, destination) else 0
        mobility = _onward_mobility(board, destination)
        key = (danger, -mobility, order[direction])
        if best_key is None or key < best_key:
            best_key = key
            best_direction = direction
    return move(best_direction)


def _viewer_hold_seconds() -> int:
    """Return the post-match viewer retention period from the environment.

    Reads ``VIEWER_HOLD_SECONDS`` (defaulting to
    :data:`DEFAULT_VIEWER_HOLD_SECONDS`), falling back to the default on
    invalid input and clamping negatives to ``0``.
    """
    raw = os.environ.get("VIEWER_HOLD_SECONDS", str(DEFAULT_VIEWER_HOLD_SECONDS))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_VIEWER_HOLD_SECONDS
    return max(0, value)


def _record_turn_snapshot(state: TurnState) -> dict[str, Any]:
    """Capture a turn as plain, immutable data for later viewer replay."""
    board = state.board
    return {
        "t": state.t,
        "pos": state.pos,
        "opp": state.opp,
        "oppLastSeen": board.opp_last_seen,
        "trails": sorted(board.trails),
        "pickup": state.pickup,
        "hasBomb": state.has_bomb,
        "placed": state.placed,
        "strikes": state.strikes,
    }


def _start_replay_viewer(
    start: StartInfo,
    mode: str,
    turns: list[dict[str, Any]],
    end: dict[str, Any],
    port: int,
) -> LocalViewer | None:
    """Start a fresh viewer seeded with the completed match's recorded data.

    The official runner stops its own viewer when the match ends, so the
    completed match is replayed into a new viewer owned by this entry point.
    Returns the viewer, or ``None`` when the viewer is disabled/unavailable.
    """
    if port <= 0:
        return None
    viewer = LocalViewer(port=port)
    if viewer.start() is None:
        return None
    viewer.set_mode(mode)
    board = BoardState.from_start(
        size=start.size,
        you=start.you,
        pos=start.pos,
        opp_start=start.opp_start,
        obstacles=start.obstacles,
    )
    viewer.on_match_start(start, board, mode)
    for snap in turns:
        turn_board = BoardState(size=start.size, pos=snap["pos"], opp=snap["opp"])
        turn_board.opp_last_seen = snap["oppLastSeen"]
        turn_board.trails.update(snap["trails"])
        viewer.on_turn(
            TurnState(
                t=snap["t"],
                pos=snap["pos"],
                opp=snap["opp"],
                trails=list(snap["trails"]),
                pickup=snap["pickup"],
                has_bomb=snap["hasBomb"],
                placed=snap["placed"],
                strikes=snap["strikes"],
                deadline_ms=0,
                board=turn_board,
            )
        )
    viewer.on_match_end(
        end["winner"], end["reason"], end["t"], final_board=end.get("final_board")
    )
    return viewer


def _retain_viewer(
    viewer: LocalViewer | None,
    seconds: int,
    *,
    sleep: Any = time.sleep,
) -> None:
    """Keep the viewer alive for ``seconds`` so the replay can be inspected.

    Prints a clear availability message, then sleeps while the viewer serves
    the completed match. ``Ctrl+C`` interrupts the hold and shuts the viewer
    down cleanly. The viewer is always stopped before returning.
    """
    if viewer is None:
        return
    try:
        if seconds > 0:
            print(
                f"[viewer] Match finished. Viewer available for {seconds} "
                f"seconds at {viewer.url}"
            )
            sleep(seconds)
    except KeyboardInterrupt:
        print("\n[viewer] Interrupted; shutting down.")
    finally:
        viewer.stop()
        print("[viewer] Viewer stopped.")


def _replay_after_match(
    config: AgentConfig, tournament_state: dict[str, Any]
) -> None:
    """Replay the just-finished match into a retained viewer, if any."""
    replay = tournament_state.get("_replay")
    if not replay or replay.get("end") is None:
        return
    viewer = _start_replay_viewer(
        replay["start"],
        config.mode,
        replay["turns"],
        replay["end"],
        config.viewer_port,
    )
    _retain_viewer(viewer, _viewer_hold_seconds())


def _run_agent_with_browser_compatible_viewer(*args: Any, **kwargs: Any) -> None:
    original_viewer_class = client_runner.LocalViewer
    client_runner.LocalViewer = BrowserCompatibleViewer
    try:
        run_agent(*args, **kwargs)
    finally:
        client_runner.LocalViewer = original_viewer_class


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return your per-match state."""
    tournament_state["_replay"] = {
        "start": start,
        "turns": [],
        "end": None,
    }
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
    replay = tournament_state.get("_replay")
    if replay is not None:
        replay["turns"].append(_record_turn_snapshot(state))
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

    replay = tournament_state.get("_replay")
    if replay is not None:
        replay["end"] = {
            "winner": end.winner,
            "reason": end.reason,
            "t": end.t,
            "final_board": end.final_board,
        }


if __name__ == "__main__":
    config = AgentConfig.from_env()
    try:
        _run_agent_with_browser_compatible_viewer(
            setup_match,
            on_turn,
            on_match_end,
            tournament_state,
            config=config,
        )
    finally:
        _replay_after_match(config, tournament_state)
