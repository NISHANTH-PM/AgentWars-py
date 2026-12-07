"""Deterministic, lightweight opponent observation and movement modelling.

This module records what the agent has actually observed about its opponent and
derives conservative movement candidates for other strategy modules. It does
not score moves, choose actions, or infer intent; every estimate is explicitly
labelled with its observation recency and terrain uncertainty.

Typical use::

    model = OpponentModel()
    ...
    estimate = model.estimate(state.board)
    if estimate.snapshot.visible:
        # The opponent's current position is exact.
        current = estimate.snapshot.position
    # Otherwise ``estimate.snapshot.last_seen`` is stale by
    # ``estimate.snapshot.turns_since_seen`` turns.
    for candidate in estimate.possible_moves:
        ...

Fog-of-war policy:

* Only known obstacles and remembered trails are treated as blocked.
* ``UNEXPLORED`` cells remain candidates; they are never assumed blocked.
* Each candidate records whether it is ``KNOWN_FREE`` or ``UNEXPLORED`` and
  whether it lies inside the agent's current 5x5 vision window.
* Candidates derived from a last-seen position are labelled as stale
  estimates. The agent's own cell is excluded only while the opponent is
  currently visible.
* Movement summaries count only observed transitions. They are descriptive,
  not probabilistic predictions of future behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from client import (
    DIR_DELTAS,
    DIRECTIONS,
    BoardState,
    Coord,
    Direction,
)
from core.board_analysis import BoardAnalyzer, CellClass

__all__ = [
    "MovementRecord",
    "MovementSummary",
    "OpponentEstimate",
    "OpponentModel",
    "OpponentMove",
    "OpponentObservation",
    "OpponentSnapshot",
    "Visibility",
]


class Visibility(str, Enum):
    """How fresh the model's information about the opponent is.

    Attributes:
        VISIBLE: The opponent is currently inside the agent's vision window.
        STALE: The opponent is not visible, but a previous position is known.
        UNKNOWN: The opponent has never been observed.
    """

    VISIBLE = "VISIBLE"
    STALE = "STALE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class OpponentObservation:
    """A single observation made by :meth:`OpponentModel.observe`.

    Attributes:
        turn: Turn number at which the observation was made.
        position: Visible opponent position, or ``None`` when not visible.
        visible: Whether the opponent was visible on this observation.
    """

    turn: int
    position: Coord | None
    visible: bool


@dataclass(frozen=True, slots=True)
class OpponentSnapshot:
    """Immutable summary of the model's current opponent knowledge.

    Attributes:
        turn: Turn of the most recent observation.
        position: Currently visible opponent position, or ``None`` when stale.
        last_seen: Most recent observed opponent position, visible or stale.
        last_seen_turn: Turn when ``last_seen`` was confirmed, if known.
        turns_since_seen: Turns elapsed since ``last_seen`` was confirmed, or
            ``None`` when the confirmation turn is unknown.
    """

    turn: int
    position: Coord | None
    last_seen: Coord | None
    last_seen_turn: int | None
    turns_since_seen: int | None

    @property
    def visible(self) -> bool:
        """Return ``True`` if the opponent is currently visible."""
        return self.position is not None

    @property
    def visibility(self) -> Visibility:
        """Classify the snapshot as visible, stale, or unknown."""
        if self.position is not None:
            return Visibility.VISIBLE
        if self.last_seen is not None:
            return Visibility.STALE
        return Visibility.UNKNOWN

    @property
    def anchor(self) -> Coord | None:
        """Position used as the origin for movement estimates.

        This is the current visible position when available, otherwise the
        last observed position. It is ``None`` when the opponent is unknown.
        """
        return self.position if self.position is not None else self.last_seen


@dataclass(frozen=True, slots=True)
class MovementRecord:
    """One observed transition between two visible opponent positions.

    ``direction`` is populated only when the transition spans exactly one turn
    and matches a single compass step. Longer gaps are recorded as a net
    transition with ``direction=None`` because the intermediate path is
    unknown.

    Attributes:
        turn: Turn of the later observation.
        previous_turn: Turn of the earlier observation.
        start: Opponent position at ``previous_turn``.
        end: Opponent position at ``turn``.
        direction: Inferred single-turn direction, or ``None`` when unknown.
        elapsed_turns: Number of turns between the two observations.
    """

    turn: int
    previous_turn: int
    start: Coord
    end: Coord
    direction: Direction | None
    elapsed_turns: int

    @property
    def moved(self) -> bool:
        """Return ``True`` if the observed position changed."""
        return self.start != self.end


@dataclass(frozen=True, slots=True)
class MovementSummary:
    """Compact aggregate of observed opponent movement.

    Attributes:
        visible_observations: Number of observations with a visible opponent.
        recorded_moves: Number of recorded visible-to-visible transitions.
        direction_counts: Count of confidently inferred single-turn moves per
            direction. Unobserved directions are present with a count of ``0``.
        last_move: Most recent recorded transition, if any.
    """

    visible_observations: int
    recorded_moves: int
    direction_counts: dict[Direction, int]
    last_move: MovementRecord | None

    @property
    def last_direction(self) -> Direction | None:
        """Inferred direction of the most recent single-turn move, if any."""
        return None if self.last_move is None else self.last_move.direction


@dataclass(frozen=True, slots=True)
class OpponentMove:
    """A candidate next position for the opponent.

    Attributes:
        direction: Compass direction of the candidate move.
        destination: Resulting ``(row, col)`` coordinate.
        terrain: Classification of the destination cell from remembered board
            knowledge. Candidates are only emitted for non-blocked cells, so
            this is normally ``KNOWN_FREE`` or ``UNEXPLORED``.
        in_current_vision: Whether the destination lies inside the agent's
            current 5x5 vision window.
        from_stale_information: ``True`` when the candidate was derived from a
            last-seen position rather than a currently visible opponent. Such
            candidates are estimates only and may already be outdated.
    """

    direction: Direction
    destination: Coord
    terrain: CellClass
    in_current_vision: bool
    from_stale_information: bool = False

    @property
    def is_unexplored(self) -> bool:
        """Return ``True`` if the destination is not remembered as free."""
        return self.terrain is CellClass.UNEXPLORED

    @property
    def is_stale_estimate(self) -> bool:
        """Return ``True`` if this candidate is based on stale information."""
        return self.from_stale_information


@dataclass(frozen=True, slots=True)
class OpponentEstimate:
    """Opponent knowledge and movement candidates for one decision step.

    Attributes:
        snapshot: Current observation state.
        possible_moves: Candidate next moves based on the snapshot anchor.
        movement: Aggregate of observed movement so far.
    """

    snapshot: OpponentSnapshot
    possible_moves: tuple[OpponentMove, ...]
    movement: MovementSummary

    @property
    def possible_destinations(self) -> tuple[Coord, ...]:
        """Destination coordinates for every candidate move."""
        return tuple(move.destination for move in self.possible_moves)

    @property
    def anchor(self) -> Coord | None:
        """Position the movement estimate is based on."""
        return self.snapshot.anchor

    @property
    def is_stale_estimate(self) -> bool:
        """Return ``True`` if the estimate is based on stale information."""
        return self.snapshot.visibility is Visibility.STALE


class OpponentModel:
    """Stateful, deterministic opponent observer and movement estimator.

    Create one model per match and call :meth:`observe` (or :meth:`estimate`)
    once per turn. The model keeps only the last observation plus compact
    movement aggregates, so its memory use is constant apart from the recorded
    transition list.
    """

    def __init__(self) -> None:
        self._last_observation: OpponentObservation | None = None
        self._last_observed_turn: int = 0
        self._current_visible_position: Coord | None = None
        self._last_seen: Coord | None = None
        self._last_seen_turn: int | None = None
        self._movement_records: list[MovementRecord] = []
        self._direction_counts: dict[Direction, int] = {
            direction: 0 for direction in DIRECTIONS
        }
        self._visible_observations: int = 0

    def reset(self) -> None:
        """Clear all observations and return the model to its initial state."""
        self._last_observation = None
        self._last_observed_turn = 0
        self._current_visible_position = None
        self._last_seen = None
        self._last_seen_turn = None
        self._movement_records.clear()
        self._direction_counts = {direction: 0 for direction in DIRECTIONS}
        self._visible_observations = 0

    def observe(
        self, board: BoardState, turn: int | None = None
    ) -> OpponentSnapshot:
        """Record the opponent state from ``board`` and return a snapshot.

        Args:
            board: Current client-side board memory. ``board.opp`` is the
                currently visible opponent, while ``board.opp_last_seen`` is
                the client's remembered last position.
            turn: Explicit observation turn. Defaults to ``board.turn``.

        Returns:
            The updated :class:`OpponentSnapshot`.

        Raises:
            ValueError: If ``turn`` is negative.
        """
        observation_turn = board.turn if turn is None else int(turn)
        if observation_turn < 0:
            raise ValueError(f"Observation turn must be non-negative, got {turn!r}")

        visible_position = board.opp
        if visible_position is not None:
            visible_position = (int(visible_position[0]), int(visible_position[1]))

        observation = OpponentObservation(
            turn=observation_turn,
            position=visible_position,
            visible=visible_position is not None,
        )
        if self._last_observation == observation:
            return self._build_snapshot(observation_turn)

        if visible_position is not None:
            if (
                self._last_seen is not None
                and self._last_seen_turn is not None
                and observation_turn > self._last_seen_turn
            ):
                self._record_transition(
                    start=self._last_seen,
                    end=visible_position,
                    previous_turn=self._last_seen_turn,
                    turn=observation_turn,
                )
            self._last_seen = visible_position
            self._last_seen_turn = observation_turn
            self._visible_observations += 1
        elif self._last_seen is None and board.opp_last_seen is not None:
            self._last_seen = (
                int(board.opp_last_seen[0]),
                int(board.opp_last_seen[1]),
            )
            # The match-start position is known at turn 0; later fallback
            # observations have an unknown confirmation turn.
            self._last_seen_turn = 0 if observation_turn == 0 else None

        self._last_observation = observation
        self._last_observed_turn = observation_turn
        self._current_visible_position = visible_position
        return self._build_snapshot(observation_turn)

    def snapshot(self) -> OpponentSnapshot:
        """Return the most recent snapshot without recording a new observation."""
        return self._build_snapshot(self._last_observed_turn)

    @property
    def last_observation(self) -> OpponentObservation | None:
        """The most recent observation, or ``None`` before the first call."""
        return self._last_observation

    @property
    def movements(self) -> tuple[MovementRecord, ...]:
        """All recorded visible-to-visible opponent transitions."""
        return tuple(self._movement_records)

    def movement_summary(self) -> MovementSummary:
        """Return a compact aggregate of observed movement."""
        return MovementSummary(
            visible_observations=self._visible_observations,
            recorded_moves=len(self._movement_records),
            direction_counts=dict(self._direction_counts),
            last_move=(
                self._movement_records[-1] if self._movement_records else None
            ),
        )

    def possible_moves(self, board: BoardState) -> tuple[OpponentMove, ...]:
        """Enumerate candidate next positions for the opponent.

        The origin is the currently visible opponent position when available,
        otherwise the model's last observed position, otherwise the board's
        remembered ``opp_last_seen``. Movement rules come from the existing
        :class:`~core.board_analysis.BoardAnalyzer`, so known obstacles and
        trails are respected while unexplored cells remain candidates.

        The agent's own position is excluded only while the opponent is
        currently visible. A visible adjacent agent is inside the opponent's
        vision window, so the opponent cannot move onto it. When the opponent
        is stale, that reasoning no longer applies to the last-seen anchor:
        the agent may have moved into the anchor's neighbourhood since then,
        so ``board.pos`` remains a candidate. Stale candidates are labelled
        with ``from_stale_information=True``.

        Args:
            board: Current board memory.

        Returns:
            Candidate moves in :data:`client.DIRECTIONS` order. Empty when no
            opponent position is known.
        """
        visible_position = board.opp
        anchor = visible_position
        if anchor is None:
            anchor = self._last_seen
        if anchor is None:
            anchor = board.opp_last_seen
        if anchor is None:
            return ()

        anchor = (int(anchor[0]), int(anchor[1]))
        opponent_visible = visible_position is not None
        analyzer = BoardAnalyzer(board)
        candidates: list[OpponentMove] = []
        for legal_move in analyzer.legal_moves(anchor):
            destination = legal_move.destination
            if opponent_visible and destination == board.pos:
                continue
            candidates.append(
                OpponentMove(
                    direction=legal_move.direction,
                    destination=destination,
                    terrain=analyzer.classify(destination),
                    in_current_vision=board.in_vision(
                        destination[0], destination[1]
                    ),
                    from_stale_information=not opponent_visible,
                )
            )
        return tuple(candidates)

    def estimate(
        self, board: BoardState, turn: int | None = None
    ) -> OpponentEstimate:
        """Observe ``board`` and build a complete opponent estimate.

        Args:
            board: Current board memory.
            turn: Explicit observation turn. Defaults to ``board.turn``.

        Returns:
            An :class:`OpponentEstimate` combining the snapshot, candidate
            moves, and movement summary.
        """
        snapshot = self.observe(board, turn=turn)
        return OpponentEstimate(
            snapshot=snapshot,
            possible_moves=self.possible_moves(board),
            movement=self.movement_summary(),
        )

    def _record_transition(
        self,
        *,
        start: Coord,
        end: Coord,
        previous_turn: int,
        turn: int,
    ) -> None:
        elapsed_turns = turn - previous_turn
        direction: Direction | None = None
        if elapsed_turns == 1:
            for candidate in DIRECTIONS:
                delta_row, delta_col = DIR_DELTAS[candidate]
                if (
                    start[0] + delta_row,
                    start[1] + delta_col,
                ) == end:
                    direction = candidate
                    break

        self._movement_records.append(
            MovementRecord(
                turn=turn,
                previous_turn=previous_turn,
                start=start,
                end=end,
                direction=direction,
                elapsed_turns=elapsed_turns,
            )
        )
        if direction is not None:
            self._direction_counts[direction] += 1

    def _build_snapshot(self, turn: int) -> OpponentSnapshot:
        if self._last_seen_turn is None:
            turns_since_seen: int | None = None
        else:
            turns_since_seen = max(0, turn - self._last_seen_turn)

        return OpponentSnapshot(
            turn=turn,
            position=self._current_visible_position,
            last_seen=self._last_seen,
            last_seen_turn=self._last_seen_turn,
            turns_since_seen=turns_since_seen,
        )
