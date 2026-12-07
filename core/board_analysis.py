"""Static board analysis for AgentWars: Isolation Arena.

This module exposes simple, typed queries over the client-side ``BoardState``
memory. It deliberately contains no search, scoring, or strategy logic; higher
level modules (BFS, territory analysis, survival evaluation, opponent modelling,
bomb strategy) can consume these primitives without re-deriving the rules.

Coordinate convention matches the rest of the project: ``(row, col)`` with
``0 <= row, col < board.size``. Directions use the canonical eight compass
directions defined in :mod:`client.types`.

Classification precedence (highest first) is:

1. ``OPPONENT`` -- only the currently visible opponent (``board.opp``).
2. ``OBSTACLE`` -- remembered obstacles.
3. ``TRAIL`` -- remembered trails.
4. ``KNOWN_FREE`` -- cells inside ``board.visited_vision``.
5. ``UNEXPLORED`` -- everything else, including ``opp_last_seen``.

A cell that is outside the remembered vision window is therefore never treated
as free or blocked unless its status is explicitly known (obstacle, trail, or
visible opponent). ``opp_last_seen`` is intentionally stale and is not treated
as the opponent's current location.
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

__all__ = [
    "BoardAnalyzer",
    "CellClass",
    "LegalMove",
    "PositionAnalysis",
]


class CellClass(str, Enum):
    """Category of a single board cell.

    Inherits from :class:`str` so values serialize cleanly and remain easy to
    log or compare in tests.
    """

    KNOWN_FREE = "KNOWN_FREE"
    OBSTACLE = "OBSTACLE"
    TRAIL = "TRAIL"
    OPPONENT = "OPPONENT"
    UNEXPLORED = "UNEXPLORED"


@dataclass(frozen=True, slots=True)
class LegalMove:
    """A legal movement direction paired with its destination coordinate."""

    direction: Direction
    destination: Coord


@dataclass(frozen=True, slots=True)
class PositionAnalysis:
    """Complete adjacency and movement summary for one board position.

    Attributes:
        position: The position that was analyzed.
        neighbors: All in-bounds eight-direction neighbours.
        known_free_neighbors: Neighbours classified as ``KNOWN_FREE``.
        unexplored_neighbors: Neighbours classified as ``UNEXPLORED``.
        legal_moves: Legal movement options and their destinations.
    """

    position: Coord
    neighbors: tuple[Coord, ...]
    known_free_neighbors: tuple[Coord, ...]
    unexplored_neighbors: tuple[Coord, ...]
    legal_moves: tuple[LegalMove, ...]

    @property
    def legal_destinations(self) -> tuple[Coord, ...]:
        """Destination coordinates for all :attr:`legal_moves`."""
        return tuple(move.destination for move in self.legal_moves)


@dataclass(slots=True)
class BoardAnalyzer:
    """Read-only analysis facade over a :class:`~client.board.BoardState`.

    The analyzer holds a reference to the live board and always reads the
    current state, so it can be created once per match and reused every turn.

    Example:
        >>> analyzer = BoardAnalyzer(state.board)
        >>> analyzer.classify(state.board.pos)
        <CellClass.KNOWN_FREE: 'KNOWN_FREE'>
        >>> analyzer.legal_moves()
        (LegalMove(direction='N', destination=(3, 4)), ...)
    """

    board: BoardState

    def in_bounds(self, coord: Coord) -> bool:
        """Return ``True`` if ``coord`` is inside the board."""
        row, col = coord
        return self.board.in_bounds(row, col)

    def classify(self, coord: Coord) -> CellClass:
        """Classify a single coordinate.

        Args:
            coord: ``(row, col)`` within the board.

        Returns:
            The cell's :class:`CellClass`.

        Raises:
            ValueError: If ``coord`` lies outside the board.
        """
        row, col = self._resolve(coord)
        target = (row, col)

        if target == self.board.opp:
            return CellClass.OPPONENT
        if target in self.board.obstacles:
            return CellClass.OBSTACLE
        if target in self.board.trails:
            return CellClass.TRAIL
        if target in self.board.visited_vision:
            return CellClass.KNOWN_FREE
        return CellClass.UNEXPLORED

    def neighbors(self, coord: Coord | None = None) -> tuple[Coord, ...]:
        """Return all in-bounds eight-direction neighbours of ``coord``.

        This is pure grid adjacency and says nothing about passability; use
        :meth:`legal_moves` for movement legality.

        Args:
            coord: Coordinate to expand. Defaults to ``board.pos``.

        Returns:
            In-bounds neighbour coordinates in :data:`client.DIRECTIONS` order.

        Raises:
            ValueError: If the starting coordinate is outside the board.
        """
        row, col = self._resolve(coord)
        result: list[Coord] = []
        for direction in DIRECTIONS:
            d_row, d_col = DIR_DELTAS[direction]
            next_row, next_col = row + d_row, col + d_col
            if self.board.in_bounds(next_row, next_col):
                result.append((next_row, next_col))
        return tuple(result)

    def known_free_neighbors(
        self, coord: Coord | None = None
    ) -> tuple[Coord, ...]:
        """Return neighbours classified as :attr:`CellClass.KNOWN_FREE`."""
        return tuple(
            neighbor
            for neighbor in self.neighbors(coord)
            if self.classify(neighbor) is CellClass.KNOWN_FREE
        )

    def unexplored_neighbors(
        self, coord: Coord | None = None
    ) -> tuple[Coord, ...]:
        """Return neighbours classified as :attr:`CellClass.UNEXPLORED`."""
        return tuple(
            neighbor
            for neighbor in self.neighbors(coord)
            if self.classify(neighbor) is CellClass.UNEXPLORED
        )

    def legal_moves(self, coord: Coord | None = None) -> tuple[LegalMove, ...]:
        """Return legal moves and destinations from ``coord``.

        Delegates the actual rule checks to ``BoardState.legal_moves`` and
        ``BoardState.simulate_move`` so movement legality is not duplicated.

        Args:
            coord: Starting coordinate. Defaults to ``board.pos``.

        Returns:
            Legal moves in :data:`client.DIRECTIONS` order.

        Raises:
            ValueError: If the starting coordinate is outside the board.
        """
        start = self._resolve(coord)
        moves: list[LegalMove] = []
        for direction in self.board.legal_moves(pos=start):
            destination = self.board.simulate_move(direction, pos=start)
            if destination is not None:
                moves.append(
                    LegalMove(direction=direction, destination=destination)
                )
        return tuple(moves)

    def legal_destinations(
        self, coord: Coord | None = None
    ) -> tuple[Coord, ...]:
        """Return destinations reachable in one legal move from ``coord``."""
        return tuple(move.destination for move in self.legal_moves(coord))

    def analyze_position(
        self, coord: Coord | None = None
    ) -> PositionAnalysis:
        """Build a :class:`PositionAnalysis` for ``coord`` in a single pass.

        Args:
            coord: Coordinate to analyze. Defaults to ``board.pos``.
        """
        start = self._resolve(coord)
        neighbors = self.neighbors(start)
        classes = {neighbor: self.classify(neighbor) for neighbor in neighbors}
        return PositionAnalysis(
            position=start,
            neighbors=neighbors,
            known_free_neighbors=tuple(
                neighbor
                for neighbor in neighbors
                if classes[neighbor] is CellClass.KNOWN_FREE
            ),
            unexplored_neighbors=tuple(
                neighbor
                for neighbor in neighbors
                if classes[neighbor] is CellClass.UNEXPLORED
            ),
            legal_moves=self.legal_moves(start),
        )

    def classify_all(self) -> dict[Coord, CellClass]:
        """Classify every cell on the board.

        Useful for whole-board consumers such as BFS and territory analysis.
        The returned mapping is keyed by ``(row, col)`` and contains exactly
        ``board.size ** 2`` entries.
        """
        size = self.board.size
        return {
            (row, col): self.classify((row, col))
            for row in range(size)
            for col in range(size)
        }

    def _resolve(self, coord: Coord | None) -> Coord:
        """Return ``coord`` (or ``board.pos``) after validating bounds."""
        start = self.board.pos if coord is None else coord
        row, col = start
        if not self.board.in_bounds(row, col):
            raise ValueError(
                f"Coordinate {start!r} is outside the "
                f"{self.board.size}x{self.board.size} board"
            )
        return (row, col)
