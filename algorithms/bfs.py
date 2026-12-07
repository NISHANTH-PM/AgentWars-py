"""Breadth-first reachability and shortest-path utilities.

This module builds on :class:`core.board_analysis.BoardAnalyzer` and its
:class:`~core.board_analysis.CellClass` classification. It performs BFS over
the eight-direction movement graph used by AgentWars.

Traversal policy:

* ``KNOWN_FREE`` cells are always traversable.
* ``UNEXPLORED`` cells are traversable only when the caller sets
  ``allow_unexplored=True``.
* ``OBSTACLE``, ``TRAIL`` and ``OPPONENT`` cells are never traversable.

The starting coordinate is always seeded as reachable at distance ``0`` (the
agent is already standing there), even though entering another blocked cell is
never allowed.

A :class:`Pathfinder` snapshots the board classification when constructed so
that repeated queries can be cached safely. Create a new ``Pathfinder`` when
the underlying board changes (normally once per turn).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from client import Coord
from core.board_analysis import BoardAnalyzer, CellClass

__all__ = [
    "PathResult",
    "Pathfinder",
    "ReachabilityResult",
    "reachable_cells",
    "shortest_distance",
    "shortest_path",
]


@dataclass(frozen=True, slots=True)
class ReachabilityResult:
    """Result of a BFS reachability traversal from one coordinate.

    Attributes:
        start: The coordinate the traversal started from.
        allow_unexplored: Whether unexplored cells were traversable.
        distances: Minimum number of moves from ``start`` to each visited cell.
            Always includes ``start`` at distance ``0``.
        parents: BFS parent of each visited cell; ``start`` maps to ``None``.
        order: Coordinates in BFS discovery order.
        known_free: Visited cells classified as ``KNOWN_FREE``. A ``start``
            whose own cell is blocked is not included here.
        unexplored: Visited cells classified as ``UNEXPLORED``. A ``start``
            whose own cell is blocked is not included here.
    """

    start: Coord
    allow_unexplored: bool
    distances: Mapping[Coord, int]
    parents: Mapping[Coord, Coord | None]
    order: tuple[Coord, ...]
    known_free: frozenset[Coord]
    unexplored: frozenset[Coord]

    def __post_init__(self) -> None:
        """Freeze the traversal mappings so cached results cannot be mutated."""
        if not isinstance(self.distances, MappingProxyType):
            object.__setattr__(
                self, "distances", MappingProxyType(self.distances)
            )
        if not isinstance(self.parents, MappingProxyType):
            object.__setattr__(
                self, "parents", MappingProxyType(self.parents)
            )

    @property
    def reachable(self) -> frozenset[Coord]:
        """All cells visited by the traversal, including ``start``.

        This is derived from :attr:`distances`, so ``start`` remains reachable
        even when its cell is classified as ``OPPONENT``, ``TRAIL``, or
        ``OBSTACLE``.
        """
        return frozenset(self.distances)

    def is_reachable(self, coord: Coord) -> bool:
        """Return ``True`` if ``coord`` was reached from ``start``."""
        return coord in self.distances

    def distance_to(self, coord: Coord) -> int | None:
        """Return the shortest distance to ``coord``, or ``None`` if unreachable."""
        return self.distances.get(coord)


@dataclass(frozen=True, slots=True)
class PathResult:
    """Result of a shortest-path query.

    Attributes:
        start: Path start coordinate.
        target: Path target coordinate.
        found: Whether a path exists.
        path: Full path including both endpoints, or ``()`` when not found.
        distance: Number of moves, or ``None`` when not found.
    """

    start: Coord
    target: Coord
    found: bool
    path: tuple[Coord, ...]
    distance: int | None


class Pathfinder:
    """Reusable BFS pathfinder over a snapshot of a board position.

    The board classification is captured at construction time. This makes
    repeated reachability, path, and distance queries safe to cache within a
    single game turn. Construct a new ``Pathfinder`` whenever the board changes.

    Args:
        analyzer: Analyzer over the board to snapshot.
        allow_unexplored: Whether ``UNEXPLORED`` cells may be entered.
    """

    def __init__(
        self,
        analyzer: BoardAnalyzer,
        *,
        allow_unexplored: bool = False,
    ) -> None:
        self._analyzer = analyzer
        self._classes: dict[Coord, CellClass] = analyzer.classify_all()
        self.allow_unexplored = allow_unexplored
        self._cache: dict[Coord, ReachabilityResult] = {}

    def reachable_from(self, start: Coord) -> ReachabilityResult:
        """Run BFS from ``start`` and return all reachable cells.

        Args:
            start: In-bounds starting coordinate.

        Returns:
            A :class:`ReachabilityResult` with distances, parents, and cells
            partitioned into known-free and unexplored sets.

        Raises:
            ValueError: If ``start`` is outside the board.
        """
        start = self._validate(start)
        cached = self._cache.get(start)
        if cached is not None:
            return cached

        distances: dict[Coord, int] = {start: 0}
        parents: dict[Coord, Coord | None] = {start: None}
        order: list[Coord] = [start]
        queue: deque[Coord] = deque([start])

        while queue:
            current = queue.popleft()
            next_distance = distances[current] + 1
            for neighbor in self._analyzer.neighbors(current):
                if neighbor in distances:
                    continue
                if not self._is_traversable(neighbor):
                    continue
                distances[neighbor] = next_distance
                parents[neighbor] = current
                order.append(neighbor)
                queue.append(neighbor)

        known_free = frozenset(
            coord
            for coord in order
            if self._classes[coord] is CellClass.KNOWN_FREE
        )
        unexplored = frozenset(
            coord
            for coord in order
            if self._classes[coord] is CellClass.UNEXPLORED
        )

        result = ReachabilityResult(
            start=start,
            allow_unexplored=self.allow_unexplored,
            distances=distances,
            parents=parents,
            order=tuple(order),
            known_free=known_free,
            unexplored=unexplored,
        )
        self._cache[start] = result
        return result

    def shortest_path(self, start: Coord, target: Coord) -> PathResult:
        """Return a shortest path from ``start`` to ``target``.

        If ``start == target`` the path is ``(start,)`` with distance ``0``.
        If no path exists, the result has ``found=False``, an empty path, and
        ``distance=None``.

        Raises:
            ValueError: If ``start`` or ``target`` is outside the board.
        """
        start = self._validate(start)
        target = self._validate(target)

        if start == target:
            return PathResult(
                start=start,
                target=target,
                found=True,
                path=(start,),
                distance=0,
            )

        reachability = self.reachable_from(start)
        distance = reachability.distance_to(target)
        if distance is None:
            return PathResult(
                start=start,
                target=target,
                found=False,
                path=(),
                distance=None,
            )

        path: list[Coord] = []
        node: Coord | None = target
        while node is not None:
            path.append(node)
            node = reachability.parents[node]
        path.reverse()

        return PathResult(
            start=start,
            target=target,
            found=True,
            path=tuple(path),
            distance=distance,
        )

    def distance(self, start: Coord, target: Coord) -> int | None:
        """Return the shortest-path distance, or ``None`` if unreachable.

        Reuses the cached reachability result for ``start`` when available.

        Raises:
            ValueError: If ``start`` or ``target`` is outside the board.
        """
        start = self._validate(start)
        target = self._validate(target)
        if start == target:
            return 0
        return self.reachable_from(start).distance_to(target)

    def clear_cache(self) -> None:
        """Discard cached reachability results."""
        self._cache.clear()

    def _is_traversable(self, coord: Coord) -> bool:
        """Return whether BFS may enter ``coord`` under the policy."""
        cell_class = self._classes[coord]
        if cell_class is CellClass.KNOWN_FREE:
            return True
        if cell_class is CellClass.UNEXPLORED:
            return self.allow_unexplored
        return False

    def _validate(self, coord: Coord) -> Coord:
        """Return ``coord`` as a tuple after validating board bounds."""
        row, col = coord
        if not self._analyzer.in_bounds((row, col)):
            raise ValueError(
                f"Coordinate {coord!r} is outside the "
                f"{self._analyzer.board.size}x{self._analyzer.board.size} board"
            )
        return (row, col)


def reachable_cells(
    analyzer: BoardAnalyzer,
    start: Coord,
    *,
    allow_unexplored: bool = False,
) -> ReachabilityResult:
    """One-off BFS reachability query from ``start``.

    For several queries against the same board, construct a :class:`Pathfinder`
    instead so the classification and BFS results can be reused.
    """
    return Pathfinder(
        analyzer, allow_unexplored=allow_unexplored
    ).reachable_from(start)


def shortest_path(
    analyzer: BoardAnalyzer,
    start: Coord,
    target: Coord,
    *,
    allow_unexplored: bool = False,
) -> PathResult:
    """One-off shortest-path query between ``start`` and ``target``."""
    return Pathfinder(
        analyzer, allow_unexplored=allow_unexplored
    ).shortest_path(start, target)


def shortest_distance(
    analyzer: BoardAnalyzer,
    start: Coord,
    target: Coord,
    *,
    allow_unexplored: bool = False,
) -> int | None:
    """One-off shortest-path distance query, or ``None`` if unreachable."""
    return Pathfinder(
        analyzer, allow_unexplored=allow_unexplored
    ).distance(start, target)
