"""Territory reachability, evaluation, and comparison.

This module turns :class:`~core.board_analysis.BoardAnalyzer` state into
territory summaries for movement and survival modules. It deliberately contains
no movement selection or final scoring. All traversal is delegated to
:class:`algorithms.bfs.Pathfinder`, so the eight-direction movement graph and
fog-of-war rules are defined in exactly one place.

Two exploration policies are supported:

``CONSERVATIVE``
    Only cells currently classified as ``KNOWN_FREE`` are traversable. The
    resulting area is the *guaranteed* space the agent can reach with perfect
    knowledge of what is observable now.

``OPTIMISTIC``
    ``UNEXPLORED`` cells are also traversable. The resulting area is an *upper
    bound* that assumes every unexplored cell is free. Unreachable unexplored
    cells remain uncertain; this module never guesses their true status.

Known and unexplored reachable cells are reported separately so callers can
distinguish exact information from uncertain space. A comparison never infers
territory from stale opponent sightings and never assumes the opponent's side
of the board is observable.

Coordinate convention matches the rest of the project: ``(row, col)`` with
``0 <= row, col < board.size``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from algorithms.bfs import Pathfinder, ReachabilityResult
from client import Coord
from core.board_analysis import BoardAnalyzer

__all__ = [
    "ComparisonOutcome",
    "DEFAULT_LIMITED_THRESHOLD",
    "ExplorationPolicy",
    "TerritoryAnalyzer",
    "TerritoryComparison",
    "TerritoryEvaluation",
    "TerritoryResult",
    "compare_territories",
    "evaluate_territory",
    "evaluate_territory_bounds",
]

DEFAULT_LIMITED_THRESHOLD = 3
"""Reachable-area threshold at or below which expansion is considered limited."""


class ExplorationPolicy(str, Enum):
    """How unexplored cells are treated during a territory traversal."""

    CONSERVATIVE = "conservative"
    OPTIMISTIC = "optimistic"

    @property
    def allow_unexplored(self) -> bool:
        """Whether this policy lets BFS enter ``UNEXPLORED`` cells."""
        return self is ExplorationPolicy.OPTIMISTIC


@dataclass(frozen=True, slots=True)
class TerritoryResult:
    """Territory reachable from one starting position under one policy.

    Attributes:
        start: The coordinate the traversal started from.
        policy: The exploration policy used for the traversal.
        known_free: Reachable cells classified as ``KNOWN_FREE``.
        unexplored: Reachable cells classified as ``UNEXPLORED``.
        distances: Minimum move count from ``start`` to each reachable cell.
        parents: BFS parent of each reachable cell; ``start`` maps to ``None``.
        order: Reachable coordinates in BFS discovery order.
        limited_threshold: Area threshold used by :attr:`limited_expansion`.

    The sets and the coordinate order are immutable. The distance and parent
    mappings are exposed as read-only ``Mapping`` views.
    """

    start: Coord
    policy: ExplorationPolicy
    known_free: frozenset[Coord]
    unexplored: frozenset[Coord]
    distances: Mapping[Coord, int] = field(
        compare=False, hash=False, repr=False
    )
    parents: Mapping[Coord, Coord | None] = field(
        compare=False, hash=False, repr=False
    )
    order: tuple[Coord, ...] = field(compare=False, hash=False, repr=False)
    limited_threshold: int = DEFAULT_LIMITED_THRESHOLD

    @property
    def reachable(self) -> frozenset[Coord]:
        """All reachable cells, including ``start`` even if it is blocked.

        This is derived from :attr:`distances` rather than the
        classification-specific sets, so the seeded start cell is never
        dropped when it is classified as ``OPPONENT``, ``TRAIL``, or
        ``OBSTACLE``.
        """
        return frozenset(self.distances) | {self.start}

    @property
    def reachable_area(self) -> int:
        """Number of reachable cells, including ``start``."""
        return len(self.reachable)

    @property
    def known_area(self) -> int:
        """Number of reachable cells that are known to be free."""
        return len(self.known_free)

    @property
    def unexplored_area(self) -> int:
        """Number of reachable cells that are still unexplored."""
        return len(self.unexplored)

    @property
    def average_distance(self) -> float:
        """Mean shortest-path distance to reachable cells including ``start``."""
        if not self.distances:
            return 0.0
        return sum(self.distances.values()) / len(self.distances)

    @property
    def max_distance(self) -> int:
        """Greatest shortest-path distance to a reachable cell."""
        return max(self.distances.values(), default=0)

    @property
    def limited_expansion(self) -> bool:
        """Whether reachable area is at or below :attr:`limited_threshold`."""
        return self.is_limited()

    def is_limited(self, threshold: int | None = None) -> bool:
        """Return whether reachable area is at or below ``threshold``.

        Args:
            threshold: Override for :attr:`limited_threshold`.
        """
        limit = self.limited_threshold if threshold is None else threshold
        return self.reachable_area <= limit

    def is_reachable(self, coord: Coord) -> bool:
        """Return ``True`` if ``coord`` is reachable from :attr:`start`."""
        return coord in self.distances

    def distance_to(self, coord: Coord) -> int | None:
        """Return the shortest distance to ``coord``, or ``None`` if unreachable."""
        return self.distances.get(coord)


@dataclass(frozen=True, slots=True)
class TerritoryEvaluation:
    """Both policy bounds for one starting position.

    ``conservative`` is the exact territory reachable using only currently
    known-free cells. ``optimistic`` additionally walks through unexplored
    cells and is therefore an upper bound, not a promise about hidden terrain.
    """

    position: Coord
    conservative: TerritoryResult
    optimistic: TerritoryResult

    def __post_init__(self) -> None:
        if self.conservative.start != self.position:
            raise ValueError(
                "conservative result start does not match evaluation position"
            )
        if self.optimistic.start != self.position:
            raise ValueError(
                "optimistic result start does not match evaluation position"
            )
        if self.conservative.policy is not ExplorationPolicy.CONSERVATIVE:
            raise ValueError("conservative result must use the conservative policy")
        if self.optimistic.policy is not ExplorationPolicy.OPTIMISTIC:
            raise ValueError("optimistic result must use the optimistic policy")

    @property
    def known_area(self) -> int:
        """Reachable known-free cells under the conservative policy."""
        return self.conservative.known_area

    @property
    def lower_bound_area(self) -> int:
        """Guaranteed reachable area using only currently known-free cells."""
        return self.conservative.reachable_area

    @property
    def upper_bound_area(self) -> int:
        """Optimistic reachable area if every reached unexplored cell is free."""
        return self.optimistic.reachable_area

    @property
    def uncertain_area(self) -> int:
        """Cells whose reachability depends on hidden terrain being free."""
        return max(0, self.upper_bound_area - self.lower_bound_area)

    @property
    def has_uncertain_expansion(self) -> bool:
        """Whether exploration could reveal additional reachable cells."""
        return self.uncertain_area > 0

    @property
    def average_distance(self) -> float:
        """Conservative mean distance to reachable known territory."""
        return self.conservative.average_distance

    @property
    def max_distance(self) -> int:
        """Conservative maximum distance to reachable known territory."""
        return self.conservative.max_distance

    @property
    def limited_expansion(self) -> bool:
        """Whether conservative reachable area is at or below the threshold."""
        return self.conservative.limited_expansion

    def is_limited(self, threshold: int | None = None) -> bool:
        """Return whether the conservative area is at or below ``threshold``."""
        return self.conservative.is_limited(threshold)


class ComparisonOutcome(str, Enum):
    """Outcome of comparing two positions' territory access."""

    FIRST = "FIRST"
    SECOND = "SECOND"
    EQUAL = "EQUAL"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True, slots=True)
class TerritoryComparison:
    """Territory comparison between two starting positions.

    ``known_leader`` uses only currently known information; it is exact about
    the observable board but says nothing about hidden terrain.
    ``optimistic_leader`` uses the upper bounds that include reachable
    unexplored cells. When those two leaders disagree (or either bound is a
    tie), :attr:`outcome` is ``UNCERTAIN``.
    """

    first: TerritoryEvaluation
    second: TerritoryEvaluation

    @property
    def first_known_area(self) -> int:
        """Guaranteed known reachable area from the first position."""
        return self.first.lower_bound_area

    @property
    def second_known_area(self) -> int:
        """Guaranteed known reachable area from the second position."""
        return self.second.lower_bound_area

    @property
    def known_difference(self) -> int:
        """``first_known_area - second_known_area`` (exact known cells)."""
        return self.first_known_area - self.second_known_area

    @property
    def known_leader(self) -> Coord | None:
        """Position with more exactly-known reachable area, or ``None`` on tie."""
        return _leader(
            self.known_difference,
            self.first.position,
            self.second.position,
        )

    @property
    def first_upper_bound(self) -> int:
        """Optimistic reachable area from the first position."""
        return self.first.upper_bound_area

    @property
    def second_upper_bound(self) -> int:
        """Optimistic reachable area from the second position."""
        return self.second.upper_bound_area

    @property
    def optimistic_difference(self) -> int:
        """``first_upper_bound - second_upper_bound`` (includes unexplored)."""
        return self.first_upper_bound - self.second_upper_bound

    @property
    def optimistic_leader(self) -> Coord | None:
        """Position with more optimistic territory, or ``None`` on tie."""
        return _leader(
            self.optimistic_difference,
            self.first.position,
            self.second.position,
        )

    @property
    def more_territory(self) -> Coord | None:
        """Alias for :attr:`known_leader` (exact, observable information)."""
        return self.known_leader

    @property
    def estimated_more_territory(self) -> Coord | None:
        """Alias for :attr:`optimistic_leader` (includes uncertain space)."""
        return self.optimistic_leader

    @property
    def outcome(self) -> ComparisonOutcome:
        """Certain outcome when both bounds agree, otherwise ``UNCERTAIN``."""
        known = self.known_leader
        optimistic = self.optimistic_leader
        if known != optimistic:
            return ComparisonOutcome.UNCERTAIN
        if known is None:
            if (
                self.first.has_uncertain_expansion
                or self.second.has_uncertain_expansion
            ):
                return ComparisonOutcome.UNCERTAIN
            return ComparisonOutcome.EQUAL
        if known == self.first.position:
            return ComparisonOutcome.FIRST
        return ComparisonOutcome.SECOND

    @property
    def is_certain(self) -> bool:
        """Whether the comparison outcome is not ``UNCERTAIN``."""
        return self.outcome is not ComparisonOutcome.UNCERTAIN

    @property
    def is_uncertain(self) -> bool:
        """Whether hidden terrain prevents a definitive comparison."""
        return self.outcome is ComparisonOutcome.UNCERTAIN


def _leader(
    difference: int,
    first: Coord,
    second: Coord,
) -> Coord | None:
    """Return the leading coordinate for a signed difference."""
    if difference > 0:
        return first
    if difference < 0:
        return second
    return None


class TerritoryAnalyzer:
    """Reusable territory analysis facade over a :class:`BoardAnalyzer`.

    Two :class:`Pathfinder` snapshots are created lazily, one per policy, so
    repeated evaluations within a turn share BFS caches. Construct a new
    ``TerritoryAnalyzer`` whenever the underlying board changes.

    Args:
        analyzer: Analyzer over the current board.
        limited_threshold: Default area threshold for limited-expansion checks.
    """

    def __init__(
        self,
        analyzer: BoardAnalyzer,
        *,
        limited_threshold: int = DEFAULT_LIMITED_THRESHOLD,
    ) -> None:
        self._analyzer = analyzer
        self.limited_threshold = limited_threshold
        self._pathfinders: dict[ExplorationPolicy, Pathfinder] = {}

    @property
    def analyzer(self) -> BoardAnalyzer:
        """The underlying board analyzer."""
        return self._analyzer

    def evaluate(
        self,
        position: Coord | None = None,
        *,
        policy: ExplorationPolicy = ExplorationPolicy.CONSERVATIVE,
        limited_threshold: int | None = None,
    ) -> TerritoryResult:
        """Evaluate territory reachable from ``position`` under ``policy``.

        Args:
            position: Starting coordinate. Defaults to ``board.pos``.
            policy: Exploration policy controlling unexplored traversal.
            limited_threshold: Override for the analyzer default threshold.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        start = self._resolve(position)
        reachability = self._pathfinder(policy).reachable_from(start)
        threshold = (
            self.limited_threshold
            if limited_threshold is None
            else limited_threshold
        )
        return _build_result(start, policy, reachability, threshold)

    def evaluate_bounds(
        self,
        position: Coord | None = None,
        *,
        limited_threshold: int | None = None,
    ) -> TerritoryEvaluation:
        """Evaluate ``position`` under both conservative and optimistic policies."""
        start = self._resolve(position)
        threshold = (
            self.limited_threshold
            if limited_threshold is None
            else limited_threshold
        )
        return TerritoryEvaluation(
            position=start,
            conservative=self.evaluate(
                start,
                policy=ExplorationPolicy.CONSERVATIVE,
                limited_threshold=threshold,
            ),
            optimistic=self.evaluate(
                start,
                policy=ExplorationPolicy.OPTIMISTIC,
                limited_threshold=threshold,
            ),
        )

    def compare(
        self,
        first: Coord,
        second: Coord,
        *,
        limited_threshold: int | None = None,
    ) -> TerritoryComparison:
        """Compare territory access from two starting positions.

        Only information available in the board snapshot is used. Hidden
        cells are reported as uncertainty; they are never attributed to the
        opponent or assumed reachable by either side.

        Raises:
            ValueError: If either position is outside the board.
        """
        return TerritoryComparison(
            first=self.evaluate_bounds(
                first, limited_threshold=limited_threshold
            ),
            second=self.evaluate_bounds(
                second, limited_threshold=limited_threshold
            ),
        )

    def _pathfinder(self, policy: ExplorationPolicy) -> Pathfinder:
        """Return the cached pathfinder for ``policy``, creating it if needed."""
        pathfinder = self._pathfinders.get(policy)
        if pathfinder is None:
            pathfinder = Pathfinder(
                self._analyzer,
                allow_unexplored=policy.allow_unexplored,
            )
            self._pathfinders[policy] = pathfinder
        return pathfinder

    def _resolve(self, position: Coord | None) -> Coord:
        """Return a validated coordinate, defaulting to ``board.pos``."""
        start = self._analyzer.board.pos if position is None else position
        row, col = start
        if not self._analyzer.in_bounds((row, col)):
            raise ValueError(
                f"Coordinate {start!r} is outside the "
                f"{self._analyzer.board.size}x{self._analyzer.board.size} board"
            )
        return (row, col)


def _build_result(
    start: Coord,
    policy: ExplorationPolicy,
    reachability: ReachabilityResult,
    limited_threshold: int,
) -> TerritoryResult:
    """Wrap a BFS reachability result in an immutable territory result."""
    return TerritoryResult(
        start=start,
        policy=policy,
        known_free=reachability.known_free,
        unexplored=reachability.unexplored,
        distances=MappingProxyType(dict(reachability.distances)),
        parents=MappingProxyType(dict(reachability.parents)),
        order=reachability.order,
        limited_threshold=limited_threshold,
    )


def evaluate_territory(
    analyzer: BoardAnalyzer,
    position: Coord | None = None,
    *,
    policy: ExplorationPolicy = ExplorationPolicy.CONSERVATIVE,
    limited_threshold: int = DEFAULT_LIMITED_THRESHOLD,
) -> TerritoryResult:
    """One-off territory evaluation under a single exploration policy."""
    return TerritoryAnalyzer(
        analyzer, limited_threshold=limited_threshold
    ).evaluate(position, policy=policy)


def evaluate_territory_bounds(
    analyzer: BoardAnalyzer,
    position: Coord | None = None,
    *,
    limited_threshold: int = DEFAULT_LIMITED_THRESHOLD,
) -> TerritoryEvaluation:
    """One-off territory evaluation under both exploration policies."""
    return TerritoryAnalyzer(
        analyzer, limited_threshold=limited_threshold
    ).evaluate_bounds(position)


def compare_territories(
    analyzer: BoardAnalyzer,
    first: Coord,
    second: Coord,
    *,
    limited_threshold: int = DEFAULT_LIMITED_THRESHOLD,
) -> TerritoryComparison:
    """One-off comparison of territory access from two positions."""
    return TerritoryAnalyzer(
        analyzer, limited_threshold=limited_threshold
    ).compare(first, second)
