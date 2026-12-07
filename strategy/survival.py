"""Structured survival analysis for AgentWars: Isolation Arena.

This module describes how much movement room the agent has without choosing a
move and without assigning a single opaque score. It builds only on the
existing :class:`core.board_analysis.BoardAnalyzer` and
:class:`algorithms.bfs.Pathfinder` interfaces, so movement legality and
fog-of-war classification keep a single source of truth.

The engine reports four layers of information:

* :class:`LocalMobility` -- immediately available legal moves from a cell,
  separated into known-free and unexplored destinations.
* :class:`DeadEndAnalysis` -- exits, near-dead-ends, straight corridors, and
  locally constrained positions.
* :class:`EscapeAnalysis` -- per-candidate onward mobility plus reachable
  area under a :class:`ExplorationPolicy`.
* :class:`SurvivalAssessment` -- a bundle of the three layers with combined
  indicators such as trap risk and uncertainty.

Typical use::

    analyzer = BoardAnalyzer(state.board)
    survival = SurvivalAnalyzer(analyzer)
    assessment = survival.analyze(state.board.pos)
    if assessment.potential_trap:
        ...

Fog-of-war policy:

* ``KNOWN_FREE`` destinations are treated as confirmed movement space.
* ``UNEXPLORED`` destinations are reported separately and are never silently
  assumed free. A conservative policy does not count them as confirmed exits;
  an optimistic policy treats them as traversable when measuring reachable
  area.
* ``OBSTACLE``, ``TRAIL``, and ``OPPONENT`` cells are never traversable.

The module intentionally contains no move ordering, no bomb strategy, and no
final movement score. Every result is a plain immutable structure that a
higher-level movement evaluator can consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from algorithms.bfs import Pathfinder
from client import BoardState, Coord, Direction
from core.board_analysis import BoardAnalyzer, CellClass, LegalMove

__all__ = [
    "CandidateMobility",
    "DeadEndAnalysis",
    "DeadEndKind",
    "EscapeAnalysis",
    "ExplorationPolicy",
    "LocalMobility",
    "SurvivalAnalyzer",
    "SurvivalAssessment",
    "Uncertainty",
]

_OPPOSITE_DIRECTIONS: dict[Direction, Direction] = {
    "N": "S",
    "NE": "SW",
    "E": "W",
    "SE": "NW",
    "S": "N",
    "SW": "NE",
    "W": "E",
    "NW": "SE",
}


class ExplorationPolicy(str, Enum):
    """How unexplored cells are treated while measuring reachable space.

    Attributes:
        CONSERVATIVE: Only remembered ``KNOWN_FREE`` cells count as reachable.
            Unexplored neighbours are reported but are not treated as confirmed
            escape routes.
        OPTIMISTIC: ``UNEXPLORED`` cells are traversable while measuring
            reachable space, modelling the best case if fog hides open floor.
    """

    CONSERVATIVE = "CONSERVATIVE"
    OPTIMISTIC = "OPTIMISTIC"

    @property
    def allow_unexplored(self) -> bool:
        """Return ``True`` when the policy lets BFS enter unexplored cells."""
        return self is ExplorationPolicy.OPTIMISTIC


class DeadEndKind(str, Enum):
    """Local exit-count category for a position.

    Attributes:
        DEAD_END: No available exit.
        NEAR_DEAD_END: Exactly one available exit.
        CONSTRAINED: Exactly two available exits.
        OPEN: Three or more available exits.
    """

    DEAD_END = "DEAD_END"
    NEAR_DEAD_END = "NEAR_DEAD_END"
    CONSTRAINED = "CONSTRAINED"
    OPEN = "OPEN"


@dataclass(frozen=True, slots=True)
class LocalMobility:
    """Immediate movement options from one position.

    Attributes:
        position: The position these options describe.
        legal_moves: Every legal move from ``position`` in
            :data:`client.DIRECTIONS` order.
        known_free_destinations: Destinations classified as
            :attr:`CellClass.KNOWN_FREE`.
        unexplored_destinations: Destinations classified as
            :attr:`CellClass.UNEXPLORED`.
        blocked_neighbors: In-bounds neighbours currently blocked by an
            obstacle, trail, or the visible opponent.
        trail_excluded: A neighbour deliberately excluded because it will
            become a trail after moving into this position, or ``None``.

    Notes:
        ``legal_moves`` normally equals the union of
        ``known_free_destinations`` and ``unexplored_destinations``. When
        :attr:`trail_excluded` is set, the move that would step back onto the
        agent's previous tile is omitted because that tile will be a trail.
    """

    position: Coord
    legal_moves: tuple[LegalMove, ...]
    known_free_destinations: tuple[Coord, ...]
    unexplored_destinations: tuple[Coord, ...]
    blocked_neighbors: tuple[Coord, ...]
    trail_excluded: Coord | None = None

    @property
    def move_count(self) -> int:
        """Number of immediately available legal moves."""
        return len(self.legal_moves)

    @property
    def known_free_count(self) -> int:
        """Number of destinations with confirmed free floor."""
        return len(self.known_free_destinations)

    @property
    def unexplored_count(self) -> int:
        """Number of destinations whose terrain is still unknown."""
        return len(self.unexplored_destinations)

    @property
    def blocked_count(self) -> int:
        """Number of blocked neighbours."""
        return len(self.blocked_neighbors)

    @property
    def has_exit(self) -> bool:
        """Return ``True`` if at least one legal move exists."""
        return bool(self.legal_moves)

    @property
    def has_known_free_exit(self) -> bool:
        """Return ``True`` if at least one legal destination is known free."""
        return bool(self.known_free_destinations)

    @property
    def has_unexplored_exit(self) -> bool:
        """Return ``True`` if at least one legal destination is unexplored."""
        return bool(self.unexplored_destinations)


@dataclass(frozen=True, slots=True)
class CandidateMobility:
    """Movement availability after taking one candidate move.

    The onward :class:`LocalMobility` is evaluated at ``destination`` with the
    origin tile excluded, because that tile becomes a trail once the agent
    leaves it.

    Attributes:
        origin: Position the candidate move starts from.
        direction: Compass direction of the candidate move.
        destination: Resulting coordinate.
        terrain: Board classification of ``destination``; normally
            :attr:`CellClass.KNOWN_FREE` or :attr:`CellClass.UNEXPLORED`.
        mobility: Local mobility measured at ``destination``.
    """

    origin: Coord
    direction: Direction
    destination: Coord
    terrain: CellClass
    mobility: LocalMobility

    @property
    def onward_move_count(self) -> int:
        """Number of legal moves available after the candidate move."""
        return self.mobility.move_count

    @property
    def onward_known_free_count(self) -> int:
        """Number of known-free moves available after the candidate move."""
        return self.mobility.known_free_count

    @property
    def onward_unexplored_count(self) -> int:
        """Number of unexplored moves available after the candidate move."""
        return self.mobility.unexplored_count

    @property
    def is_known_free(self) -> bool:
        """Return ``True`` if the destination is remembered as free."""
        return self.terrain is CellClass.KNOWN_FREE

    @property
    def is_unexplored(self) -> bool:
        """Return ``True`` if the destination terrain is unknown."""
        return self.terrain is CellClass.UNEXPLORED


@dataclass(frozen=True, slots=True)
class DeadEndAnalysis:
    """Local dead-end, corridor, and constraint indicators.

    Attributes:
        position: The position being described.
        exits: All legal moves from ``position``.
        known_free_exits: Legal moves whose destination is known free.
        unexplored_exits: Legal moves whose destination is unexplored.
    """

    position: Coord
    exits: tuple[LegalMove, ...]
    known_free_exits: tuple[LegalMove, ...]
    unexplored_exits: tuple[LegalMove, ...]

    @property
    def exit_count(self) -> int:
        """Total number of available exits (known free plus unexplored)."""
        return len(self.exits)

    @property
    def known_free_exit_count(self) -> int:
        """Number of exits onto confirmed free floor."""
        return len(self.known_free_exits)

    @property
    def unexplored_exit_count(self) -> int:
        """Number of exits into unexplored terrain."""
        return len(self.unexplored_exits)

    @property
    def exit_directions(self) -> tuple[Direction, ...]:
        """Directions of every available exit."""
        return tuple(exit_move.direction for exit_move in self.exits)

    @property
    def kind(self) -> DeadEndKind:
        """Exit-count category for this position."""
        if self.exit_count == 0:
            return DeadEndKind.DEAD_END
        if self.exit_count == 1:
            return DeadEndKind.NEAR_DEAD_END
        if self.exit_count == 2:
            return DeadEndKind.CONSTRAINED
        return DeadEndKind.OPEN

    @property
    def is_dead_end(self) -> bool:
        """Return ``True`` when no exit is available."""
        return self.exit_count == 0

    @property
    def is_near_dead_end(self) -> bool:
        """Return ``True`` when exactly one exit is available."""
        return self.exit_count == 1

    @property
    def is_dead_end_or_near(self) -> bool:
        """Return ``True`` for zero- or one-exit positions."""
        return self.exit_count <= 1

    @property
    def is_constrained(self) -> bool:
        """Return ``True`` when the position has two or fewer exits."""
        return self.exit_count <= 2

    @property
    def is_corridor(self) -> bool:
        """Return ``True`` for a straight, two-exit narrow corridor.

        A corridor requires exactly two exits in opposite compass directions.
        Two exits at a right angle are reported as constrained but not as a
        straight corridor.
        """
        if self.exit_count != 2:
            return False
        first, second = self.exits
        return _OPPOSITE_DIRECTIONS[first.direction] == second.direction

    @property
    def has_only_unexplored_exits(self) -> bool:
        """Return ``True`` when every exit leads into unexplored terrain."""
        return self.known_free_exit_count == 0 and self.unexplored_exit_count > 0


@dataclass(frozen=True, slots=True)
class EscapeAnalysis:
    """Reachable-space and escape-route analysis from one position.

    Attributes:
        position: Origin of the analysis.
        policy: Exploration policy used to choose :attr:`selected_area`.
        known_free_area: Number of reachable ``KNOWN_FREE`` cells under the
            conservative traversal (unexplored cells are not entered).
        optimistic_area: Number of reachable cells when unexplored cells may
            be entered.
        reachable_unexplored: Unexplored cells reachable under the optimistic
            traversal.
        routes: Onward mobility for every immediately available candidate
            move.
    """

    position: Coord
    policy: ExplorationPolicy
    known_free_area: int
    optimistic_area: int
    reachable_unexplored: int
    routes: tuple[CandidateMobility, ...]

    @property
    def route_count(self) -> int:
        """Number of immediate escape routes."""
        return len(self.routes)

    @property
    def onward_mobilities(self) -> tuple[int, ...]:
        """Onward move counts for each route, in candidate order."""
        return tuple(route.onward_move_count for route in self.routes)

    @property
    def max_onward_mobility(self) -> int:
        """Best onward move count across all routes; ``0`` when none."""
        return max(self.onward_mobilities, default=0)

    @property
    def min_onward_mobility(self) -> int:
        """Worst onward move count across all routes; ``0`` when none."""
        return min(self.onward_mobilities, default=0)

    @property
    def constricted_routes(self) -> tuple[CandidateMobility, ...]:
        """Routes whose destination leaves at most one onward move."""
        return tuple(
            route for route in self.routes if route.onward_move_count <= 1
        )

    @property
    def can_maneuver(self) -> bool:
        """Return ``True`` if some route reaches a cell with two or more moves."""
        return self.max_onward_mobility >= 2

    @property
    def only_constricted_escapes(self) -> bool:
        """Return ``True`` when every available route leads to a cul-de-sac.

        This is the ``movement options rapidly decrease`` indicator: the
        position may have several exits, but none opens onto further room.
        """
        return self.route_count > 0 and self.max_onward_mobility <= 1

    @property
    def has_sharp_mobility_drop(self) -> bool:
        """Return ``True`` when multiple exits all collapse to a cul-de-sac."""
        return self.route_count >= 2 and self.max_onward_mobility <= 1

    @property
    def exploration_gain(self) -> int:
        """Extra cells revealed as reachable by exploring unknown terrain."""
        return self.reachable_unexplored

    @property
    def selected_area(self) -> int:
        """Reachable area under :attr:`policy`."""
        if self.policy is ExplorationPolicy.OPTIMISTIC:
            return self.optimistic_area
        return self.known_free_area


@dataclass(frozen=True, slots=True)
class Uncertainty:
    """How much of the local survival picture depends on unknown terrain.

    Attributes:
        unexplored_exits: Immediate exits whose destination is unexplored.
        reachable_unexplored: Unexplored cells reachable under the optimistic
            traversal.
        reachable_known_free: Reachable cells with confirmed free floor.
    """

    unexplored_exits: int
    reachable_unexplored: int
    reachable_known_free: int

    @property
    def total_space(self) -> int:
        """Known-free plus reachable-unexplored cells."""
        return self.reachable_known_free + self.reachable_unexplored

    @property
    def unexplored_fraction(self) -> float:
        """Fraction of reachable space that is still unexplored."""
        if self.total_space == 0:
            return 0.0
        return self.reachable_unexplored / self.total_space

    @property
    def is_certain(self) -> bool:
        """Return ``True`` when no reachable cell is unexplored."""
        return self.reachable_unexplored == 0


@dataclass(frozen=True, slots=True)
class SurvivalAssessment:
    """Structured survival picture for one position.

    This is deliberately a bundle of descriptive indicators rather than a
    single score. Movement evaluators can consume whichever fields fit their
    own trade-offs.

    Attributes:
        position: The assessed position.
        policy: Exploration policy used for reachable-space selection.
        mobility: Immediate movement options.
        dead_end: Local exit, corridor, and constraint indicators.
        escape: Onward mobility and reachable-space analysis.
    """

    position: Coord
    policy: ExplorationPolicy
    mobility: LocalMobility
    dead_end: DeadEndAnalysis
    escape: EscapeAnalysis

    @property
    def exit_count(self) -> int:
        """Number of immediately available exits."""
        return self.dead_end.exit_count

    @property
    def known_free_area(self) -> int:
        """Reachable confirmed-free area under conservative traversal."""
        return self.escape.known_free_area

    @property
    def optimistic_area(self) -> int:
        """Reachable area when unexplored cells may be entered."""
        return self.escape.optimistic_area

    @property
    def reachable_space(self) -> int:
        """Reachable area under the selected :attr:`policy`."""
        return self.escape.selected_area

    @property
    def uncertainty(self) -> Uncertainty:
        """Unknown-terrain exposure for this assessment."""
        return Uncertainty(
            unexplored_exits=self.dead_end.unexplored_exit_count,
            reachable_unexplored=self.escape.reachable_unexplored,
            reachable_known_free=self.escape.known_free_area,
        )

    @property
    def is_dead_end(self) -> bool:
        """Return ``True`` when no exit is available."""
        return self.dead_end.is_dead_end

    @property
    def is_near_dead_end(self) -> bool:
        """Return ``True`` when exactly one exit is available."""
        return self.dead_end.is_near_dead_end

    @property
    def is_corridor(self) -> bool:
        """Return ``True`` for a straight, two-exit narrow corridor."""
        return self.dead_end.is_corridor

    @property
    def is_constrained(self) -> bool:
        """Return ``True`` for locally constrained or rapidly narrowing space."""
        return (
            self.dead_end.is_constrained
            or self.escape.has_sharp_mobility_drop
        )

    @property
    def potential_trap(self) -> bool:
        """Return ``True`` when the position risks becoming a trap.

        Trap signals are intentionally simple and policy-aware:

        * the position has no exits;
        * under a conservative policy every exit is unexplored, so no
          confirmed escape exists;
        * every available route leads to a cell with at most one onward move.
        """
        if self.dead_end.is_dead_end:
            return True
        if (
            self.policy is ExplorationPolicy.CONSERVATIVE
            and self.dead_end.has_only_unexplored_exits
        ):
            return True
        return self.escape.only_constricted_escapes


class SurvivalAnalyzer:
    """Read-only survival analysis facade over a :class:`BoardAnalyzer`.

    The analyzer reads the live board for local queries and snapshots it for
    each BFS query, matching :class:`algorithms.bfs.Pathfinder` semantics.
    Construct one ``SurvivalAnalyzer`` per decision step.

    Args:
        analyzer: Board analyzer whose board will be assessed.
        policy: Exploration policy used by :class:`EscapeAnalysis` and
            :class:`SurvivalAssessment`.
    """

    def __init__(
        self,
        analyzer: BoardAnalyzer,
        *,
        policy: ExplorationPolicy = ExplorationPolicy.CONSERVATIVE,
    ) -> None:
        self._analyzer = analyzer
        self._policy = policy

    @property
    def analyzer(self) -> BoardAnalyzer:
        """The underlying board analyzer."""
        return self._analyzer

    @property
    def board(self) -> BoardState:
        """The live board being analyzed."""
        return self._analyzer.board

    @property
    def policy(self) -> ExplorationPolicy:
        """Exploration policy used for reachable-space selection."""
        return self._policy

    def local_mobility(self, position: Coord | None = None) -> LocalMobility:
        """Return immediate movement options from ``position``.

        Args:
            position: Coordinate to inspect. Defaults to ``board.pos``.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        return self._mobility(self._resolve(position))

    def evaluate_move(
        self,
        direction: Direction,
        position: Coord | None = None,
    ) -> CandidateMobility:
        """Evaluate movement availability after one candidate move.

        The origin tile is excluded from the destination's onward mobility
        because it becomes a trail once the agent leaves it.

        Args:
            direction: Compass direction of the candidate move.
            position: Starting coordinate. Defaults to ``board.pos``.

        Returns:
            A :class:`CandidateMobility` with onward local mobility.

        Raises:
            ValueError: If ``position`` is outside the board, or ``direction``
                is not legal from ``position``.
        """
        start = self._resolve(position)
        destination = self._analyzer.board.simulate_move(
            direction, pos=start
        )
        if destination is None:
            raise ValueError(
                f"Direction {direction!r} is not a legal move from {start!r}"
            )

        return CandidateMobility(
            origin=start,
            direction=direction,
            destination=destination,
            terrain=self._analyzer.classify(destination),
            mobility=self._mobility(destination, exclude=start),
        )

    def candidate_mobilities(
        self, position: Coord | None = None
    ) -> tuple[CandidateMobility, ...]:
        """Evaluate every legal candidate move from ``position``.

        Args:
            position: Starting coordinate. Defaults to ``board.pos``.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        start = self._resolve(position)
        return tuple(
            self.evaluate_move(move.direction, start)
            for move in self._analyzer.legal_moves(start)
        )

    def dead_end(self, position: Coord | None = None) -> DeadEndAnalysis:
        """Return local dead-end, corridor, and constraint indicators.

        Args:
            position: Coordinate to inspect. Defaults to ``board.pos``.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        start = self._resolve(position)
        mobility = self._mobility(start)
        known_free = set(mobility.known_free_destinations)
        unexplored = set(mobility.unexplored_destinations)
        known_free_exits = tuple(
            move for move in mobility.legal_moves
            if move.destination in known_free
        )
        unexplored_exits = tuple(
            move for move in mobility.legal_moves
            if move.destination in unexplored
        )
        return DeadEndAnalysis(
            position=start,
            exits=mobility.legal_moves,
            known_free_exits=known_free_exits,
            unexplored_exits=unexplored_exits,
        )

    def escape(self, position: Coord | None = None) -> EscapeAnalysis:
        """Return escape routes and reachable-area measurements.

        Both a conservative and an optimistic BFS traversal are computed so
        callers can compare confirmed space with possible space. The selected
        :attr:`policy` only affects :attr:`EscapeAnalysis.selected_area`.

        Args:
            position: Coordinate to inspect. Defaults to ``board.pos``.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        start = self._resolve(position)
        conservative = Pathfinder(
            self._analyzer, allow_unexplored=False
        ).reachable_from(start)
        optimistic = Pathfinder(
            self._analyzer, allow_unexplored=True
        ).reachable_from(start)

        return EscapeAnalysis(
            position=start,
            policy=self._policy,
            known_free_area=len(conservative.known_free),
            optimistic_area=len(optimistic.reachable),
            reachable_unexplored=len(optimistic.unexplored),
            routes=self.candidate_mobilities(start),
        )

    def analyze(
        self, position: Coord | None = None
    ) -> SurvivalAssessment:
        """Build a complete :class:`SurvivalAssessment` for ``position``.

        Args:
            position: Coordinate to assess. Defaults to ``board.pos``.

        Raises:
            ValueError: If ``position`` is outside the board.
        """
        start = self._resolve(position)
        return SurvivalAssessment(
            position=start,
            policy=self._policy,
            mobility=self._mobility(start),
            dead_end=self.dead_end(start),
            escape=self.escape(start),
        )

    def _resolve(self, position: Coord | None) -> Coord:
        """Return ``position`` (or ``board.pos``) after validating bounds."""
        start = self.board.pos if position is None else position
        row, col = start
        if not self._analyzer.in_bounds((row, col)):
            raise ValueError(
                f"Coordinate {start!r} is outside the "
                f"{self.board.size}x{self.board.size} board"
            )
        return (row, col)

    def _mobility(
        self,
        position: Coord,
        *,
        exclude: Coord | None = None,
    ) -> LocalMobility:
        """Build a :class:`LocalMobility`, optionally excluding one tile."""
        analyzer = self._analyzer
        legal_moves = tuple(
            move
            for move in analyzer.legal_moves(position)
            if move.destination != exclude
        )
        known_free_destinations: list[Coord] = []
        unexplored_destinations: list[Coord] = []
        for move in legal_moves:
            destination = move.destination
            terrain = analyzer.classify(destination)
            if terrain is CellClass.KNOWN_FREE:
                known_free_destinations.append(destination)
            elif terrain is CellClass.UNEXPLORED:
                unexplored_destinations.append(destination)

        blocked_neighbors = tuple(
            neighbor
            for neighbor in analyzer.neighbors(position)
            if analyzer.classify(neighbor)
            in (CellClass.OBSTACLE, CellClass.TRAIL, CellClass.OPPONENT)
        )

        return LocalMobility(
            position=position,
            legal_moves=legal_moves,
            known_free_destinations=tuple(known_free_destinations),
            unexplored_destinations=tuple(unexplored_destinations),
            blocked_neighbors=blocked_neighbors,
            trail_excluded=exclude,
        )
