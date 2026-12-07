"""Shared, transport-agnostic contracts for move evaluation and decisions.

This module is the stable boundary between the existing analysis layers and the
future movement evaluator / decision engine. It deliberately contains no search,
no movement selection, no scoring weights, and no game actions. Every type is a
plain immutable value that can be constructed by an evaluator and consumed by a
decision engine without importing the WebSocket runner or the mutable client
protocol objects.

Layering
--------
:class:`CandidateMove`
    A single legal movement option: direction, origin, destination, destination
    terrain, and whether it commits the agent to unexplored territory.

:class:`EvaluationMeasurements`
    Raw, optional measurements for one candidate (mobility, reachable territory,
    escape options, dead-end/trap indicators, opponent proximity/uncertainty,
    and exploration value). These are facts, never weighted.

:class:`ScoreBreakdown`
    Independently supplied score components. This module never computes or
    weights them; it only gives them a shared, validated shape.

:class:`EvaluationResult`
    A candidate plus its measurements, component scores, final score, and risk
    indicators.

:class:`DecisionAction`
    A transport-independent description of the chosen action. The decision
    engine converts this to ``client.move`` / ``client.place_bomb`` at the
    boundary; this module never constructs a wire payload.

:class:`DecisionResult`
    The selected action, the selected candidate evaluation when applicable, the
    ranked alternatives, and optional reasoning metadata.

:class:`ExplorationPolicy`
    The single canonical exploration policy proposed to replace the two legacy
    definitions in :mod:`algorithms.territory` and :mod:`strategy.survival`.
    Those modules are intentionally left untouched; use
    :func:`normalize_exploration_policy` to bridge them during migration.

Client coupling
---------------
Only the shared movement vocabulary (``Coord``, ``Direction``, ``DIR_DELTAS``)
and the bomb-countdown constant are imported from :mod:`client`. No mutable
state, action constructor, runner, or wire type is imported.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from client import BOMB_COUNTDOWNS, DIR_DELTAS, Coord, Direction
from core.board_analysis import CellClass

__all__ = [
    "CandidateMove",
    "DecisionAction",
    "DecisionKind",
    "DecisionResult",
    "EvaluationMeasurements",
    "EvaluationResult",
    "ExplorationPolicy",
    "RiskIndicator",
    "ScoreBreakdown",
    "normalize_exploration_policy",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _as_coord(value: object, label: str) -> tuple[int, int]:
    """Return ``value`` as a non-negative ``(row, col)`` tuple."""
    try:
        row, col = value  # type: ignore[misc]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} must be a (row, col) pair, got {value!r}"
        ) from exc
    if (
        isinstance(row, bool)
        or isinstance(col, bool)
        or not isinstance(row, int)
        or not isinstance(col, int)
    ):
        raise ValueError(
            f"{label} must contain integer row and column, got {value!r}"
        )
    if row < 0 or col < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return (row, col)


def _require_finite_number(value: object, label: str) -> float:
    """Return ``value`` as a finite float, rejecting booleans and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _require_optional_non_negative_int(value: object, label: str) -> None:
    """Validate an optional non-negative integer measurement."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int or None, got {value!r}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")


def _require_optional_bool(value: object, label: str) -> None:
    """Validate an optional boolean measurement."""
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool or None, got {value!r}")


def _freeze_mapping(instance: object, name: str, value: object) -> None:
    """Validate a string-keyed mapping and store a read-only copy on ``instance``."""
    if value is None or not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {value!r}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings, got {key!r}")
    object.__setattr__(instance, name, MappingProxyType(dict(value)))


# ---------------------------------------------------------------------------
# Shared exploration policy
# ---------------------------------------------------------------------------

class ExplorationPolicy(str, Enum):
    """How unexplored cells are treated during a traversal.

    This is the proposed canonical definition. It intentionally duplicates the
    two legacy enums only until they can be migrated:

    * :class:`algorithms.territory.ExplorationPolicy` uses lowercase values
      (``"conservative"`` / ``"optimistic"``).
    * :class:`strategy.survival.ExplorationPolicy` uses uppercase values
      (``"CONSERVATIVE"`` / ``"OPTIMISTIC"``).

    Both expose the same ``allow_unexplored`` behaviour. Canonical values use
    uppercase to match the other enums in the codebase
    (:class:`~core.board_analysis.CellClass`, ``DeadEndKind``, ``Visibility``).
    Use :func:`normalize_exploration_policy` to translate either legacy enum or
    a case-insensitive string into this type.
    """

    CONSERVATIVE = "CONSERVATIVE"
    OPTIMISTIC = "OPTIMISTIC"

    @property
    def allow_unexplored(self) -> bool:
        """Whether this policy lets a traversal enter ``UNEXPLORED`` cells."""
        return self is ExplorationPolicy.OPTIMISTIC

    @classmethod
    def coerce(cls, value: object) -> "ExplorationPolicy":
        """Alias for :func:`normalize_exploration_policy`."""
        return normalize_exploration_policy(value)


_POLICY_BY_NAME: dict[str, ExplorationPolicy] = {
    policy.name: policy for policy in ExplorationPolicy
}


def normalize_exploration_policy(value: object) -> ExplorationPolicy:
    """Translate a canonical, legacy, or string policy into the canonical enum.

    Accepted inputs:

    * a canonical :class:`ExplorationPolicy`;
    * the legacy territory or survival enum (matched by member ``name``);
    * any string whose stripped, case-insensitive value matches
      ``"conservative"`` or ``"optimistic"``.

    Raises:
        ValueError: If ``value`` does not identify a known policy.
    """
    if isinstance(value, ExplorationPolicy):
        return value

    name = getattr(value, "name", None)
    if isinstance(name, str):
        canonical = _POLICY_BY_NAME.get(name.upper())
        if canonical is not None:
            return canonical

    if isinstance(value, str):
        canonical = _POLICY_BY_NAME.get(value.strip().upper())
        if canonical is not None:
            return canonical

    raise ValueError(
        f"Unknown exploration policy {value!r}; expected CONSERVATIVE or "
        f"OPTIMISTIC"
    )


# ---------------------------------------------------------------------------
# Candidate movement
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CandidateMove:
    """A single legal movement option under evaluation.

    Attributes:
        direction: Compass direction of the move.
        origin: Position the agent currently occupies.
        destination: In-bounds coordinate reached after the move.
        terrain: Classification of ``destination`` from remembered board
            knowledge; normally ``KNOWN_FREE`` or ``UNEXPLORED``.

    Invariants:
        ``destination`` must equal ``origin`` shifted by ``DIR_DELTAS`` for the
        given direction. Coordinates are stored as immutable tuples.
    """

    direction: Direction
    origin: Coord
    destination: Coord
    terrain: CellClass

    def __post_init__(self) -> None:
        if (
            not isinstance(self.direction, str)
            or self.direction not in DIR_DELTAS
        ):
            raise ValueError(
                f"Invalid move direction {self.direction!r}; expected one of "
                f"{tuple(DIR_DELTAS)}"
            )

        origin = _as_coord(self.origin, "origin")
        destination = _as_coord(self.destination, "destination")
        delta_row, delta_col = DIR_DELTAS[self.direction]
        expected = (
            origin[0] + delta_row,
            origin[1] + delta_col,
        )
        if destination != expected:
            raise ValueError(
                f"Destination {destination!r} does not match direction "
                f"{self.direction!r} from origin {origin!r}; expected {expected!r}"
            )
        if not isinstance(self.terrain, CellClass):
            raise ValueError(
                f"terrain must be a CellClass, got {self.terrain!r}"
            )

        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "destination", destination)

    @property
    def is_known_free(self) -> bool:
        """``True`` when the destination is remembered as free floor."""
        return self.terrain is CellClass.KNOWN_FREE

    @property
    def is_unexplored(self) -> bool:
        """``True`` when the destination terrain is unknown."""
        return self.terrain is CellClass.UNEXPLORED

    @property
    def explores_unexplored(self) -> bool:
        """``True`` when taking this move relies on unexplored territory."""
        return self.is_unexplored


# ---------------------------------------------------------------------------
# Raw evaluation measurements
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class EvaluationMeasurements:
    """Raw measurements for one candidate move.

    All measurements describe the position *after* taking the candidate move.
    Every field is optional so an evaluator can report partial information
    without inventing values. This type never combines or weights fields; scores
    belong in :class:`ScoreBreakdown` and :class:`EvaluationResult`.

    Attributes:
        immediate_mobility: Number of legal onward moves from the destination.
        reachable_territory: Reachable-cell count under the evaluator's chosen
            exploration policy.
        escape_options: Number of distinct escape routes from the destination.
        dead_end: Whether the destination is a dead end, or ``None`` if unknown.
        trap_risk: Whether the destination is at risk of becoming a trap, or
            ``None`` if unknown.
        opponent_distance: Distance to the opponent in the evaluator's metric,
            or ``None`` when the opponent position is unknown.
        opponent_uncertainty: Whether opponent knowledge is uncertain, or
            ``None`` if not assessed.
        exploration_value: Raw, caller-supplied exploration measurement, or
            ``None`` when not evaluated.
    """

    immediate_mobility: int | None = None
    reachable_territory: int | None = None
    escape_options: int | None = None
    dead_end: bool | None = None
    trap_risk: bool | None = None
    opponent_distance: int | None = None
    opponent_uncertainty: bool | None = None
    exploration_value: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "immediate_mobility",
            "reachable_territory",
            "escape_options",
            "opponent_distance",
        ):
            _require_optional_non_negative_int(getattr(self, name), name)

        for name in ("dead_end", "trap_risk", "opponent_uncertainty"):
            _require_optional_bool(getattr(self, name), name)

        if self.exploration_value is not None:
            value = _require_finite_number(
                self.exploration_value, "exploration_value"
            )
            if value < 0:
                raise ValueError(
                    f"exploration_value must be non-negative, got "
                    f"{self.exploration_value!r}"
                )
            object.__setattr__(self, "exploration_value", value)

    @property
    def has_mobility_measurement(self) -> bool:
        """``True`` when immediate mobility was measured."""
        return self.immediate_mobility is not None

    @property
    def is_dead_end(self) -> bool:
        """``True`` only when a dead end was explicitly measured."""
        return self.dead_end is True

    @property
    def has_trap_risk(self) -> bool:
        """``True`` only when trap risk was explicitly measured as positive."""
        return self.trap_risk is True

    @property
    def opponent_known(self) -> bool:
        """``True`` when an opponent distance is available."""
        return self.opponent_distance is not None

    @property
    def opponent_is_uncertain(self) -> bool:
        """``True`` only when uncertainty was explicitly measured as positive."""
        return self.opponent_uncertainty is True


# ---------------------------------------------------------------------------
# Derived score components
# ---------------------------------------------------------------------------

_COMPONENT_NAMES: tuple[str, ...] = (
    "mobility",
    "territory",
    "escape",
    "risk",
    "opponent",
    "exploration",
)


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    """Optional per-component scores supplied by a caller.

    Field names mirror the measurement categories but carry no built-in weights
    or thresholds. A component may be negative (for example a risk penalty) or
    ``None`` when it was not computed.
    """

    mobility: float | None = None
    territory: float | None = None
    escape: float | None = None
    risk: float | None = None
    opponent: float | None = None
    exploration: float | None = None

    def __post_init__(self) -> None:
        for name in _COMPONENT_NAMES:
            value = getattr(self, name)
            if value is None:
                continue
            object.__setattr__(
                self, name, _require_finite_number(value, name)
            )

    @property
    def components(self) -> Mapping[str, float]:
        """Read-only mapping of every non-``None`` component."""
        return MappingProxyType(
            {
                name: getattr(self, name)
                for name in _COMPONENT_NAMES
                if getattr(self, name) is not None
            }
        )

    @property
    def is_empty(self) -> bool:
        """``True`` when no component was supplied."""
        return all(getattr(self, name) is None for name in _COMPONENT_NAMES)


# ---------------------------------------------------------------------------
# Risk indicators and evaluation result
# ---------------------------------------------------------------------------

class RiskIndicator(str, Enum):
    """Canonical warning flags an evaluator may attach to a candidate."""

    DEAD_END = "DEAD_END"
    TRAP_RISK = "TRAP_RISK"
    LOW_MOBILITY = "LOW_MOBILITY"
    OPPONENT_NEARBY = "OPPONENT_NEARBY"
    OPPONENT_UNCERTAIN = "OPPONENT_UNCERTAIN"
    UNEXPLORED_COMMITMENT = "UNEXPLORED_COMMITMENT"
    BOMB_DANGER = "BOMB_DANGER"


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete evaluation of one candidate move.

    Attributes:
        candidate: The move being evaluated.
        measurements: Raw measurements for the move.
        scores: Caller-supplied, unweighted component scores.
        final_score: Caller-supplied combined score. This module never computes
            it and applies no weights.
        risk_flags: Canonical risk indicators.
        warnings: Free-form, human-readable warning messages.
        metadata: Optional structured reasoning; stored read-only.
    """

    candidate: CandidateMove
    measurements: EvaluationMeasurements
    scores: ScoreBreakdown
    final_score: float
    risk_flags: frozenset[RiskIndicator] = frozenset()
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, CandidateMove):
            raise ValueError(
                f"candidate must be a CandidateMove, got {self.candidate!r}"
            )
        if not isinstance(self.measurements, EvaluationMeasurements):
            raise ValueError(
                "measurements must be an EvaluationMeasurements, got "
                f"{self.measurements!r}"
            )
        if not isinstance(self.scores, ScoreBreakdown):
            raise ValueError(
                f"scores must be a ScoreBreakdown, got {self.scores!r}"
            )

        object.__setattr__(
            self,
            "final_score",
            _require_finite_number(self.final_score, "final_score"),
        )

        flags: object = self.risk_flags
        if isinstance(flags, RiskIndicator):
            flags = frozenset({flags})
        elif not isinstance(flags, frozenset):
            try:
                flags = frozenset(flags)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError(
                    f"risk_flags must be an iterable of RiskIndicator, got "
                    f"{self.risk_flags!r}"
                ) from exc
        for flag in flags:
            if not isinstance(flag, RiskIndicator):
                raise ValueError(
                    f"risk_flags must contain RiskIndicator values, got "
                    f"{flag!r}"
                )
        object.__setattr__(self, "risk_flags", flags)

        warnings = self.warnings
        if isinstance(warnings, str):
            warnings = (warnings,)
        else:
            warnings = tuple(warnings)
        for warning in warnings:
            if not isinstance(warning, str):
                raise ValueError(
                    f"warnings must contain strings, got {warning!r}"
                )
        object.__setattr__(self, "warnings", warnings)

        _freeze_mapping(self, "metadata", self.metadata)

    @property
    def has_risks(self) -> bool:
        """``True`` when any risk flag or warning is attached."""
        return bool(self.risk_flags) or bool(self.warnings)


# ---------------------------------------------------------------------------
# Decision contracts
# ---------------------------------------------------------------------------

class DecisionKind(str, Enum):
    """Kind of action selected by the decision engine."""

    MOVE = "MOVE"
    BOMB = "BOMB"


@dataclass(frozen=True, slots=True)
class DecisionAction:
    """Transport-independent description of the chosen action.

    The decision engine maps this to ``client.move`` or ``client.place_bomb``.
    This type never produces a wire payload.

    Attributes:
        kind: Whether the action is a move or a bomb placement.
        direction: Movement direction for :attr:`DecisionKind.MOVE`.
        countdown: Bomb fuse (``2..5``) for :attr:`DecisionKind.BOMB`.
    """

    kind: DecisionKind
    direction: Direction | None = None
    countdown: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DecisionKind):
            raise ValueError(
                f"kind must be a DecisionKind, got {self.kind!r}"
            )

        if self.kind is DecisionKind.MOVE:
            if (
                not isinstance(self.direction, str)
                or self.direction not in DIR_DELTAS
            ):
                raise ValueError(
                    f"A MOVE action requires a valid direction, got "
                    f"{self.direction!r}"
                )
            if self.countdown is not None:
                raise ValueError(
                    f"A MOVE action cannot carry a countdown, got "
                    f"{self.countdown!r}"
                )
        else:
            if self.direction is not None:
                raise ValueError(
                    f"A BOMB action cannot carry a direction, got "
                    f"{self.direction!r}"
                )
            if self.countdown not in BOMB_COUNTDOWNS:
                raise ValueError(
                    f"A BOMB action requires a countdown in "
                    f"{BOMB_COUNTDOWNS}, got {self.countdown!r}"
                )

    @property
    def is_move(self) -> bool:
        """``True`` for a movement action."""
        return self.kind is DecisionKind.MOVE

    @property
    def is_bomb(self) -> bool:
        """``True`` for a bomb-placement action."""
        return self.kind is DecisionKind.BOMB


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Outcome of one decision step.

    Attributes:
        selected_action: The action the engine chose.
        ranked_candidates: All evaluated candidates in the engine's preference
            order (most preferred first). The engine owns tie-breaking; this
            module never re-sorts.
        selected_candidate: Evaluation backing ``selected_action`` when the
            action is a move, or ``None`` when no candidate applies. For a
            :attr:`DecisionKind.MOVE` action it must be present and structurally
            equal to ``ranked_candidates[0]``.
        reasoning: Optional human-readable explanation.
        metadata: Optional structured decision metadata; stored read-only.
    """

    selected_action: DecisionAction
    ranked_candidates: tuple[EvaluationResult, ...] = ()
    selected_candidate: EvaluationResult | None = None
    reasoning: str | None = None
    metadata: Mapping[str, Any] = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.selected_action, DecisionAction):
            raise ValueError(
                "selected_action must be a DecisionAction, got "
                f"{self.selected_action!r}"
            )

        ranked = self.ranked_candidates
        if isinstance(ranked, EvaluationResult):
            ranked = (ranked,)
        else:
            ranked = tuple(ranked)
        for candidate in ranked:
            if not isinstance(candidate, EvaluationResult):
                raise ValueError(
                    "ranked_candidates must contain EvaluationResult values, "
                    f"got {candidate!r}"
                )
        object.__setattr__(self, "ranked_candidates", ranked)

        if (
            self.selected_candidate is not None
            and not isinstance(self.selected_candidate, EvaluationResult)
        ):
            raise ValueError(
                "selected_candidate must be an EvaluationResult or None, got "
                f"{self.selected_candidate!r}"
            )

        if self.selected_action.kind is DecisionKind.MOVE:
            if self.selected_candidate is None:
                raise ValueError(
                    "A MOVE decision requires a selected candidate evaluation"
                )
            if not ranked:
                raise ValueError(
                    "A MOVE decision requires at least one ranked candidate"
                )
            if self.selected_candidate != ranked[0]:
                raise ValueError(
                    "A MOVE decision requires selected_candidate to equal "
                    "ranked_candidates[0]"
                )
            selected_direction = self.selected_candidate.candidate.direction
            if selected_direction != self.selected_action.direction:
                raise ValueError(
                    "Selected candidate direction "
                    f"{selected_direction!r} does not match action direction "
                    f"{self.selected_action.direction!r}"
                )

        if self.reasoning is not None and not isinstance(self.reasoning, str):
            raise ValueError(
                f"reasoning must be a string or None, got {self.reasoning!r}"
            )

        _freeze_mapping(self, "metadata", self.metadata)

    @property
    def selected_move(self) -> CandidateMove | None:
        """The selected :class:`CandidateMove` when a candidate applies."""
        if self.selected_candidate is None:
            return None
        return self.selected_candidate.candidate

    @property
    def ranked_scores(self) -> tuple[float, ...]:
        """Final scores of ranked candidates, in ranked order."""
        return tuple(result.final_score for result in self.ranked_candidates)
