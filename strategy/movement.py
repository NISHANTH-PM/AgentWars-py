"""Movement candidate evaluation for AgentWars: Isolation Arena.

This module evaluates every legal movement candidate and returns a comparable
:class:`~core.decision_types.EvaluationResult` for each one. It never chooses a
final action; selection belongs to a separate decision engine.

Design summary
--------------
* Candidate generation is delegated to
  :meth:`core.board_analysis.BoardAnalyzer.legal_moves`, so the movement rules
  keep a single source of truth.
* Survival, territory, and opponent facts are gathered from the existing
  analysis modules rather than re-derived here.
* The origin tile is treated as a future trail while analysing the resulting
  position. Every candidate is evaluated against a snapshot of the board with
  its origin added to ``trails``.
* Raw measurements and weighted component scores are kept separate, following
  the shared contracts in :mod:`core.decision_types`.
* The evaluator is stateless and reusable. A fresh board snapshot is taken on
  every :meth:`MovementEvaluator.evaluate_all` call.

Scoring policy
--------------
Component scores are normalized so that large raw counts cannot dominate a
weighted sum. Unless noted otherwise a component lives in ``[0, 1]``:

==========  ===========================================================
Component   Normalization
==========  ===========================================================
mobility    ``immediate_mobility / max_mobility``
territory   ``conservative_reachable_area / (size * size)``
escape      ``escape_route_count / max_escape_options``
risk        penalty in ``[-1, 0]`` from dead ends, trap risk, low mobility
opponent    penalty in ``[-1, 0]`` from Chebyshev distance to a *visible*
            opponent; ``None`` when no exact distance is available
exploration ``(unexplored_bonus + new_space_bonus) / saturation``, capped
            at ``1``; damped when a safe known-free alternative exists
==========  ===========================================================

The final score is ``sum(weight * component)`` over the components that were
actually measured. A component that was not measured is stored as ``None`` and
contributes nothing; it is never silently replaced by zero. Higher scores are
preferred. Dead ends are floored below a configurable catastrophic penalty, so
no positive component (including exploration) can lift them back up.

Opponent distance metric
------------------------
Distance is Chebyshev distance (``max(|dr|, |dc|)``), which matches the
eight-direction king-move graph. A stale last-seen position is *not* used as a
confirmed current position: when the opponent is stale the distance measurement
is ``None`` and ``opponent_uncertainty`` is ``True``. When the opponent has
never been observed both fields are ``None``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

from algorithms.territory import TerritoryAnalyzer, TerritoryEvaluation
from client import DIR_DELTAS, BoardState, Coord, Direction
from core.board_analysis import BoardAnalyzer
from core.decision_types import (
    CandidateMove,
    EvaluationMeasurements,
    EvaluationResult,
    ExplorationPolicy,
    RiskIndicator,
    ScoreBreakdown,
    normalize_exploration_policy,
)
from strategy.opponent import (
    OpponentEstimate,
    OpponentModel,
    OpponentSnapshot,
    Visibility,
)
from strategy.survival import ExplorationPolicy as SurvivalPolicy
from strategy.survival import SurvivalAnalyzer

__all__ = ["MovementEvaluator", "ScoringWeights", "bomb_danger_at"]

_COMPONENT_NAMES: tuple[str, ...] = (
    "mobility",
    "territory",
    "escape",
    "risk",
    "opponent",
    "exploration",
)


def _require_finite_number(value: object, label: str) -> float:
    """Return ``value`` as a finite float, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _require_non_negative_number(value: object, label: str) -> float:
    """Return ``value`` as a finite, non-negative float."""
    number = _require_finite_number(value, label)
    if number < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return number


def _require_unit_interval_number(value: object, label: str) -> float:
    """Return ``value`` as a finite float in the inclusive ``[0, 1]`` range."""
    number = _require_non_negative_number(value, label)
    if number > 1.0:
        raise ValueError(
            f"{label} must be within [0.0, 1.0], got {value!r}"
        )
    return number


def _require_non_negative_int(value: object, label: str) -> int:
    """Return ``value`` as a non-negative int, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return value


def _chebyshev_distance(first: Coord, second: Coord) -> int:
    """Return the eight-direction (king-move) distance between two cells."""
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


def bomb_danger_at(board: BoardState, destination: Coord) -> bool:
    """Return ``True`` when a move to ``destination`` is caught by the blast.

    An active placed bomb (``board.placed``) detonates in a 3x3 blast centred
    on its tile when its countdown reaches ``0``. Obstacles do not stop the
    blast, so the blast zone is purely geometric.

    A destination is only lethal when the agent cannot step out of the blast
    before detonation: leaving the 3x3 zone takes at most two king moves (two
    from the centre cell, one from any edge cell). The whole blast radius is
    therefore *not* treated as permanently blocked; once the countdown leaves
    enough time to escape, the destination is safe again.

    When the countdown is unknown (``cd is None``) the bomb is treated
    conservatively as one turn from detonation.
    """
    placed = board.placed
    if placed is None:
        return False
    row, col = placed.pos
    delta_row = abs(destination[0] - row)
    delta_col = abs(destination[1] - col)
    if delta_row > 1 or delta_col > 1:
        return False
    geo_escape = 2 - max(delta_row, delta_col)
    remaining = 1 if placed.cd is None else max(0, int(placed.cd))
    return remaining <= geo_escape


def _snapshot_board(
    board: BoardState,
    *,
    extra_trails: tuple[Coord, ...] = (),
) -> BoardState:
    """Copy a board so analysis never mutates the caller's memory."""
    if not isinstance(board, BoardState):
        raise ValueError(f"board must be a BoardState, got {board!r}")
    snapshot = BoardState(
        size=board.size,
        you=board.you,
        pos=board.pos,
        opp=board.opp,
        opp_last_seen=board.opp_last_seen,
        obstacles=set(board.obstacles),
        trails=set(board.trails),
        visited_vision=set(board.visited_vision),
        pickup=board.pickup,
        has_bomb=board.has_bomb,
        placed=board.placed,
        turn=board.turn,
        strikes=board.strikes,
    )
    snapshot.trails.update(extra_trails)
    return snapshot


@dataclass(frozen=True, slots=True)
class ScoringWeights:
    """Configurable weights for :class:`MovementEvaluator` components.

    Component scales are described in the module docstring. Mobility,
    territory, escape, and exploration components are non-negative rewards;
    risk and opponent components are non-positive penalties. Every weight must
    be finite and non-negative. The default values are deliberately transparent
    starting points for later benchmark tuning, not tuned constants.
    """

    mobility: float = 1.0
    territory: float = 0.6
    escape: float = 0.8
    risk: float = 1.5
    opponent: float = 0.5
    exploration: float = 0.4

    def __post_init__(self) -> None:
        for field_info in fields(self):
            name = field_info.name
            object.__setattr__(
                self,
                name,
                _require_non_negative_number(getattr(self, name), name),
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> "ScoringWeights":
        """Build weights from a partial mapping, keeping unspecified defaults.

        Raises:
            ValueError: If ``values`` is not a mapping, contains unknown keys,
                or contains invalid weights.
        """
        if not isinstance(values, Mapping):
            raise ValueError(f"weights must be a mapping, got {values!r}")
        allowed = {field_info.name for field_info in fields(cls)}
        unknown = {key for key in values if key not in allowed}
        if unknown:
            raise ValueError(
                f"Unknown scoring weight(s): {sorted(unknown)!r}; expected "
                f"a subset of {tuple(_COMPONENT_NAMES)}"
            )
        defaults = cls()
        merged = {
            field_info.name: getattr(defaults, field_info.name)
            for field_info in fields(cls)
        }
        merged.update(values)
        return cls(**merged)


@dataclass(frozen=True, slots=True)
class _CandidateFacts:
    """Intermediate, unweighted facts collected for one candidate."""

    candidate: CandidateMove
    measurements: EvaluationMeasurements
    territory: TerritoryEvaluation
    board_size: int
    opponent_visibility: Visibility | None
    opponent_anchor: Coord | None
    opponent_turns_since_seen: int | None
    bomb_danger: bool = False
    bomb_position: Coord | None = None
    bomb_turns_until: int | None = None
    opponent_territory: int | None = None


class MovementEvaluator:
    """Evaluate every legal movement candidate and return comparable results.

    Lifecycle:
        The evaluator itself is stateless apart from its configuration, so it
        can safely be reused across turns. An attached
        :class:`~strategy.opponent.OpponentModel` is stateful: it retains its
        observation history and must be the same instance across turns to keep
        that history. Keeping both the evaluator and the opponent model alive
        for the whole match is recommended.

        On each call the evaluator takes a private snapshot of the board; the
        caller's ``BoardState`` is never mutated. Passing the same board and
        opponent snapshot produces identical results.

    Opponent observations are supplied per call as an
    :class:`~strategy.opponent.OpponentSnapshot` or
    :class:`~strategy.opponent.OpponentEstimate`. When neither is supplied but
    an :class:`~strategy.opponent.OpponentModel` was given to the constructor,
    the evaluator observes the board snapshot once per call. Pass neither for
    an unknown opponent.

    Args:
        weights: Component weights or a partial mapping of weight overrides.
        opponent_model: Optional stateful model observed once per call when no
            explicit opponent snapshot/estimate is supplied.
        policy: Exploration policy used for survival reachable-space
            selection and trap classification. Canonical, legacy, and string
            policy values are accepted.
        max_mobility: Upper bound used to normalize immediate mobility.
        max_escape_options: Upper bound used to normalize escape-route count.
        low_mobility_threshold: Mobility at or below which a move is flagged
            and penalized as low mobility.
        opponent_nearby_distance: Chebyshev distance at or below which a
            visible opponent raises ``OPPONENT_NEARBY``.
        safe_mobility_threshold: Onward mobility required for a known-free
            move to count as a safe alternative when damping exploration.
        exploration_saturation: Raw exploration value that maps to a full
            exploration component.
        exploration_safe_alternative_discount: Multiplier in ``[0.0, 1.0]``
            applied to an unexplored move's exploration component when a safe
            known-free alternative exists.
        catastrophic_penalty: Extra penalty applied to a dead-end destination.
            Zero is supported: dead ends are still floored at a non-positive
            score, so positive components cannot lift them.
        severe_trap_penalty: Extra penalty applied to a severe trap that is
            not already a dead end.
    """

    def __init__(
        self,
        weights: ScoringWeights | Mapping[str, float] | None = None,
        *,
        opponent_model: OpponentModel | None = None,
        policy: object = ExplorationPolicy.CONSERVATIVE,
        max_mobility: int = 8,
        max_escape_options: int = 8,
        low_mobility_threshold: int = 1,
        opponent_nearby_distance: int = 2,
        safe_mobility_threshold: int = 2,
        exploration_saturation: float = 2.0,
        exploration_safe_alternative_discount: float = 0.5,
        catastrophic_penalty: float = 100.0,
        severe_trap_penalty: float = 50.0,
        bomb_lethal_penalty: float = 90.0,
    ) -> None:
        if weights is None:
            self.weights = ScoringWeights()
        elif isinstance(weights, ScoringWeights):
            self.weights = weights
        elif isinstance(weights, Mapping):
            self.weights = ScoringWeights.from_mapping(weights)
        else:
            raise ValueError(
                "weights must be ScoringWeights, a mapping, or None, got "
                f"{weights!r}"
            )

        if opponent_model is not None and not isinstance(
            opponent_model, OpponentModel
        ):
            raise ValueError(
                "opponent_model must be an OpponentModel or None, got "
                f"{opponent_model!r}"
            )
        self._opponent_model = opponent_model

        self.policy = normalize_exploration_policy(policy)
        self._survival_policy = SurvivalPolicy[self.policy.name]

        self.max_mobility = max(1, _require_non_negative_int(
            max_mobility, "max_mobility"
        ))
        self.max_escape_options = max(1, _require_non_negative_int(
            max_escape_options, "max_escape_options"
        ))
        self.low_mobility_threshold = _require_non_negative_int(
            low_mobility_threshold, "low_mobility_threshold"
        )
        self.opponent_nearby_distance = _require_non_negative_int(
            opponent_nearby_distance, "opponent_nearby_distance"
        )
        self.safe_mobility_threshold = _require_non_negative_int(
            safe_mobility_threshold, "safe_mobility_threshold"
        )
        saturation = _require_non_negative_number(
            exploration_saturation, "exploration_saturation"
        )
        if saturation == 0:
            raise ValueError("exploration_saturation must be greater than zero")
        self.exploration_saturation = saturation
        self.exploration_safe_alternative_discount = (
            _require_unit_interval_number(
                exploration_safe_alternative_discount,
                "exploration_safe_alternative_discount",
            )
        )
        self.catastrophic_penalty = _require_non_negative_number(
            catastrophic_penalty, "catastrophic_penalty"
        )
        self.severe_trap_penalty = _require_non_negative_number(
            severe_trap_penalty, "severe_trap_penalty"
        )
        self.bomb_lethal_penalty = _require_non_negative_number(
            bomb_lethal_penalty, "bomb_lethal_penalty"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_all(
        self,
        board: BoardState,
        *,
        opponent: OpponentSnapshot | OpponentEstimate | None = None,
    ) -> tuple[EvaluationResult, ...]:
        """Evaluate every legal movement candidate from ``board.pos``.

        Results preserve :meth:`BoardAnalyzer.legal_moves` order, which is the
        canonical :data:`client.DIRECTIONS` order. An empty tuple is returned
        when no legal move exists.

        Args:
            board: Current board memory. It is snapshotted, not mutated.
            opponent: Optional observation of the opponent.

        Returns:
            One :class:`~core.decision_types.EvaluationResult` per legal move,
            in deterministic legal-move order.
        """
        snapshot = _snapshot_board(board)
        analyzer = BoardAnalyzer(snapshot)
        legal_moves = analyzer.legal_moves()
        if not legal_moves:
            return ()

        opponent_snapshot = self._coerce_opponent(opponent)
        if opponent_snapshot is None and self._opponent_model is not None:
            opponent_snapshot = self._opponent_model.observe(snapshot)
        opponent_territory = self._opponent_territory(
            analyzer, opponent_snapshot
        )
        facts: list[_CandidateFacts] = []
        for move in legal_moves:
            future_board = _snapshot_board(
                snapshot, extra_trails=(snapshot.pos,)
            )
            future_analyzer = BoardAnalyzer(future_board)
            assessment = SurvivalAnalyzer(
                future_analyzer, policy=self._survival_policy
            ).analyze(move.destination)
            territory = TerritoryAnalyzer(future_analyzer).evaluate_bounds(
                move.destination
            )
            candidate = CandidateMove(
                direction=move.direction,
                origin=snapshot.pos,
                destination=move.destination,
                terrain=analyzer.classify(move.destination),
            )
            (
                opponent_distance,
                opponent_uncertainty,
                opponent_visibility,
                opponent_anchor,
                turns_since_seen,
            ) = self._opponent_reading(
                opponent_snapshot, move.destination
            )
            measurements = EvaluationMeasurements(
                immediate_mobility=assessment.mobility.move_count,
                reachable_territory=territory.lower_bound_area,
                escape_options=assessment.escape.route_count,
                dead_end=assessment.is_dead_end,
                trap_risk=assessment.potential_trap,
                opponent_distance=opponent_distance,
                opponent_uncertainty=opponent_uncertainty,
                exploration_value=self._exploration_value(
                    candidate, territory, snapshot.size
                ),
            )
            facts.append(
                _CandidateFacts(
                    candidate=candidate,
                    measurements=measurements,
                    territory=territory,
                    board_size=snapshot.size,
                    opponent_visibility=opponent_visibility,
                    opponent_anchor=opponent_anchor,
                    opponent_turns_since_seen=turns_since_seen,
                    bomb_danger=bomb_danger_at(snapshot, move.destination),
                    bomb_position=(
                        None if snapshot.placed is None else snapshot.placed.pos
                    ),
                    bomb_turns_until=(
                        None if snapshot.placed is None else snapshot.placed.cd
                    ),
                    opponent_territory=opponent_territory,
                )
            )

        safe_alternative = any(
            fact.candidate.is_known_free
            and fact.measurements.immediate_mobility is not None
            and fact.measurements.immediate_mobility
            >= self.safe_mobility_threshold
            and not fact.measurements.is_dead_end
            and not fact.measurements.has_trap_risk
            for fact in facts
        )

        return tuple(
            self._build_result(fact, safe_alternative=safe_alternative)
            for fact in facts
        )

    def evaluate_direction(
        self,
        direction: Direction,
        board: BoardState,
        *,
        opponent: OpponentSnapshot | OpponentEstimate | None = None,
    ) -> EvaluationResult:
        """Return the evaluation for one direction.

        This is a convenience view over :meth:`evaluate_all`, so the result is
        identical to the corresponding entry from that call (including the
        shared safe-alternative context).

        Raises:
            ValueError: If ``direction`` is invalid or not legal from
                ``board.pos``.
        """
        if direction not in DIR_DELTAS:
            raise ValueError(f"Invalid direction {direction!r}")
        for result in self.evaluate_all(board, opponent=opponent):
            if result.candidate.direction == direction:
                return result
        raise ValueError(
            f"Direction {direction!r} is not a legal move from {board.pos!r}"
        )

    # ------------------------------------------------------------------
    # Measurement helpers
    # ------------------------------------------------------------------

    def _coerce_opponent(
        self,
        opponent: OpponentSnapshot | OpponentEstimate | None,
    ) -> OpponentSnapshot | None:
        if opponent is None:
            return None
        if isinstance(opponent, OpponentEstimate):
            return opponent.snapshot
        if isinstance(opponent, OpponentSnapshot):
            return opponent
        raise ValueError(
            "opponent must be an OpponentSnapshot, OpponentEstimate, or None, "
            f"got {opponent!r}"
        )

    def _opponent_territory(
        self,
        analyzer: BoardAnalyzer,
        opponent_snapshot: OpponentSnapshot | None,
    ) -> int | None:
        """Conservative reachable territory from a *visible* opponent.

        Returns ``None`` when the opponent is stale or unknown: no exact
        position is invented from fog-of-war, so territory competition is not
        scored in that case. Computed once per call and shared by all
        candidates.
        """
        if opponent_snapshot is None:
            return None
        position = opponent_snapshot.position
        if position is None:
            return None
        return TerritoryAnalyzer(analyzer).evaluate_bounds(
            position
        ).lower_bound_area

    def _opponent_reading(
        self,
        snapshot: OpponentSnapshot | None,
        destination: Coord,
    ) -> tuple[
        int | None,
        bool | None,
        Visibility | None,
        Coord | None,
        int | None,
    ]:
        """Return ``(distance, uncertain, visibility, anchor, age)``.

        A stale or unknown opponent yields ``distance=None`` because a
        last-seen cell is not a confirmed current position and a stale
        distance would imply false precision.
        """
        if snapshot is None:
            return (None, None, None, None, None)

        visibility = snapshot.visibility
        if visibility is Visibility.VISIBLE and snapshot.position is not None:
            distance = _chebyshev_distance(destination, snapshot.position)
            return (
                distance,
                False,
                visibility,
                snapshot.position,
                snapshot.turns_since_seen,
            )
        if visibility is Visibility.STALE:
            return (
                None,
                True,
                visibility,
                snapshot.last_seen,
                snapshot.turns_since_seen,
            )
        return (None, None, visibility, None, None)

    def _exploration_value(
        self,
        candidate: CandidateMove,
        territory: TerritoryEvaluation,
        board_size: int,
    ) -> float:
        """Raw exploration value for a candidate.

        The value rewards entering an unexplored destination and opening space
        whose reachability still depends on hidden terrain. It is a fact, not a
        weighted score; cross-candidate damping is applied during scoring.
        """
        value = 1.0 if candidate.explores_unexplored else 0.0
        board_area = max(1, board_size * board_size)
        value += min(territory.uncertain_area / board_area, 1.0)
        return value

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _build_result(
        self,
        fact: _CandidateFacts,
        *,
        safe_alternative: bool,
    ) -> EvaluationResult:
        measurements = fact.measurements
        components: dict[str, float] = {}

        if measurements.immediate_mobility is not None:
            components["mobility"] = min(
                measurements.immediate_mobility / self.max_mobility, 1.0
            )
        if measurements.reachable_territory is not None:
            board_area = max(1, fact.board_size * fact.board_size)
            components["territory"] = min(
                measurements.reachable_territory / board_area, 1.0
            )
        if measurements.escape_options is not None:
            components["escape"] = min(
                measurements.escape_options / self.max_escape_options, 1.0
            )

        components["risk"] = self._risk_component(measurements)

        if measurements.opponent_distance is not None:
            components["opponent"] = self._opponent_component(
                measurements.opponent_distance, fact
            )

        exploration = self._exploration_component(
            fact, safe_alternative=safe_alternative
        )
        if exploration is not None:
            components["exploration"] = exploration

        scores = ScoreBreakdown(**components)
        final_score = self._combine(scores)

        if measurements.is_dead_end:
            final_score = min(
                min(final_score, 0.0) - self.catastrophic_penalty,
                0.0,
            )
        elif (
            measurements.has_trap_risk
            and (measurements.immediate_mobility or 0)
            <= self.low_mobility_threshold
        ):
            final_score -= self.severe_trap_penalty

        if fact.bomb_danger:
            final_score -= self.bomb_lethal_penalty

        final_score = float(final_score)
        if not math.isfinite(final_score):
            raise ValueError(
                f"Non-finite movement evaluation score computed for "
                f"{fact.candidate!r}"
            )

        flags, warnings = self._risk_annotation(fact)
        metadata = self._metadata(fact, scores, safe_alternative)

        return EvaluationResult(
            candidate=fact.candidate,
            measurements=measurements,
            scores=scores,
            final_score=final_score,
            risk_flags=flags,
            warnings=warnings,
            metadata=metadata,
        )

    def _risk_component(self, measurements: EvaluationMeasurements) -> float:
        """Return the risk penalty in ``[-1, 0]``."""
        mobility = measurements.immediate_mobility or 0
        penalty = 0.0
        if measurements.is_dead_end:
            penalty -= 1.0
        else:
            if measurements.has_trap_risk:
                penalty -= 0.6
            if mobility <= self.low_mobility_threshold:
                penalty -= 0.25
            elif mobility == 2:
                penalty -= 0.1
            if (
                measurements.escape_options is not None
                and measurements.escape_options <= 2
                and mobility <= 1
            ):
                penalty -= 0.15
        return max(-1.0, penalty)

    def _opponent_component(
        self,
        distance: int,
        fact: _CandidateFacts,
    ) -> float:
        """Return an opponent penalty in ``[-1, 0]`` (closer is worse).

        Combines a proximity penalty with a territory-competition term. The
        competition term is only available when the opponent's reachable
        territory was measured (a currently visible opponent); it favours moves
        that secure more guaranteed territory than the opponent can reach. The
        result is clamped to ``[-1, 0]`` so proximity is never blindly
        rewarded, only offset.
        """
        max_distance = max(1, fact.board_size - 1)
        proximity = 1.0 - min(distance, max_distance) / max_distance
        value = -proximity
        if fact.opponent_territory is not None:
            board_area = max(1, fact.board_size * fact.board_size)
            own = fact.territory.lower_bound_area
            value += (own - fact.opponent_territory) / board_area
        return max(-1.0, min(0.0, value))

    def _exploration_component(
        self,
        fact: _CandidateFacts,
        *,
        safe_alternative: bool,
    ) -> float | None:
        raw = fact.measurements.exploration_value
        if raw is None:
            return None
        value = min(raw / self.exploration_saturation, 1.0)
        if fact.candidate.is_unexplored and safe_alternative:
            value *= self.exploration_safe_alternative_discount
        return max(0.0, min(value, 1.0))

    def _combine(self, scores: ScoreBreakdown) -> float:
        """Weighted sum over measured components only."""
        total = 0.0
        for name in _COMPONENT_NAMES:
            value = getattr(scores, name)
            if value is None:
                continue
            total += getattr(self.weights, name) * value
        return total

    def _risk_annotation(
        self,
        fact: _CandidateFacts,
    ) -> tuple[frozenset[RiskIndicator], tuple[str, ...]]:
        measurements = fact.measurements
        flags: set[RiskIndicator] = set()
        warnings: list[str] = []

        if measurements.is_dead_end:
            flags.add(RiskIndicator.DEAD_END)
            warnings.append("destination has no legal onward moves")
        elif measurements.has_trap_risk:
            flags.add(RiskIndicator.TRAP_RISK)
            warnings.append("destination escape routes are constricted")

        if (
            measurements.immediate_mobility is not None
            and measurements.immediate_mobility <= self.low_mobility_threshold
        ):
            flags.add(RiskIndicator.LOW_MOBILITY)

        if fact.candidate.is_unexplored:
            flags.add(RiskIndicator.UNEXPLORED_COMMITMENT)
            warnings.append("destination is unexplored")

        if (
            fact.opponent_visibility is Visibility.VISIBLE
            and measurements.opponent_distance is not None
            and measurements.opponent_distance
            <= self.opponent_nearby_distance
        ):
            flags.add(RiskIndicator.OPPONENT_NEARBY)
            warnings.append("opponent is nearby")

        if fact.opponent_visibility is Visibility.STALE:
            flags.add(RiskIndicator.OPPONENT_UNCERTAIN)
            warnings.append("opponent position is stale; distance unavailable")

        if fact.bomb_danger:
            flags.add(RiskIndicator.BOMB_DANGER)
            warnings.append(
                "destination is inside an active bomb blast at detonation"
            )

        return frozenset(flags), tuple(warnings)

    def _metadata(
        self,
        fact: _CandidateFacts,
        scores: ScoreBreakdown,
        safe_alternative: bool,
    ) -> dict[str, object]:
        metadata: dict[str, object] = {
            "territory_lower_bound": fact.territory.lower_bound_area,
            "territory_upper_bound": fact.territory.upper_bound_area,
            "territory_uncertain_area": fact.territory.uncertain_area,
            "dead_end": fact.measurements.dead_end,
            "trap_risk": fact.measurements.trap_risk,
            "safe_known_free_alternative": safe_alternative,
            "missing_components": tuple(
                name for name in _COMPONENT_NAMES
                if getattr(scores, name) is None
            ),
        }
        if fact.opponent_visibility is not None:
            metadata["opponent_visibility"] = fact.opponent_visibility.value
        if fact.opponent_anchor is not None:
            metadata["opponent_estimate_anchor"] = fact.opponent_anchor
        if fact.opponent_turns_since_seen is not None:
            metadata["opponent_turns_since_seen"] = (
                fact.opponent_turns_since_seen
            )
        if fact.bomb_position is not None:
            metadata["bomb_position"] = fact.bomb_position
            metadata["bomb_turns_until"] = fact.bomb_turns_until
        metadata["bomb_danger"] = fact.bomb_danger
        if fact.opponent_territory is not None:
            metadata["opponent_reachable_territory"] = fact.opponent_territory
        return metadata
