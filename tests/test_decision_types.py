"""Tests for :mod:`core.decision_types`."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from types import MappingProxyType

from algorithms.territory import ExplorationPolicy as TerritoryPolicy
from client import DIR_DELTAS
from core.board_analysis import CellClass
from core.decision_types import (
    CandidateMove,
    DecisionAction,
    DecisionKind,
    DecisionResult,
    EvaluationMeasurements,
    EvaluationResult,
    ExplorationPolicy,
    RiskIndicator,
    ScoreBreakdown,
    normalize_exploration_policy,
)
from strategy.decision import DecisionEngine
from strategy.survival import ExplorationPolicy as SurvivalPolicy


def make_candidate(
    direction: str = "N",
    origin: tuple[int, int] = (4, 4),
    terrain: CellClass = CellClass.KNOWN_FREE,
) -> CandidateMove:
    """Build a valid candidate move from ``origin`` in ``direction``."""
    delta_row, delta_col = DIR_DELTAS[direction]  # type: ignore[index]
    destination = (origin[0] + delta_row, origin[1] + delta_col)
    return CandidateMove(
        direction=direction,  # type: ignore[arg-type]
        origin=origin,
        destination=destination,
        terrain=terrain,
    )


def make_evaluation(
    candidate: CandidateMove | None = None,
    *,
    final_score: float = 1.0,
) -> EvaluationResult:
    """Build a minimal evaluation for decision-result tests."""
    return EvaluationResult(
        candidate=candidate or make_candidate(),
        measurements=EvaluationMeasurements(immediate_mobility=3),
        scores=ScoreBreakdown(mobility=1.0),
        final_score=final_score,
    )


class CandidateMoveTests(unittest.TestCase):
    """Construction, invariants, terrain helpers, and immutability."""

    def test_valid_known_free_move(self) -> None:
        move = make_candidate("N", (4, 4), CellClass.KNOWN_FREE)

        self.assertEqual(move.direction, "N")
        self.assertEqual(move.origin, (4, 4))
        self.assertEqual(move.destination, (3, 4))
        self.assertEqual(move.terrain, CellClass.KNOWN_FREE)
        self.assertTrue(move.is_known_free)
        self.assertFalse(move.is_unexplored)
        self.assertFalse(move.explores_unexplored)

    def test_unexplored_move_exposes_commitment(self) -> None:
        move = make_candidate("SE", (0, 0), CellClass.UNEXPLORED)

        self.assertTrue(move.is_unexplored)
        self.assertTrue(move.explores_unexplored)
        self.assertFalse(move.is_known_free)

    def test_coordinates_are_normalized_to_tuples(self) -> None:
        move = CandidateMove(
            direction="N",
            origin=[4, 4],  # type: ignore[arg-type]
            destination=[3, 4],  # type: ignore[arg-type]
            terrain=CellClass.KNOWN_FREE,
        )

        self.assertEqual(move.origin, (4, 4))
        self.assertEqual(move.destination, (3, 4))
        self.assertIsInstance(move.origin, tuple)
        self.assertIsInstance(move.destination, tuple)

    def test_invalid_direction_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CandidateMove(
                direction="UP",  # type: ignore[arg-type]
                origin=(4, 4),
                destination=(3, 4),
                terrain=CellClass.KNOWN_FREE,
            )

    def test_destination_must_match_direction(self) -> None:
        with self.assertRaises(ValueError):
            CandidateMove(
                direction="N",
                origin=(4, 4),
                destination=(4, 5),
                terrain=CellClass.KNOWN_FREE,
            )

    def test_negative_coordinate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CandidateMove(
                direction="N",
                origin=(0, 0),
                destination=(-1, 0),
                terrain=CellClass.KNOWN_FREE,
            )

    def test_malformed_coordinate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CandidateMove(
                direction="N",
                origin=(4,),  # type: ignore[arg-type]
                destination=(3, 4),
                terrain=CellClass.KNOWN_FREE,
            )

    def test_invalid_terrain_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CandidateMove(
                direction="N",
                origin=(4, 4),
                destination=(3, 4),
                terrain="KNOWN_FREE",  # type: ignore[arg-type]
            )

    def test_candidate_is_immutable(self) -> None:
        move = make_candidate()

        with self.assertRaises(FrozenInstanceError):
            move.direction = "S"  # type: ignore[misc]


class EvaluationMeasurementsTests(unittest.TestCase):
    """Optional measurements, validation, and derived conveniences."""

    def test_empty_measurements_are_all_unknown(self) -> None:
        measurements = EvaluationMeasurements()

        self.assertIsNone(measurements.immediate_mobility)
        self.assertIsNone(measurements.opponent_distance)
        self.assertFalse(measurements.has_mobility_measurement)
        self.assertFalse(measurements.is_dead_end)
        self.assertFalse(measurements.has_trap_risk)
        self.assertFalse(measurements.opponent_known)
        self.assertFalse(measurements.opponent_is_uncertain)

    def test_full_measurements(self) -> None:
        measurements = EvaluationMeasurements(
            immediate_mobility=4,
            reachable_territory=20,
            escape_options=2,
            dead_end=True,
            trap_risk=True,
            opponent_distance=3,
            opponent_uncertainty=True,
            exploration_value=7,
        )

        self.assertTrue(measurements.has_mobility_measurement)
        self.assertTrue(measurements.is_dead_end)
        self.assertTrue(measurements.has_trap_risk)
        self.assertTrue(measurements.opponent_known)
        self.assertTrue(measurements.opponent_is_uncertain)
        self.assertEqual(measurements.exploration_value, 7.0)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationMeasurements(immediate_mobility=-1)
        with self.assertRaises(ValueError):
            EvaluationMeasurements(reachable_territory=-1)
        with self.assertRaises(ValueError):
            EvaluationMeasurements(escape_options=-1)
        with self.assertRaises(ValueError):
            EvaluationMeasurements(opponent_distance=-1)

    def test_non_integer_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationMeasurements(immediate_mobility=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvaluationMeasurements(immediate_mobility=True)  # type: ignore[arg-type]

    def test_non_boolean_flags_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationMeasurements(dead_end="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvaluationMeasurements(trap_risk=1)  # type: ignore[arg-type]

    def test_invalid_exploration_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationMeasurements(exploration_value=-0.5)
        with self.assertRaises(ValueError):
            EvaluationMeasurements(exploration_value=float("nan"))

    def test_measurements_are_immutable(self) -> None:
        measurements = EvaluationMeasurements(immediate_mobility=2)

        with self.assertRaises(FrozenInstanceError):
            measurements.immediate_mobility = 3  # type: ignore[misc]


class ScoreBreakdownTests(unittest.TestCase):
    """Component storage without weights or implicit totals."""

    def test_empty_breakdown(self) -> None:
        scores = ScoreBreakdown()

        self.assertTrue(scores.is_empty)
        self.assertEqual(dict(scores.components), {})

    def test_components_are_exposed_and_read_only(self) -> None:
        scores = ScoreBreakdown(
            mobility=1.5,
            territory=2,
            escape=None,
            risk=-0.5,
            opponent=0.0,
            exploration=3,
        )

        self.assertFalse(scores.is_empty)
        self.assertEqual(
            dict(scores.components),
            {
                "mobility": 1.5,
                "territory": 2.0,
                "risk": -0.5,
                "opponent": 0.0,
                "exploration": 3.0,
            },
        )
        with self.assertRaises(TypeError):
            scores.components["mobility"] = 9.0  # type: ignore[index]

    def test_non_finite_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScoreBreakdown(mobility=float("inf"))
        with self.assertRaises(ValueError):
            ScoreBreakdown(risk=float("nan"))

    def test_scores_are_immutable(self) -> None:
        scores = ScoreBreakdown(mobility=1.0)

        with self.assertRaises(FrozenInstanceError):
            scores.mobility = 2.0  # type: ignore[misc]


class EvaluationResultTests(unittest.TestCase):
    """Evaluation assembly, risk normalization, and metadata freezing."""

    def test_minimal_evaluation(self) -> None:
        result = make_evaluation()

        self.assertIsInstance(result.candidate, CandidateMove)
        self.assertIsInstance(result.measurements, EvaluationMeasurements)
        self.assertIsInstance(result.scores, ScoreBreakdown)
        self.assertEqual(result.final_score, 1.0)
        self.assertFalse(result.has_risks)
        self.assertEqual(result.risk_flags, frozenset())
        self.assertEqual(result.warnings, ())

    def test_risk_flags_and_warnings_are_normalized(self) -> None:
        result = EvaluationResult(
            candidate=make_candidate(),
            measurements=EvaluationMeasurements(),
            scores=ScoreBreakdown(),
            final_score=2,
            risk_flags={RiskIndicator.DEAD_END},  # type: ignore[arg-type]
            warnings=["corridor"],  # type: ignore[arg-type]
        )

        self.assertEqual(result.risk_flags, frozenset({RiskIndicator.DEAD_END}))
        self.assertIsInstance(result.risk_flags, frozenset)
        self.assertEqual(result.warnings, ("corridor",))
        self.assertIsInstance(result.warnings, tuple)
        self.assertTrue(result.has_risks)
        self.assertEqual(result.final_score, 2.0)
        self.assertIsInstance(result.final_score, float)

    def test_single_risk_flag_is_accepted(self) -> None:
        result = EvaluationResult(
            candidate=make_candidate(),
            measurements=EvaluationMeasurements(),
            scores=ScoreBreakdown(),
            final_score=0.0,
            risk_flags=RiskIndicator.TRAP_RISK,  # type: ignore[arg-type]
        )

        self.assertEqual(
            result.risk_flags, frozenset({RiskIndicator.TRAP_RISK})
        )

    def test_invalid_risk_flag_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationResult(
                candidate=make_candidate(),
                measurements=EvaluationMeasurements(),
                scores=ScoreBreakdown(),
                final_score=0.0,
                risk_flags={"NOT_A_FLAG"},  # type: ignore[arg-type]
            )

    def test_invalid_warning_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationResult(
                candidate=make_candidate(),
                measurements=EvaluationMeasurements(),
                scores=ScoreBreakdown(),
                final_score=0.0,
                warnings=(1,),  # type: ignore[arg-type]
            )

    def test_non_finite_final_score_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_evaluation(final_score=float("nan"))
        with self.assertRaises(ValueError):
            make_evaluation(final_score=float("inf"))

    def test_metadata_is_read_only(self) -> None:
        result = EvaluationResult(
            candidate=make_candidate(),
            measurements=EvaluationMeasurements(),
            scores=ScoreBreakdown(),
            final_score=0.0,
            metadata={"reason": "test"},
        )

        self.assertIsInstance(result.metadata, MappingProxyType)
        self.assertEqual(result.metadata["reason"], "test")
        with self.assertRaises(TypeError):
            result.metadata["reason"] = "changed"  # type: ignore[index]

    def test_invalid_metadata_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationResult(
                candidate=make_candidate(),
                measurements=EvaluationMeasurements(),
                scores=ScoreBreakdown(),
                final_score=0.0,
                metadata={1: "bad"},  # type: ignore[dict-item]
            )

    def test_evaluation_is_immutable(self) -> None:
        result = make_evaluation()

        with self.assertRaises(FrozenInstanceError):
            result.final_score = 9.0  # type: ignore[misc]


class DecisionActionTests(unittest.TestCase):
    """Move/bomb action invariants."""

    def test_move_action(self) -> None:
        action = DecisionAction(kind=DecisionKind.MOVE, direction="NE")

        self.assertTrue(action.is_move)
        self.assertFalse(action.is_bomb)
        self.assertEqual(action.direction, "NE")
        self.assertIsNone(action.countdown)

    def test_bomb_action(self) -> None:
        action = DecisionAction(kind=DecisionKind.BOMB, countdown=3)

        self.assertTrue(action.is_bomb)
        self.assertFalse(action.is_move)
        self.assertIsNone(action.direction)
        self.assertEqual(action.countdown, 3)

    def test_move_requires_direction(self) -> None:
        with self.assertRaises(ValueError):
            DecisionAction(kind=DecisionKind.MOVE)

    def test_move_rejects_countdown(self) -> None:
        with self.assertRaises(ValueError):
            DecisionAction(
                kind=DecisionKind.MOVE, direction="N", countdown=3
            )

    def test_bomb_rejects_direction(self) -> None:
        with self.assertRaises(ValueError):
            DecisionAction(
                kind=DecisionKind.BOMB, direction="N", countdown=3
            )

    def test_bomb_requires_valid_countdown(self) -> None:
        with self.assertRaises(ValueError):
            DecisionAction(kind=DecisionKind.BOMB)
        with self.assertRaises(ValueError):
            DecisionAction(kind=DecisionKind.BOMB, countdown=1)
        with self.assertRaises(ValueError):
            DecisionAction(kind=DecisionKind.BOMB, countdown=6)

    def test_action_is_immutable(self) -> None:
        action = DecisionAction(kind=DecisionKind.MOVE, direction="N")

        with self.assertRaises(FrozenInstanceError):
            action.direction = "S"  # type: ignore[misc]


class DecisionResultTests(unittest.TestCase):
    """Selected action/candidate coupling and ranking normalization."""

    def test_move_requires_matching_selected_candidate(self) -> None:
        evaluation = make_evaluation(make_candidate("N"))

        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.MOVE, direction="N"
            ),
            ranked_candidates=[evaluation],  # type: ignore[arg-type]
            selected_candidate=evaluation,
            reasoning="safest move",
        )

        self.assertTrue(result.selected_action.is_move)
        self.assertEqual(result.selected_move, evaluation.candidate)
        self.assertEqual(result.ranked_candidates, (evaluation,))
        self.assertEqual(result.ranked_scores, (1.0,))
        self.assertEqual(result.reasoning, "safest move")

    def test_move_without_candidate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.MOVE, direction="N"
                )
            )

    def test_move_direction_mismatch_rejected(self) -> None:
        evaluation = make_evaluation(make_candidate("N"))

        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.MOVE, direction="S"
                ),
                ranked_candidates=(evaluation,),
                selected_candidate=evaluation,
            )

    def test_move_selected_candidate_must_be_first(self) -> None:
        selected = make_evaluation(make_candidate("N"), final_score=5.0)
        other = make_evaluation(make_candidate("E"), final_score=1.0)

        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.MOVE, direction="N"
            ),
            ranked_candidates=[selected, other],  # type: ignore[arg-type]
            selected_candidate=selected,
        )

        self.assertEqual(result.ranked_candidates, (selected, other))
        self.assertEqual(result.selected_candidate, result.ranked_candidates[0])

    def test_move_selected_candidate_absent_from_ranked_rejected(self) -> None:
        selected = make_evaluation(make_candidate("N"))
        other = make_evaluation(make_candidate("E"))

        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.MOVE, direction="N"
                ),
                ranked_candidates=[other],  # type: ignore[arg-type]
                selected_candidate=selected,
            )

    def test_move_selected_candidate_not_first_rejected(self) -> None:
        selected = make_evaluation(make_candidate("N"))
        first = make_evaluation(make_candidate("E"))

        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.MOVE, direction="N"
                ),
                ranked_candidates=[first, selected],  # type: ignore[arg-type]
                selected_candidate=selected,
            )

    def test_move_with_empty_ranked_candidates_rejected(self) -> None:
        evaluation = make_evaluation(make_candidate("N"))

        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.MOVE, direction="N"
                ),
                ranked_candidates=(),
                selected_candidate=evaluation,
            )

    def test_decision_engine_result_satisfies_move_invariants(self) -> None:
        best = make_evaluation(make_candidate("NE"), final_score=4.0)
        other = make_evaluation(make_candidate("N"), final_score=1.0)

        result = DecisionEngine().decide([other, best])

        self.assertIsNotNone(result.selected_candidate)
        self.assertEqual(result.selected_candidate, result.ranked_candidates[0])

    def test_bomb_without_candidate_is_valid(self) -> None:
        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.BOMB, countdown=2
            )
        )

        self.assertTrue(result.selected_action.is_bomb)
        self.assertIsNone(result.selected_candidate)
        self.assertIsNone(result.selected_move)
        self.assertEqual(result.ranked_candidates, ())

    def test_bomb_with_ranked_candidates_remains_valid(self) -> None:
        evaluation = make_evaluation(make_candidate("N"))

        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.BOMB, countdown=3
            ),
            ranked_candidates=[evaluation],  # type: ignore[arg-type]
        )

        self.assertTrue(result.selected_action.is_bomb)
        self.assertIsNone(result.selected_candidate)
        self.assertEqual(result.ranked_candidates, (evaluation,))

    def test_invalid_ranked_item_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DecisionResult(
                selected_action=DecisionAction(
                    kind=DecisionKind.BOMB, countdown=2
                ),
                ranked_candidates=["not-an-evaluation"],  # type: ignore[list-item]
            )

    def test_metadata_is_read_only(self) -> None:
        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.BOMB, countdown=2
            ),
            metadata={"policy": "conservative"},
        )

        self.assertIsInstance(result.metadata, MappingProxyType)
        with self.assertRaises(TypeError):
            result.metadata["policy"] = "optimistic"  # type: ignore[index]

    def test_decision_result_is_immutable(self) -> None:
        result = DecisionResult(
            selected_action=DecisionAction(
                kind=DecisionKind.BOMB, countdown=2
            )
        )

        with self.assertRaises(FrozenInstanceError):
            result.reasoning = "changed"  # type: ignore[misc]


class ExplorationPolicyTests(unittest.TestCase):
    """Canonical policy semantics and legacy bridge behaviour."""

    def test_allow_unexplored_semantics(self) -> None:
        self.assertFalse(ExplorationPolicy.CONSERVATIVE.allow_unexplored)
        self.assertTrue(ExplorationPolicy.OPTIMISTIC.allow_unexplored)

    def test_canonical_values_are_uppercase(self) -> None:
        self.assertEqual(
            {policy.value for policy in ExplorationPolicy},
            {"CONSERVATIVE", "OPTIMISTIC"},
        )

    def test_normalize_canonical_policy(self) -> None:
        policy = ExplorationPolicy.OPTIMISTIC

        self.assertIs(normalize_exploration_policy(policy), policy)
        self.assertIs(policy.coerce(policy), policy)

    def test_normalize_legacy_survival_policy(self) -> None:
        for legacy in SurvivalPolicy:
            canonical = normalize_exploration_policy(legacy)
            self.assertIsInstance(canonical, ExplorationPolicy)
            self.assertEqual(canonical.name, legacy.name)

    def test_normalize_legacy_territory_policy(self) -> None:
        for legacy in TerritoryPolicy:
            canonical = normalize_exploration_policy(legacy)
            self.assertIsInstance(canonical, ExplorationPolicy)
            self.assertEqual(canonical.name, legacy.name)

    def test_normalize_case_insensitive_strings(self) -> None:
        self.assertIs(
            normalize_exploration_policy("conservative"),
            ExplorationPolicy.CONSERVATIVE,
        )
        self.assertIs(
            normalize_exploration_policy(" Optimistic "),
            ExplorationPolicy.OPTIMISTIC,
        )

    def test_unknown_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_exploration_policy("aggressive")
        with self.assertRaises(ValueError):
            normalize_exploration_policy(object())


class RiskIndicatorTests(unittest.TestCase):
    """Risk indicators are stable string enum members."""

    def test_members_are_string_valued(self) -> None:
        for flag in RiskIndicator:
            self.assertIsInstance(flag, str)
            self.assertEqual(flag.value, flag.name)

    def test_unknown_flag_not_present(self) -> None:
        with self.assertRaises(ValueError):
            RiskIndicator("NOT_A_FLAG")


if __name__ == "__main__":
    unittest.main()
