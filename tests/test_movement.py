"""Tests for :mod:`strategy.movement`."""

from __future__ import annotations

import math
import unittest

from client import DIR_DELTAS, BoardState
from core.board_analysis import BoardAnalyzer, CellClass
from core.decision_types import (
    CandidateMove,
    EvaluationMeasurements,
    EvaluationResult,
    RiskIndicator,
    ScoreBreakdown,
)
from strategy.movement import MovementEvaluator, ScoringWeights
from strategy.opponent import (
    OpponentEstimate,
    OpponentModel,
    OpponentSnapshot,
    Visibility,
)


def all_cells() -> set[tuple[int, int]]:
    """Return every coordinate on the 9x9 board."""
    return {(row, col) for row in range(9) for col in range(9)}


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    opp_last_seen: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] | set[tuple[int, int]] = (),
    trails: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] | set[tuple[int, int]] = (),
    turn: int = 0,
) -> BoardState:
    """Construct a controlled ``BoardState`` for movement tests."""
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        opp_last_seen=opp_last_seen,
        turn=turn,
    )
    board.obstacles.update(obstacles)
    board.trails.update(trails)
    board.visited_vision.update(visited)
    return board


def fully_open_board(pos: tuple[int, int] = (4, 4)) -> BoardState:
    """Return a fully explored, empty board."""
    return make_board(pos=pos, visited=all_cells())


def by_direction(results):
    """Index evaluation results by candidate direction."""
    return {result.candidate.direction: result for result in results}


def make_snapshot(
    *,
    position: tuple[int, int] | None,
    last_seen: tuple[int, int] | None,
    turn: int = 5,
    last_seen_turn: int | None = 5,
    turns_since_seen: int | None = 0,
) -> OpponentSnapshot:
    """Build an opponent snapshot for evaluation."""
    return OpponentSnapshot(
        turn=turn,
        position=position,
        last_seen=last_seen,
        last_seen_turn=last_seen_turn,
        turns_since_seen=turns_since_seen,
    )


def unknown_snapshot() -> OpponentSnapshot:
    """Return a snapshot representing a never-seen opponent."""
    return make_snapshot(
        position=None,
        last_seen=None,
        turn=0,
        last_seen_turn=None,
        turns_since_seen=None,
    )


class CandidateGenerationTests(unittest.TestCase):
    """Every legal move is represented exactly once and nothing else is."""

    def test_every_legal_move_receives_exactly_one_evaluation(self) -> None:
        board = fully_open_board()
        legal = BoardAnalyzer(board).legal_moves()

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(len(results), len(legal))
        self.assertEqual(
            [result.candidate.direction for result in results],
            [move.direction for move in legal],
        )
        self.assertEqual(
            len({result.candidate.direction for result in results}),
            len(results),
        )

    def test_no_illegal_move_is_evaluated(self) -> None:
        board = fully_open_board(pos=(0, 0))
        legal = {move.direction for move in BoardAnalyzer(board).legal_moves()}

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(
            {result.candidate.direction for result in results},
            {"E", "SE", "S"},
        )
        self.assertEqual(
            {result.candidate.direction for result in results}, legal
        )

    def test_candidate_direction_origin_destination_and_terrain(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertEqual(result.candidate.direction, "E")
        self.assertEqual(result.candidate.origin, (4, 4))
        self.assertEqual(result.candidate.destination, (4, 5))
        self.assertIs(result.candidate.terrain, CellClass.KNOWN_FREE)
        self.assertTrue(result.candidate.is_known_free)

    def test_unexplored_destination_is_classified(self) -> None:
        board = make_board(pos=(4, 4), visited={(4, 4)})

        result = by_direction(MovementEvaluator().evaluate_all(board))["N"]

        self.assertIs(result.candidate.terrain, CellClass.UNEXPLORED)
        self.assertTrue(result.candidate.is_unexplored)

    def test_candidate_destination_matches_direction_delta(self) -> None:
        board = fully_open_board(pos=(2, 3))
        results = MovementEvaluator().evaluate_all(board)

        for result in results:
            delta_row, delta_col = DIR_DELTAS[result.candidate.direction]
            self.assertEqual(
                result.candidate.destination,
                (2 + delta_row, 3 + delta_col),
            )


class TrailMechanicsTests(unittest.TestCase):
    """The origin becomes a trail for the resulting position."""

    def test_origin_is_excluded_from_onward_mobility(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertEqual(result.measurements.immediate_mobility, 7)

    def test_origin_becoming_trail_can_create_a_dead_end(self) -> None:
        obstacles = {(0, 2), (1, 0), (1, 1), (1, 2)}
        board = make_board(
            pos=(0, 0),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.candidate.direction, "E")
        self.assertEqual(result.measurements.immediate_mobility, 0)
        self.assertTrue(result.measurements.is_dead_end)
        self.assertIn(RiskIndicator.DEAD_END, result.risk_flags)

    def test_evaluator_does_not_mutate_the_input_board(self) -> None:
        board = fully_open_board()
        original_trails = set(board.trails)
        original_visited = set(board.visited_vision)
        original_pos = board.pos

        MovementEvaluator().evaluate_all(board)

        self.assertEqual(board.trails, original_trails)
        self.assertEqual(board.visited_vision, original_visited)
        self.assertEqual(board.pos, original_pos)

    def test_origin_trail_is_applied_independently_of_existing_trails(self) -> None:
        board = fully_open_board()
        board.trails.add((0, 0))

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(board.trails, {(0, 0)})
        self.assertTrue(all(result.candidate.origin == (4, 4) for result in results))


class SurvivalScoringTests(unittest.TestCase):
    """Mobility, escape, dead-end, trap, and low-mobility signals."""

    def test_safe_open_board_move_scores_positive(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertGreater(result.final_score, 0.0)
        self.assertFalse(result.measurements.is_dead_end)
        self.assertFalse(result.risk_flags)

    def test_dead_end_candidate_is_heavily_penalized(self) -> None:
        obstacles = {
            (3, 4),
            (3, 5),
            (3, 6),
            (4, 6),
            (5, 4),
            (5, 5),
            (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        results = by_direction(MovementEvaluator().evaluate_all(board))

        trapped = results["E"]
        safe = results["W"]
        self.assertEqual(trapped.measurements.immediate_mobility, 0)
        self.assertTrue(trapped.measurements.is_dead_end)
        self.assertIn(RiskIndicator.DEAD_END, trapped.risk_flags)
        self.assertFalse(safe.measurements.is_dead_end)
        self.assertLess(trapped.final_score, safe.final_score)
        self.assertLessEqual(trapped.final_score, -99.0)

    def test_low_mobility_candidate_is_flagged(self) -> None:
        obstacles = {(3, 4), (3, 5), (4, 6), (5, 4), (5, 5), (5, 6)}
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertEqual(result.measurements.immediate_mobility, 1)
        self.assertFalse(result.measurements.is_dead_end)
        self.assertIn(RiskIndicator.LOW_MOBILITY, result.risk_flags)

    def test_trap_risk_reduces_risk_component(self) -> None:
        obstacles = {
            (3, 3), (3, 5), (4, 3), (5, 3), (5, 5),
            (2, 3), (2, 4), (2, 5),
            (6, 3), (6, 4), (6, 5),
        }
        board = make_board(
            pos=(4, 5),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        result = by_direction(MovementEvaluator().evaluate_all(board))["W"]

        self.assertEqual(result.measurements.immediate_mobility, 2)
        self.assertFalse(result.measurements.is_dead_end)
        self.assertTrue(result.measurements.has_trap_risk)
        self.assertIn(RiskIndicator.TRAP_RISK, result.risk_flags)
        self.assertLess(result.scores.risk, 0.0)

    def test_escape_options_are_measured_at_destination(self) -> None:
        board = fully_open_board(pos=(0, 0))

        results = MovementEvaluator().evaluate_all(board)

        for result in results:
            self.assertEqual(
                result.measurements.escape_options,
                result.measurements.immediate_mobility,
            )


class TerritoryScoringTests(unittest.TestCase):
    """Conservative territory, optimistic bounds, and normalization."""

    def test_reachable_territory_uses_conservative_bound(self) -> None:
        board = make_board(pos=(4, 4), visited={(4, 4)})

        result = by_direction(MovementEvaluator().evaluate_all(board))["N"]

        self.assertEqual(result.measurements.reachable_territory, 1)
        self.assertEqual(
            result.measurements.reachable_territory,
            result.metadata["territory_lower_bound"],
        )
        self.assertGreater(
            result.metadata["territory_upper_bound"],
            result.measurements.reachable_territory,
        )
        self.assertGreater(result.metadata["territory_uncertain_area"], 0)

    def test_territory_component_is_normalized(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertGreaterEqual(result.scores.territory, 0.0)
        self.assertLessEqual(result.scores.territory, 1.0)
        self.assertAlmostEqual(result.scores.territory, 80 / 81)

    def test_different_destinations_expose_different_territory(self) -> None:
        obstacles = {
            (3, 4), (3, 5), (3, 6), (4, 6), (5, 4), (5, 5),
            (4, 7), (5, 7), (6, 5), (6, 6), (6, 7),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        results = by_direction(MovementEvaluator().evaluate_all(board))

        self.assertFalse(results["E"].measurements.is_dead_end)
        self.assertGreater(
            results["W"].measurements.reachable_territory,
            results["E"].measurements.reachable_territory,
        )
        self.assertGreater(
            results["W"].scores.territory, results["E"].scores.territory
        )


class ExplorationTests(unittest.TestCase):
    """Exploration value is separate from survival risk and is contextual."""

    def test_unexplored_destination_has_exploration_value(self) -> None:
        board = make_board(pos=(4, 4), visited={(4, 4)})

        result = by_direction(MovementEvaluator().evaluate_all(board))["N"]

        self.assertTrue(result.candidate.is_unexplored)
        self.assertGreater(result.measurements.exploration_value, 0.0)
        self.assertGreater(result.scores.exploration, 0.0)
        self.assertIn(RiskIndicator.UNEXPLORED_COMMITMENT, result.risk_flags)

    def test_known_free_open_board_has_no_exploration_value(self) -> None:
        board = fully_open_board()

        results = MovementEvaluator().evaluate_all(board)

        for result in results:
            self.assertEqual(result.measurements.exploration_value, 0.0)
            self.assertEqual(result.scores.exploration, 0.0)

    def test_exploration_is_damped_when_safe_known_free_alternative_exists(
        self,
    ) -> None:
        visited = all_cells() - {(3, 4)}
        board = make_board(pos=(4, 4), visited=visited)

        damped = by_direction(MovementEvaluator().evaluate_all(board))["N"]
        undamped = by_direction(
            MovementEvaluator(
                exploration_safe_alternative_discount=1.0
            ).evaluate_all(board)
        )["N"]

        self.assertTrue(damped.candidate.is_unexplored)
        self.assertTrue(damped.metadata["safe_known_free_alternative"])
        self.assertEqual(
            damped.measurements.exploration_value,
            undamped.measurements.exploration_value,
        )
        self.assertLess(
            damped.scores.exploration, undamped.scores.exploration
        )

    def test_exploration_does_not_raise_a_dead_end_score(self) -> None:
        obstacles = {
            (3, 4), (3, 5), (3, 6), (4, 6), (5, 4), (5, 5), (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )
        evaluator = MovementEvaluator(
            weights=ScoringWeights(exploration=1_000.0)
        )

        result = by_direction(evaluator.evaluate_all(board))["E"]

        self.assertTrue(result.measurements.is_dead_end)
        self.assertLessEqual(result.final_score, -99.0)


class OpponentEvaluationTests(unittest.TestCase):
    """Visible, stale, and unknown opponent information."""

    def test_visible_opponent_uses_chebyshev_distance(self) -> None:
        board = fully_open_board()
        snapshot = make_snapshot(position=(4, 6), last_seen=(4, 6))

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )["E"]

        self.assertEqual(result.measurements.opponent_distance, 1)
        self.assertFalse(result.measurements.opponent_uncertainty)
        self.assertIn(RiskIndicator.OPPONENT_NEARBY, result.risk_flags)
        self.assertLess(result.scores.opponent, 0.0)

    def test_visible_far_opponent_is_not_flagged_nearby(self) -> None:
        board = fully_open_board()
        snapshot = make_snapshot(position=(0, 0), last_seen=(0, 0))

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )["E"]

        self.assertEqual(result.measurements.opponent_distance, 5)
        self.assertNotIn(RiskIndicator.OPPONENT_NEARBY, result.risk_flags)

    def test_stale_opponent_distance_is_unavailable(self) -> None:
        board = fully_open_board()
        snapshot = make_snapshot(
            position=None,
            last_seen=(4, 6),
            last_seen_turn=3,
            turns_since_seen=2,
        )

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )["E"]

        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertIsNone(result.measurements.opponent_distance)
        self.assertTrue(result.measurements.opponent_uncertainty)
        self.assertIsNone(result.scores.opponent)
        self.assertIn(RiskIndicator.OPPONENT_UNCERTAIN, result.risk_flags)
        self.assertIn(
            "opponent", result.metadata["missing_components"]
        )
        self.assertEqual(result.metadata["opponent_visibility"], "STALE")
        self.assertEqual(result.metadata["opponent_estimate_anchor"], (4, 6))

    def test_unknown_opponent_measurement_is_unavailable(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertIsNone(result.measurements.opponent_distance)
        self.assertIsNone(result.measurements.opponent_uncertainty)
        self.assertIsNone(result.scores.opponent)
        self.assertNotIn(RiskIndicator.OPPONENT_UNCERTAIN, result.risk_flags)

    def test_explicit_unknown_snapshot_matches_no_observation(self) -> None:
        board = fully_open_board()

        without = by_direction(MovementEvaluator().evaluate_all(board))["E"]
        explicit = by_direction(
            MovementEvaluator().evaluate_all(
                board, opponent=unknown_snapshot()
            )
        )["E"]

        self.assertEqual(
            without.measurements.opponent_distance,
            explicit.measurements.opponent_distance,
        )
        self.assertEqual(
            without.measurements.opponent_uncertainty,
            explicit.measurements.opponent_uncertainty,
        )

    def test_accepts_opponent_estimate(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), visited=all_cells(), turn=1)
        estimate = OpponentModel().estimate(board)
        self.assertIsInstance(estimate, OpponentEstimate)

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=estimate)
        )["E"]

        self.assertEqual(result.measurements.opponent_distance, 4)

    def test_opponent_model_is_observed_when_no_snapshot_is_supplied(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), visited=all_cells(), turn=1)
        snapshot = OpponentSnapshot(
            turn=1,
            position=(4, 4),
            last_seen=(4, 4),
            last_seen_turn=1,
            turns_since_seen=0,
        )

        from_model = by_direction(
            MovementEvaluator(
                opponent_model=OpponentModel()
            ).evaluate_all(board)
        )["E"]
        explicit = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )["E"]

        self.assertEqual(
            from_model.measurements.opponent_distance,
            explicit.measurements.opponent_distance,
        )
        self.assertEqual(
            from_model.measurements.opponent_uncertainty,
            explicit.measurements.opponent_uncertainty,
        )

    def test_invalid_opponent_argument_is_rejected(self) -> None:
        board = fully_open_board()

        with self.assertRaises(ValueError):
            MovementEvaluator().evaluate_all(board, opponent=object())  # type: ignore[arg-type]


class ScoringPolicyTests(unittest.TestCase):
    """Configurable weights, missing measurements, and finite scores."""

    def test_default_weights_are_applied_to_components(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        expected = sum(
            getattr(ScoringWeights(), name) * value
            for name, value in result.scores.components.items()
        )
        self.assertAlmostEqual(result.final_score, expected)

    def test_custom_mapping_weights_change_the_total(self) -> None:
        board = fully_open_board()
        evaluator = MovementEvaluator({"mobility": 2.0, "territory": 0.0})

        result = by_direction(evaluator.evaluate_all(board))["E"]

        expected = (
            2.0 * result.scores.mobility
            + evaluator.weights.escape * result.scores.escape
            + evaluator.weights.risk * result.scores.risk
            + evaluator.weights.exploration * result.scores.exploration
        )
        self.assertAlmostEqual(result.final_score, expected)

    def test_weights_partial_mapping_keeps_defaults(self) -> None:
        weights = ScoringWeights.from_mapping({"mobility": 3.0})

        self.assertEqual(weights.mobility, 3.0)
        self.assertEqual(weights.risk, ScoringWeights().risk)

    def test_invalid_weights_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScoringWeights(mobility=-1.0)
        with self.assertRaises(ValueError):
            ScoringWeights(risk=float("nan"))
        with self.assertRaises(ValueError):
            ScoringWeights.from_mapping({"not_a_weight": 1.0})

    def test_exploration_discount_accepts_unit_interval_boundaries(self) -> None:
        for value in (0.0, 1.0):
            with self.subTest(value=value):
                evaluator = MovementEvaluator(
                    exploration_safe_alternative_discount=value
                )
                self.assertEqual(
                    evaluator.exploration_safe_alternative_discount, value
                )

    def test_exploration_discount_rejects_out_of_range_values(self) -> None:
        for value in (-1.0, -0.001, 1.001, 2.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MovementEvaluator(
                        exploration_safe_alternative_discount=value
                    )

    def test_zero_catastrophic_penalty_cannot_score_a_dead_end_positive(
        self,
    ) -> None:
        obstacles = {
            (3, 4), (3, 5), (3, 6), (4, 6), (5, 4), (5, 5), (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )
        evaluator = MovementEvaluator(catastrophic_penalty=0.0)

        result = by_direction(evaluator.evaluate_all(board))["E"]

        self.assertTrue(result.measurements.is_dead_end)
        self.assertLessEqual(result.final_score, 0.0)

    def test_missing_measurement_is_not_converted_to_zero(self) -> None:
        board = fully_open_board()

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertIsNone(result.measurements.opponent_distance)
        self.assertIsNone(result.scores.opponent)
        self.assertNotIn("opponent", result.scores.components)

    def test_all_scores_are_finite(self) -> None:
        obstacles = {
            (3, 4), (3, 5), (3, 6), (4, 6), (5, 4), (5, 5), (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )
        evaluator = MovementEvaluator(
            weights=ScoringWeights(
                mobility=1e6,
                territory=1e6,
                escape=1e6,
                risk=1e6,
                opponent=1e6,
                exploration=1e6,
            )
        )

        for result in evaluator.evaluate_all(board):
            self.assertTrue(math.isfinite(result.final_score))


class DeterminismAndApiTests(unittest.TestCase):
    """Deterministic ordering, boundary handling, and public API shape."""

    def test_evaluation_is_deterministic(self) -> None:
        board = make_board(
            pos=(2, 3),
            opp=(1, 1),
            obstacles={(2, 4), (3, 3)},
            trails={(2, 2)},
            visited=all_cells(),
        )
        first = MovementEvaluator().evaluate_all(board)
        second = MovementEvaluator().evaluate_all(board)

        self.assertEqual(first, second)

    def test_result_order_preserves_legal_move_order(self) -> None:
        board = fully_open_board(pos=(0, 0))
        legal = BoardAnalyzer(board).legal_moves()

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(
            [result.candidate.direction for result in results],
            [move.direction for move in legal],
        )

    def test_evaluate_direction_matches_evaluate_all(self) -> None:
        board = fully_open_board()
        evaluator = MovementEvaluator()
        results = by_direction(evaluator.evaluate_all(board))

        result = evaluator.evaluate_direction("SE", board)

        self.assertEqual(result, results["SE"])

    def test_evaluate_direction_rejects_illegal_move(self) -> None:
        board = fully_open_board(pos=(0, 0))
        evaluator = MovementEvaluator()

        with self.assertRaises(ValueError):
            evaluator.evaluate_direction("N", board)
        with self.assertRaises(ValueError):
            evaluator.evaluate_direction("UP", board)  # type: ignore[arg-type]

    def test_board_boundaries_clip_candidates(self) -> None:
        board = fully_open_board(pos=(8, 8))

        directions = {
            result.candidate.direction
            for result in MovementEvaluator().evaluate_all(board)
        }

        self.assertEqual(directions, {"N", "NW", "W"})

    def test_empty_legal_move_list_returns_empty_tuple(self) -> None:
        obstacles = {(0, 1), (1, 0), (1, 1)}
        board = make_board(
            pos=(0, 0),
            obstacles=obstacles,
            visited=all_cells() - obstacles,
        )

        results = MovementEvaluator().evaluate_all(board)

        self.assertEqual(results, ())
        with self.assertRaises(ValueError):
            MovementEvaluator().evaluate_direction("E", board)

    def test_evaluation_result_exposes_shared_contract_fields(self) -> None:
        board = fully_open_board()

        result = MovementEvaluator().evaluate_all(board)[0]

        self.assertIsInstance(result, EvaluationResult)
        self.assertIsInstance(result.candidate, CandidateMove)
        self.assertIsInstance(result.measurements, EvaluationMeasurements)
        self.assertIsInstance(result.scores, ScoreBreakdown)
        self.assertIsInstance(result.final_score, float)
        self.assertIsInstance(result.risk_flags, frozenset)


if __name__ == "__main__":
    unittest.main()
