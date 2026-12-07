"""Tests for :mod:`strategy.decision`."""

from __future__ import annotations

import itertools
import unittest

from client import DIR_DELTAS
from core.board_analysis import CellClass
from core.decision_types import (
    CandidateMove,
    DecisionKind,
    EvaluationMeasurements,
    EvaluationResult,
    RiskIndicator,
    ScoreBreakdown,
)
from strategy.decision import (
    DecisionEngine,
    DecisionError,
    NoEligibleCandidateError,
)


def make_candidate(
    direction: str = "N",
    origin: tuple[int, int] = (4, 4),
    terrain: CellClass = CellClass.KNOWN_FREE,
) -> CandidateMove:
    """Build a valid candidate move from ``origin`` in ``direction``."""
    delta_row, delta_col = DIR_DELTAS[direction]  # type: ignore[index]
    return CandidateMove(
        direction=direction,  # type: ignore[arg-type]
        origin=origin,
        destination=(origin[0] + delta_row, origin[1] + delta_col),
        terrain=terrain,
    )


def make_evaluation(
    candidate: CandidateMove | None = None,
    *,
    final_score: float = 1.0,
    measurements: EvaluationMeasurements | None = None,
    scores: ScoreBreakdown | None = None,
    risk_flags: frozenset[RiskIndicator] = frozenset(),
    warnings: tuple[str, ...] = (),
    metadata: dict[str, object] | None = None,
) -> EvaluationResult:
    """Build an evaluation with sensible defaults."""
    return EvaluationResult(
        candidate=candidate or make_candidate(),
        measurements=(
            EvaluationMeasurements()
            if measurements is None
            else measurements
        ),
        scores=ScoreBreakdown() if scores is None else scores,
        final_score=final_score,
        risk_flags=risk_flags,
        warnings=warnings,
        metadata={} if metadata is None else metadata,
    )


class DecisionEngineRankingTests(unittest.TestCase):
    """Deterministic ordering, tie-breaking, and duplicates."""

    def setUp(self) -> None:
        self.engine = DecisionEngine()

    def test_empty_collection_ranks_empty(self) -> None:
        self.assertEqual(self.engine.rank([]), ())

    def test_single_candidate(self) -> None:
        evaluation = make_evaluation(make_candidate("E"), final_score=0.5)

        ranked = self.engine.rank([evaluation])

        self.assertEqual(ranked, (evaluation,))

    def test_higher_final_score_ranks_first(self) -> None:
        low = make_evaluation(make_candidate("N"), final_score=1.0)
        high = make_evaluation(make_candidate("S"), final_score=5.0)
        middle = make_evaluation(make_candidate("E"), final_score=3.0)

        ranked = self.engine.rank([low, high, middle])

        self.assertEqual(
            [result.candidate.direction for result in ranked],
            ["S", "E", "N"],
        )

    def test_equal_scores_use_direction_order(self) -> None:
        east = make_evaluation(make_candidate("E"), final_score=2.0)
        north = make_evaluation(make_candidate("N"), final_score=2.0)
        west = make_evaluation(make_candidate("W"), final_score=2.0)

        ranked = self.engine.rank([east, north, west])

        self.assertEqual(
            [result.candidate.direction for result in ranked],
            ["N", "E", "W"],
        )

    def test_equal_direction_uses_destination_then_origin(self) -> None:
        near = make_evaluation(
            make_candidate("N", origin=(4, 4)), final_score=1.0
        )
        far = make_evaluation(
            make_candidate("N", origin=(5, 4)), final_score=1.0
        )

        ranked = self.engine.rank([far, near])

        self.assertEqual(ranked[0].candidate.destination, (3, 4))
        self.assertEqual(ranked[0].candidate.origin, (4, 4))
        self.assertEqual(ranked[1].candidate.origin, (5, 4))

    def test_zero_score_outranks_negative_score(self) -> None:
        negative = make_evaluation(make_candidate("N"), final_score=-4.0)
        zero = make_evaluation(make_candidate("E"), final_score=0.0)

        ranked = self.engine.rank([negative, zero])

        self.assertEqual(
            [result.final_score for result in ranked], [0.0, -4.0]
        )

    def test_duplicate_candidates_are_retained(self) -> None:
        candidate = make_candidate("NE", origin=(2, 3))
        low = make_evaluation(candidate, final_score=1.0)
        high = make_evaluation(candidate, final_score=9.0)

        ranked = self.engine.rank([low, high])

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].final_score, 9.0)
        self.assertEqual(ranked[1].final_score, 1.0)
        self.assertEqual(ranked[0].candidate, ranked[1].candidate)

    def test_fewer_risk_flags_break_equal_score_tie(self) -> None:
        candidate = make_candidate("SW", origin=(5, 5))
        risky = make_evaluation(
            candidate,
            final_score=3.0,
            risk_flags=frozenset({RiskIndicator.DEAD_END}),
        )
        clean = make_evaluation(candidate, final_score=3.0)

        ranked = self.engine.rank([risky, clean])

        self.assertIs(ranked[0], clean)
        self.assertIs(ranked[1], risky)

    def test_metadata_does_not_affect_ranking(self) -> None:
        candidate = make_candidate("N")
        alpha = make_evaluation(
            candidate,
            metadata={
                "tag": "alpha",
                "details": {"nested": {"risk": 1}},
                "flags": {"a"},
            },
        )
        beta = make_evaluation(
            candidate,
            metadata={
                "tag": "beta",
                "details": {"nested": {"risk": 2}},
                "flags": {"b"},
            },
        )
        lower = make_evaluation(make_candidate("E"), final_score=0.0)

        forward = self.engine.rank([alpha, beta, lower])
        reverse = self.engine.rank([beta, alpha, lower])

        self.assertEqual(forward[:2], (alpha, beta))
        self.assertIs(forward[2], lower)
        self.assertEqual(reverse[:2], (beta, alpha))
        self.assertIs(reverse[2], lower)

    def test_input_order_permutations_produce_same_ranking(self) -> None:
        evaluations = [
            make_evaluation(make_candidate("N"), final_score=2.0),
            make_evaluation(make_candidate("E"), final_score=2.0),
            make_evaluation(make_candidate("W"), final_score=0.0),
            make_evaluation(make_candidate("S"), final_score=-1.0),
        ]
        expected = ["N", "E", "W", "S"]

        for permutation in itertools.permutations(evaluations):
            ranked = self.engine.rank(permutation)
            self.assertEqual(
                [result.candidate.direction for result in ranked], expected
            )

    def test_rank_does_not_change_scores(self) -> None:
        evaluation = make_evaluation(final_score=-2.5)

        self.engine.rank([evaluation])

        self.assertEqual(evaluation.final_score, -2.5)

    def test_non_evaluation_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.engine.rank([object()])  # type: ignore[list-item]


class DecisionEngineEligibilityTests(unittest.TestCase):
    """Eligibility, unassessed measurements, and invalid terrain."""

    def setUp(self) -> None:
        self.engine = DecisionEngine()

    def test_unexplored_candidate_is_eligible(self) -> None:
        evaluation = make_evaluation(
            make_candidate("NW", terrain=CellClass.UNEXPLORED)
        )

        self.assertTrue(self.engine.is_eligible(evaluation))
        self.assertEqual(self.engine.decide([evaluation]).selected_candidate,
                         evaluation)

    def test_unassessed_measurements_are_not_zero(self) -> None:
        candidate = make_candidate("SE")
        unassessed = make_evaluation(candidate, final_score=1.0)
        measured_zero = make_evaluation(
            candidate,
            final_score=1.0,
            measurements=EvaluationMeasurements(immediate_mobility=0),
        )

        ranked = self.engine.rank([unassessed, measured_zero])
        reversed_ranked = self.engine.rank([measured_zero, unassessed])

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked, reversed_ranked)
        self.assertTrue(all(self.engine.is_eligible(item) for item in ranked))

    def test_invalid_terrain_ranks_last_and_is_not_selected(self) -> None:
        invalid = make_evaluation(
            make_candidate("S", origin=(3, 3), terrain=CellClass.OBSTACLE),
            final_score=99.0,
        )
        valid = make_evaluation(
            make_candidate("S", origin=(4, 4)), final_score=-1.0
        )

        result = self.engine.decide([invalid, valid])

        self.assertEqual(result.ranked_candidates[-1], invalid)
        self.assertIs(result.selected_candidate, valid)
        self.assertEqual(result.metadata["excluded_ineligible_count"], 1)

    def test_only_invalid_candidates_raises(self) -> None:
        obstacle = make_evaluation(
            make_candidate("N", terrain=CellClass.OBSTACLE)
        )
        trail = make_evaluation(
            make_candidate("E", terrain=CellClass.TRAIL)
        )

        with self.assertRaises(NoEligibleCandidateError):
            self.engine.decide([obstacle, trail])

    def test_no_eligible_error_is_decision_error(self) -> None:
        self.assertTrue(issubclass(NoEligibleCandidateError, DecisionError))

    def test_empty_collection_raises_on_decide(self) -> None:
        with self.assertRaises(NoEligibleCandidateError):
            self.engine.decide([])


class DecisionEngineDecisionTests(unittest.TestCase):
    """DecisionResult construction and metadata."""

    def setUp(self) -> None:
        self.engine = DecisionEngine()

    def test_decision_selects_best_candidate(self) -> None:
        best = make_evaluation(make_candidate("NE"), final_score=4.0)
        other = make_evaluation(make_candidate("N"), final_score=1.0)

        result = self.engine.decide([other, best])

        self.assertEqual(result.selected_action.kind, DecisionKind.MOVE)
        self.assertEqual(result.selected_action.direction, "NE")
        self.assertIs(result.selected_candidate, best)
        self.assertIs(result.ranked_candidates[0], best)
        self.assertIn(best, result.ranked_candidates)
        self.assertIs(result.selected_move, best.candidate)

    def test_decision_metadata_reports_counts(self) -> None:
        valid = make_evaluation(make_candidate("W"), final_score=2.0)
        invalid = make_evaluation(
            make_candidate("S", terrain=CellClass.OPPONENT),
            final_score=8.0,
        )

        result = self.engine.decide([valid, invalid])

        self.assertEqual(result.metadata["evaluated_count"], 2)
        self.assertEqual(result.metadata["eligible_count"], 1)
        self.assertEqual(result.metadata["excluded_ineligible_count"], 1)
        self.assertEqual(result.metadata["selected_final_score"], 2.0)
        self.assertIn("policy", result.metadata)

    def test_decision_reasoning_mentions_selection(self) -> None:
        evaluation = make_evaluation(make_candidate("S"), final_score=1.5)

        result = self.engine.decide([evaluation])

        self.assertIsNotNone(result.reasoning)
        self.assertIn("S", result.reasoning or "")

    def test_decision_is_deterministic_across_input_orders(self) -> None:
        evaluations = [
            make_evaluation(make_candidate("N"), final_score=1.0),
            make_evaluation(make_candidate("S"), final_score=2.0),
            make_evaluation(make_candidate("E"), final_score=2.0),
        ]
        directions = set()

        for permutation in itertools.permutations(evaluations):
            result = self.engine.decide(permutation)
            directions.add(result.selected_action.direction)

        self.assertEqual(directions, {"E"})

    def test_decision_rejects_non_evaluation_items(self) -> None:
        with self.assertRaises(TypeError):
            self.engine.decide([1])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
