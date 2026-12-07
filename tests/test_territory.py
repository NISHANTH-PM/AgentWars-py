"""Tests for :mod:`algorithms.territory`."""

from __future__ import annotations

import unittest

from algorithms.territory import (
    ComparisonOutcome,
    ExplorationPolicy,
    TerritoryAnalyzer,
    TerritoryComparison,
    TerritoryEvaluation,
    TerritoryResult,
    compare_territories,
    evaluate_territory,
    evaluate_territory_bounds,
)
from client import BoardState
from core.board_analysis import BoardAnalyzer

ALL_CELLS: frozenset[tuple[int, int]] = frozenset(
    (row, col) for row in range(9) for col in range(9)
)


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    opp_last_seen: tuple[int, int] | None = None,
    obstacles: frozenset[tuple[int, int]] = frozenset(),
    trails: frozenset[tuple[int, int]] = frozenset(),
    visited: frozenset[tuple[int, int]] = ALL_CELLS,
) -> BoardState:
    """Construct a controlled ``BoardState`` for territory tests."""
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        opp_last_seen=opp_last_seen,
    )
    board.obstacles.update(obstacles)
    board.trails.update(trails)
    board.visited_vision.update(visited)
    return board


def open_analyzer() -> BoardAnalyzer:
    """Analyzer for a fully visited, empty board."""
    return BoardAnalyzer(make_board())


def window_around(center: tuple[int, int]) -> frozenset[tuple[int, int]]:
    """In-bounds 5x5 fog window around ``center``."""
    row, col = center
    return frozenset(
        (r, c)
        for r in range(row - 2, row + 3)
        for c in range(col - 2, col + 3)
        if 0 <= r < 9 and 0 <= c < 9
    )


class ReachableTerritoryTests(unittest.TestCase):
    """Known-free and unexplored reachable counts under both policies."""

    def test_open_board_reaches_every_cell(self) -> None:
        result = evaluate_territory(open_analyzer(), (4, 4))

        self.assertIsInstance(result, TerritoryResult)
        self.assertEqual(result.policy, ExplorationPolicy.CONSERVATIVE)
        self.assertEqual(result.reachable_area, 81)
        self.assertEqual(result.known_area, 81)
        self.assertEqual(result.unexplored_area, 0)
        self.assertEqual(result.reachable, ALL_CELLS)
        self.assertEqual(result.order[0], (4, 4))
        self.assertTrue(result.is_reachable((0, 0)))
        self.assertIsNone(result.distance_to((9, 9)))

    def test_open_board_distances(self) -> None:
        result = evaluate_territory(open_analyzer(), (4, 4))

        self.assertEqual(result.max_distance, 4)
        self.assertAlmostEqual(result.average_distance, 240 / 81)

    def test_blocked_start_is_included_in_reachable_area(self) -> None:
        analyzer = BoardAnalyzer(make_board(opp=(4, 4)))

        result = evaluate_territory(analyzer, (4, 4))

        self.assertIn((4, 4), result.reachable)
        self.assertEqual(result.distance_to((4, 4)), 0)
        self.assertEqual(result.reachable_area, 81)
        self.assertEqual(result.known_area, 80)
        self.assertEqual(result.unexplored_area, 0)

    def test_unexplored_counted_separately_from_known_free(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=window_around((4, 4))))

        conservative = evaluate_territory(analyzer, (4, 4))
        optimistic = evaluate_territory(
            analyzer,
            (4, 4),
            policy=ExplorationPolicy.OPTIMISTIC,
        )

        self.assertEqual(conservative.reachable_area, 25)
        self.assertEqual(conservative.known_area, 25)
        self.assertEqual(conservative.unexplored_area, 0)
        self.assertEqual(optimistic.reachable_area, 81)
        self.assertEqual(optimistic.known_area, 25)
        self.assertEqual(optimistic.unexplored_area, 56)
        self.assertTrue(
            optimistic.known_free.isdisjoint(optimistic.unexplored)
        )

    def test_policy_controls_unexplored_traversal(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=window_around((0, 0))))

        conservative = evaluate_territory(analyzer, (0, 0))
        optimistic = evaluate_territory(
            analyzer,
            (0, 0),
            policy=ExplorationPolicy.OPTIMISTIC,
        )

        self.assertEqual(conservative.reachable_area, 9)
        self.assertEqual(optimistic.reachable_area, 81)
        self.assertFalse(conservative.unexplored)
        self.assertEqual(len(optimistic.unexplored), 72)

    def test_default_position_uses_board_pos(self) -> None:
        analyzer = BoardAnalyzer(make_board(pos=(2, 6), visited=ALL_CELLS))

        result = evaluate_territory(analyzer)

        self.assertEqual(result.start, (2, 6))
        self.assertEqual(result.reachable_area, 81)


class EnclosedAndLimitedTerritoryTests(unittest.TestCase):
    """Enclosed regions and the limited-expansion marker."""

    def test_enclosed_region_has_one_cell(self) -> None:
        ring = frozenset(
            {
                (3, 3),
                (3, 4),
                (3, 5),
                (4, 3),
                (4, 5),
                (5, 3),
                (5, 4),
                (5, 5),
            }
        )
        analyzer = BoardAnalyzer(
            make_board(obstacles=ring, visited=ALL_CELLS - ring)
        )

        result = evaluate_territory(analyzer, (4, 4))

        self.assertEqual(result.reachable, frozenset({(4, 4)}))
        self.assertEqual(result.known_area, 1)
        self.assertEqual(result.max_distance, 0)
        self.assertEqual(result.average_distance, 0.0)

    def test_enclosed_region_is_limited_expansion(self) -> None:
        ring = frozenset(
            {
                (3, 3),
                (3, 4),
                (3, 5),
                (4, 3),
                (4, 5),
                (5, 3),
                (5, 4),
                (5, 5),
            }
        )
        analyzer = BoardAnalyzer(
            make_board(obstacles=ring, visited=ALL_CELLS - ring)
        )

        result = evaluate_territory(analyzer, (4, 4), limited_threshold=3)

        self.assertTrue(result.limited_expansion)
        self.assertTrue(result.is_limited(1))
        self.assertFalse(result.is_limited(0))

    def test_open_board_is_not_limited_expansion(self) -> None:
        result = evaluate_territory(open_analyzer(), (4, 4), limited_threshold=3)

        self.assertFalse(result.limited_expansion)


class CorridorTests(unittest.TestCase):
    """Narrow corridors: distances follow the corridor, not open-board geometry."""

    def test_single_row_corridor(self) -> None:
        walls = frozenset(
            (row, col)
            for row in (3, 5)
            for col in range(9)
        )
        analyzer = BoardAnalyzer(
            make_board(obstacles=walls, visited=ALL_CELLS - walls)
        )

        result = evaluate_territory(analyzer, (4, 0))

        self.assertEqual(result.reachable_area, 9)
        self.assertTrue(all(row == 4 for row, _ in result.reachable))
        self.assertEqual(result.max_distance, 8)
        self.assertAlmostEqual(result.average_distance, 4.0)
        self.assertFalse(result.is_reachable((0, 0)))

    def test_corridor_optimistic_cannot_cross_walls(self) -> None:
        walls = frozenset(
            (row, col)
            for row in (3, 5)
            for col in range(9)
        )
        analyzer = BoardAnalyzer(
            make_board(obstacles=walls, visited=ALL_CELLS - walls)
        )

        result = evaluate_territory(
            analyzer,
            (4, 0),
            policy=ExplorationPolicy.OPTIMISTIC,
        )

        self.assertEqual(result.reachable_area, 9)
        self.assertEqual(result.unexplored_area, 0)


class ObstacleAndTrailTests(unittest.TestCase):
    """Obstacles and trails are excluded from known territory."""

    def test_obstacles_and_trails_reduce_area(self) -> None:
        analyzer = BoardAnalyzer(
            make_board(
                obstacles=frozenset({(0, 0)}),
                trails=frozenset({(8, 8)}),
            )
        )

        result = evaluate_territory(analyzer, (4, 4))

        self.assertEqual(result.reachable_area, 79)
        self.assertEqual(result.known_area, 79)
        self.assertFalse(result.is_reachable((0, 0)))
        self.assertFalse(result.is_reachable((8, 8)))

    def test_visible_opponent_only_blocks_its_own_cell(self) -> None:
        analyzer = BoardAnalyzer(make_board(opp=(4, 5)))

        result = evaluate_territory(analyzer, (4, 4))

        self.assertEqual(result.reachable_area, 80)
        self.assertFalse(result.is_reachable((4, 5)))
        self.assertTrue(result.is_reachable((4, 6)))

    def test_stale_opponent_sighting_does_not_remove_territory(self) -> None:
        analyzer = BoardAnalyzer(
            make_board(opp=None, opp_last_seen=(0, 0))
        )

        result = evaluate_territory(analyzer, (4, 4))

        self.assertEqual(result.reachable_area, 81)
        self.assertTrue(result.is_reachable((0, 0)))

    def test_unknown_opponent_side_is_not_assumed_territory(self) -> None:
        analyzer = BoardAnalyzer(
            make_board(
                visited=window_around((4, 4)),
                opp=None,
                opp_last_seen=(0, 0),
            )
        )

        optimistic = evaluate_territory(
            analyzer,
            (4, 4),
            policy=ExplorationPolicy.OPTIMISTIC,
        )
        evaluation = evaluate_territory_bounds(analyzer, (4, 4))

        self.assertEqual(optimistic.reachable_area, 81)
        self.assertEqual(evaluation.lower_bound_area, 25)
        self.assertEqual(evaluation.upper_bound_area, 81)
        self.assertEqual(evaluation.uncertain_area, 56)


class BoundsEvaluationTests(unittest.TestCase):
    """Combined conservative/optimistic evaluation structures."""

    def test_bounds_expose_exact_and_uncertain_space(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=window_around((4, 4))))

        evaluation = evaluate_territory_bounds(analyzer, (4, 4))

        self.assertIsInstance(evaluation, TerritoryEvaluation)
        self.assertEqual(evaluation.position, (4, 4))
        self.assertEqual(evaluation.known_area, 25)
        self.assertEqual(evaluation.lower_bound_area, 25)
        self.assertEqual(evaluation.upper_bound_area, 81)
        self.assertEqual(evaluation.uncertain_area, 56)
        self.assertTrue(evaluation.has_uncertain_expansion)
        self.assertFalse(evaluation.limited_expansion)

    def test_fully_known_board_has_no_uncertainty(self) -> None:
        evaluation = evaluate_territory_bounds(open_analyzer(), (4, 4))

        self.assertEqual(evaluation.lower_bound_area, 81)
        self.assertEqual(evaluation.upper_bound_area, 81)
        self.assertEqual(evaluation.uncertain_area, 0)
        self.assertFalse(evaluation.has_uncertain_expansion)

    def test_evaluation_rejects_mismatched_results(self) -> None:
        analyzer = BoardAnalyzer(make_board(visited=window_around((4, 4))))

        conservative = evaluate_territory(analyzer, (4, 4))
        optimistic = evaluate_territory(
            analyzer,
            (4, 4),
            policy=ExplorationPolicy.OPTIMISTIC,
        )

        with self.assertRaises(ValueError):
            TerritoryEvaluation(
                position=(0, 0),
                conservative=conservative,
                optimistic=optimistic,
            )


class ComparisonTests(unittest.TestCase):
    """Exact, uncertain, equal, and unequal territory comparisons."""

    def test_equal_territory_on_open_board(self) -> None:
        comparison = compare_territories(open_analyzer(), (1, 1), (7, 7))

        self.assertIsInstance(comparison, TerritoryComparison)
        self.assertEqual(comparison.first_known_area, 81)
        self.assertEqual(comparison.second_known_area, 81)
        self.assertEqual(comparison.known_difference, 0)
        self.assertIsNone(comparison.known_leader)
        self.assertIsNone(comparison.optimistic_leader)
        self.assertEqual(comparison.outcome, ComparisonOutcome.EQUAL)
        self.assertTrue(comparison.is_certain)
        self.assertFalse(comparison.is_uncertain)

    def test_unequal_territory_behind_wall(self) -> None:
        wall = frozenset((row, 6) for row in range(9))
        analyzer = BoardAnalyzer(
            make_board(obstacles=wall, visited=ALL_CELLS - wall)
        )

        comparison = compare_territories(analyzer, (0, 0), (0, 8))

        self.assertEqual(comparison.first_known_area, 54)
        self.assertEqual(comparison.second_known_area, 18)
        self.assertEqual(comparison.known_difference, 36)
        self.assertEqual(comparison.known_leader, (0, 0))
        self.assertEqual(comparison.more_territory, (0, 0))
        self.assertEqual(comparison.optimistic_leader, (0, 0))
        self.assertEqual(comparison.outcome, ComparisonOutcome.FIRST)
        self.assertTrue(comparison.is_certain)

    def test_equal_but_disconnected_areas(self) -> None:
        wall = frozenset((row, 4) for row in range(9))
        analyzer = BoardAnalyzer(
            make_board(obstacles=wall, visited=ALL_CELLS - wall)
        )

        comparison = compare_territories(analyzer, (0, 0), (0, 8))
        first = evaluate_territory(analyzer, (0, 0))

        self.assertEqual(comparison.first_known_area, 36)
        self.assertEqual(comparison.second_known_area, 36)
        self.assertEqual(comparison.outcome, ComparisonOutcome.EQUAL)
        self.assertEqual(len(first.reachable), 36)
        self.assertFalse(first.is_reachable((0, 8)))
        self.assertFalse(first.is_reachable((4, 4)))

    def test_unexplored_space_makes_comparison_uncertain(self) -> None:
        visited = window_around((0, 0)) | window_around((8, 4))
        analyzer = BoardAnalyzer(make_board(visited=visited))

        comparison = compare_territories(analyzer, (0, 0), (8, 4))

        self.assertEqual(comparison.first_known_area, 9)
        self.assertEqual(comparison.second_known_area, 15)
        self.assertEqual(comparison.known_leader, (8, 4))
        self.assertEqual(comparison.first_upper_bound, 81)
        self.assertEqual(comparison.second_upper_bound, 81)
        self.assertIsNone(comparison.optimistic_leader)
        self.assertEqual(comparison.outcome, ComparisonOutcome.UNCERTAIN)
        self.assertTrue(comparison.is_uncertain)
        self.assertFalse(comparison.is_certain)

    def test_disagreement_between_bounds_is_uncertain(self) -> None:
        box = frozenset(
            {(5, col) for col in range(6)}
            | {(row, 5) for row in range(6)}
        )
        visited = frozenset(
            (row, col) for row in range(5) for col in range(5)
        ) | window_around((8, 8))
        analyzer = BoardAnalyzer(
            make_board(obstacles=box, visited=visited)
        )

        comparison = TerritoryAnalyzer(analyzer).compare((0, 0), (8, 8))

        self.assertEqual(comparison.first_known_area, 25)
        self.assertEqual(comparison.second_known_area, 9)
        self.assertEqual(comparison.known_leader, (0, 0))
        self.assertEqual(comparison.first_upper_bound, 25)
        self.assertEqual(comparison.second_upper_bound, 45)
        self.assertEqual(comparison.optimistic_leader, (8, 8))
        self.assertEqual(comparison.outcome, ComparisonOutcome.UNCERTAIN)
        self.assertTrue(comparison.is_uncertain)


class InterfaceTests(unittest.TestCase):
    """Immutability, validation, and simple callable interfaces."""

    def test_result_is_immutable(self) -> None:
        result = evaluate_territory(open_analyzer(), (4, 4))

        with self.assertRaises(AttributeError):
            result.start = (0, 0)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            result.distances[(0, 0)] = 99  # type: ignore[index]

    def test_invalid_position_raises(self) -> None:
        analyzer = open_analyzer()

        for position in ((-1, 0), (0, -1), (9, 0), (0, 9)):
            with self.subTest(position=position):
                with self.assertRaises(ValueError):
                    evaluate_territory(analyzer, position)
                with self.assertRaises(ValueError):
                    evaluate_territory_bounds(analyzer, position)
                with self.assertRaises(ValueError):
                    compare_territories(analyzer, (0, 0), position)

    def test_analyzer_reuses_pathfinders_across_queries(self) -> None:
        analyzer = TerritoryAnalyzer(open_analyzer())

        first = analyzer.evaluate((0, 0))
        second = analyzer.evaluate((0, 0))

        self.assertEqual(first, second)
        self.assertEqual(first.reachable, second.reachable)

    def test_analyzer_compare_matches_module_function(self) -> None:
        analyzer = open_analyzer()
        direct = compare_territories(analyzer, (1, 1), (7, 7))
        via_class = TerritoryAnalyzer(analyzer).compare((1, 1), (7, 7))

        self.assertEqual(direct.outcome, via_class.outcome)
        self.assertEqual(
            direct.first_known_area, via_class.first_known_area
        )


if __name__ == "__main__":
    unittest.main()
