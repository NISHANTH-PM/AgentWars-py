"""Tests for :mod:`strategy.survival`."""

from __future__ import annotations

import unittest

from client import BoardState
from core.board_analysis import BoardAnalyzer, CellClass
from strategy.survival import (
    CandidateMobility,
    DeadEndAnalysis,
    DeadEndKind,
    EscapeAnalysis,
    ExplorationPolicy,
    LocalMobility,
    SurvivalAnalyzer,
    SurvivalAssessment,
    Uncertainty,
)


def all_cells() -> set[tuple[int, int]]:
    """Return every coordinate on the 9x9 board."""
    return {(row, col) for row in range(9) for col in range(9)}


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] = (),
    trails: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] | set[tuple[int, int]] = (),
) -> BoardState:
    """Construct a controlled ``BoardState`` for survival tests."""
    board = BoardState(size=9, pos=pos, opp=opp)
    board.obstacles.update(obstacles)
    board.trails.update(trails)
    board.visited_vision.update(visited)
    return board


def fully_open_board(pos: tuple[int, int] = (4, 4)) -> BoardState:
    """Return a fully explored, empty board."""
    return make_board(pos=pos, visited=all_cells())


class LocalMobilityTests(unittest.TestCase):
    """Immediately available moves and known-free/unexplored separation."""

    def test_open_interior_has_eight_known_free_moves(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        mobility = analyzer.local_mobility()

        self.assertIsInstance(mobility, LocalMobility)
        self.assertEqual(mobility.position, (4, 4))
        self.assertEqual(mobility.move_count, 8)
        self.assertEqual(mobility.known_free_count, 8)
        self.assertEqual(mobility.unexplored_count, 0)
        self.assertEqual(mobility.blocked_count, 0)
        self.assertIsNone(mobility.trail_excluded)
        self.assertTrue(mobility.has_exit)
        self.assertTrue(mobility.has_known_free_exit)
        self.assertFalse(mobility.has_unexplored_exit)

    def test_corner_has_only_three_moves(self) -> None:
        board = fully_open_board(pos=(0, 0))
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        mobility = analyzer.local_mobility()

        self.assertEqual(mobility.move_count, 3)
        self.assertEqual(
            {move.direction for move in mobility.legal_moves},
            {"E", "SE", "S"},
        )
        self.assertEqual(
            {move.destination for move in mobility.legal_moves},
            {(0, 1), (1, 1), (1, 0)},
        )

    def test_known_free_and_unexplored_destinations_are_distinguished(
        self,
    ) -> None:
        board = make_board(visited={(4, 4), (3, 4)})
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        mobility = analyzer.local_mobility()

        self.assertEqual(mobility.move_count, 8)
        self.assertEqual(mobility.known_free_count, 1)
        self.assertEqual(mobility.unexplored_count, 7)
        self.assertEqual(mobility.known_free_destinations, ((3, 4),))
        self.assertNotIn((3, 4), mobility.unexplored_destinations)
        self.assertTrue(mobility.has_unexplored_exit)

    def test_obstacles_trails_and_opponent_block_neighbours(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(5, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        mobility = analyzer.local_mobility()

        self.assertEqual(mobility.move_count, 5)
        self.assertEqual(mobility.known_free_count, 5)
        self.assertEqual(mobility.unexplored_count, 0)
        self.assertEqual(mobility.blocked_count, 3)
        self.assertIn((3, 4), mobility.blocked_neighbors)
        self.assertIn((4, 5), mobility.blocked_neighbors)
        self.assertIn((5, 4), mobility.blocked_neighbors)
        self.assertNotIn("N", {move.direction for move in mobility.legal_moves})
        self.assertNotIn("E", {move.direction for move in mobility.legal_moves})
        self.assertNotIn("S", {move.direction for move in mobility.legal_moves})

    def test_candidate_move_excludes_origin_as_future_trail(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        candidate = analyzer.evaluate_move("E")

        self.assertIsInstance(candidate, CandidateMobility)
        self.assertEqual(candidate.origin, (4, 4))
        self.assertEqual(candidate.destination, (4, 5))
        self.assertIs(candidate.terrain, CellClass.KNOWN_FREE)
        self.assertTrue(candidate.is_known_free)
        self.assertEqual(candidate.onward_move_count, 7)
        self.assertEqual(candidate.mobility.trail_excluded, (4, 4))
        self.assertNotIn(
            (4, 4),
            {move.destination for move in candidate.mobility.legal_moves},
        )

    def test_candidate_into_unexplored_terrain(self) -> None:
        board = make_board(visited={(4, 4)})
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        candidate = analyzer.evaluate_move("E")

        self.assertIs(candidate.terrain, CellClass.UNEXPLORED)
        self.assertTrue(candidate.is_unexplored)
        self.assertEqual(candidate.onward_move_count, 7)
        self.assertEqual(candidate.onward_known_free_count, 0)
        self.assertEqual(candidate.onward_unexplored_count, 7)

    def test_candidate_mobilities_cover_all_legal_moves(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board(pos=(0, 0))))

        candidates = analyzer.candidate_mobilities()

        self.assertEqual(len(candidates), 3)
        self.assertEqual(
            [candidate.destination for candidate in candidates],
            [(0, 1), (1, 1), (1, 0)],
        )
        self.assertTrue(all(candidate.origin == (0, 0) for candidate in candidates))

    def test_illegal_candidate_move_raises(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board(pos=(0, 0))))

        for direction in ("N", "W", "NW"):
            with self.subTest(direction=direction):
                with self.assertRaises(ValueError):
                    analyzer.evaluate_move(direction)

    def test_out_of_bounds_position_raises(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        for position in ((-1, 0), (0, 9), (9, 9)):
            with self.subTest(position=position):
                with self.assertRaises(ValueError):
                    analyzer.local_mobility(position)
                with self.assertRaises(ValueError):
                    analyzer.evaluate_move("N", position)


class DeadEndDetectionTests(unittest.TestCase):
    """Zero/one exits, corridors, constraints, and trap signals."""

    def test_zero_exit_position_is_a_dead_end(self) -> None:
        board = make_board(
            pos=(0, 0),
            obstacles={(0, 1), (1, 0), (1, 1)},
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        dead_end = analyzer.dead_end()

        self.assertIsInstance(dead_end, DeadEndAnalysis)
        self.assertEqual(dead_end.exit_count, 0)
        self.assertEqual(dead_end.known_free_exit_count, 0)
        self.assertEqual(dead_end.unexplored_exit_count, 0)
        self.assertIs(dead_end.kind, DeadEndKind.DEAD_END)
        self.assertTrue(dead_end.is_dead_end)
        self.assertFalse(dead_end.is_near_dead_end)
        self.assertTrue(dead_end.is_dead_end_or_near)
        self.assertTrue(dead_end.is_constrained)
        self.assertFalse(dead_end.is_corridor)
        self.assertTrue(analyzer.analyze().potential_trap)

    def test_one_exit_position_is_a_near_dead_end(self) -> None:
        board = make_board(
            pos=(0, 0),
            obstacles={(1, 0), (1, 1)},
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        dead_end = analyzer.dead_end()
        assessment = analyzer.analyze()

        self.assertEqual(dead_end.exit_count, 1)
        self.assertEqual(dead_end.known_free_exit_count, 1)
        self.assertIs(dead_end.kind, DeadEndKind.NEAR_DEAD_END)
        self.assertTrue(dead_end.is_near_dead_end)
        self.assertTrue(dead_end.is_dead_end_or_near)
        self.assertFalse(dead_end.is_corridor)
        self.assertFalse(assessment.potential_trap)
        self.assertEqual(assessment.escape.max_onward_mobility, 2)

    def test_two_opposite_exits_form_a_straight_corridor(self) -> None:
        obstacles = tuple(
            (row, col) for row in (3, 5) for col in (3, 4, 5)
        )
        board = make_board(
            pos=(4, 4),
            obstacles=obstacles,
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        dead_end = analyzer.dead_end()

        self.assertEqual(dead_end.exit_count, 2)
        self.assertEqual(
            {move.direction for move in dead_end.exits},
            {"E", "W"},
        )
        self.assertIs(dead_end.kind, DeadEndKind.CONSTRAINED)
        self.assertTrue(dead_end.is_constrained)
        self.assertTrue(dead_end.is_corridor)
        self.assertFalse(dead_end.is_dead_end_or_near)

    def test_two_right_angle_exits_are_constrained_not_a_corridor(self) -> None:
        board = make_board(
            pos=(0, 0),
            obstacles={(1, 1)},
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        dead_end = analyzer.dead_end()

        self.assertEqual(dead_end.exit_count, 2)
        self.assertEqual(
            {move.direction for move in dead_end.exits},
            {"E", "S"},
        )
        self.assertIs(dead_end.kind, DeadEndKind.CONSTRAINED)
        self.assertTrue(dead_end.is_constrained)
        self.assertFalse(dead_end.is_corridor)

    def test_three_exits_are_open(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board(pos=(0, 0))))

        dead_end = analyzer.dead_end()

        self.assertEqual(dead_end.exit_count, 3)
        self.assertIs(dead_end.kind, DeadEndKind.OPEN)
        self.assertFalse(dead_end.is_constrained)
        self.assertFalse(dead_end.is_dead_end_or_near)

    def test_exits_into_unexplored_terrain_are_reported(self) -> None:
        board = make_board(pos=(0, 0), visited={(0, 0)})
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        dead_end = analyzer.dead_end()

        self.assertEqual(dead_end.exit_count, 3)
        self.assertEqual(dead_end.known_free_exit_count, 0)
        self.assertEqual(dead_end.unexplored_exit_count, 3)
        self.assertTrue(dead_end.has_only_unexplored_exits)
        self.assertIs(dead_end.kind, DeadEndKind.OPEN)

    def test_cul_de_sac_is_a_potential_trap(self) -> None:
        board = make_board(
            pos=(0, 0),
            obstacles={(1, 0), (1, 1), (0, 2), (1, 2)},
            visited={(0, 0), (0, 1)},
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        assessment = analyzer.analyze()

        self.assertTrue(assessment.is_near_dead_end)
        self.assertEqual(assessment.escape.route_count, 1)
        self.assertEqual(assessment.escape.max_onward_mobility, 0)
        self.assertTrue(assessment.escape.only_constricted_escapes)
        self.assertTrue(assessment.potential_trap)

    def test_multiple_exits_can_still_collapse_into_cul_de_sacs(self) -> None:
        obstacles = {
            (3, 3), (3, 4), (3, 5),
            (5, 3), (5, 4), (5, 5),
            (3, 2), (4, 2), (5, 2),
            (3, 6), (4, 6), (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=tuple(obstacles),
            visited=all_cells() - obstacles,
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        assessment = analyzer.analyze()

        self.assertEqual(assessment.dead_end.exit_count, 2)
        self.assertTrue(assessment.is_corridor)
        self.assertEqual(assessment.escape.route_count, 2)
        self.assertEqual(assessment.escape.max_onward_mobility, 0)
        self.assertEqual(len(assessment.escape.constricted_routes), 2)
        self.assertTrue(assessment.escape.has_sharp_mobility_drop)
        self.assertTrue(assessment.is_constrained)
        self.assertTrue(assessment.potential_trap)


class EscapeAnalysisTests(unittest.TestCase):
    """Reachable area, exploration policies, and mobility decay."""

    def test_open_board_exposes_full_known_free_area(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        escape = analyzer.escape()

        self.assertIsInstance(escape, EscapeAnalysis)
        self.assertEqual(escape.known_free_area, 81)
        self.assertEqual(escape.optimistic_area, 81)
        self.assertEqual(escape.reachable_unexplored, 0)
        self.assertEqual(escape.exploration_gain, 0)
        self.assertEqual(escape.selected_area, 81)
        self.assertEqual(escape.route_count, 8)
        self.assertEqual(escape.onward_mobilities, (7,) * 8)
        self.assertEqual(escape.max_onward_mobility, 7)
        self.assertEqual(escape.min_onward_mobility, 7)
        self.assertEqual(escape.constricted_routes, ())
        self.assertTrue(escape.can_maneuver)
        self.assertFalse(escape.only_constricted_escapes)
        self.assertFalse(escape.has_sharp_mobility_drop)

    def test_corner_routes_have_less_onward_room(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board(pos=(0, 0))))

        escape = analyzer.escape()

        self.assertEqual(escape.known_free_area, 81)
        self.assertEqual(escape.route_count, 3)
        self.assertEqual(escape.onward_mobilities, (4, 7, 4))
        self.assertEqual(escape.max_onward_mobility, 7)
        self.assertEqual(escape.min_onward_mobility, 4)
        self.assertTrue(escape.can_maneuver)

    def test_conservative_policy_does_not_count_unexplored_area(self) -> None:
        board = make_board(visited={(4, 4)})
        analyzer = SurvivalAnalyzer(
            BoardAnalyzer(board),
            policy=ExplorationPolicy.CONSERVATIVE,
        )

        escape = analyzer.escape()

        self.assertEqual(escape.policy, ExplorationPolicy.CONSERVATIVE)
        self.assertEqual(escape.known_free_area, 1)
        self.assertEqual(escape.optimistic_area, 81)
        self.assertEqual(escape.reachable_unexplored, 80)
        self.assertEqual(escape.exploration_gain, 80)
        self.assertEqual(escape.selected_area, 1)

    def test_optimistic_policy_selects_exploratory_area(self) -> None:
        board = make_board(visited={(4, 4)})
        analyzer = SurvivalAnalyzer(
            BoardAnalyzer(board),
            policy=ExplorationPolicy.OPTIMISTIC,
        )

        escape = analyzer.escape()

        self.assertEqual(escape.policy, ExplorationPolicy.OPTIMISTIC)
        self.assertEqual(escape.known_free_area, 1)
        self.assertEqual(escape.optimistic_area, 81)
        self.assertEqual(escape.selected_area, 81)
        self.assertEqual(escape.reachable_unexplored, 80)

    def test_obstacle_wall_limits_known_free_area(self) -> None:
        wall = {(row, 4) for row in range(9)}
        board = make_board(
            pos=(0, 0),
            obstacles=tuple(wall),
            visited=all_cells() - wall,
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        escape = analyzer.escape()

        self.assertEqual(escape.known_free_area, 36)
        self.assertEqual(escape.optimistic_area, 36)
        self.assertEqual(escape.reachable_unexplored, 0)

    def test_trail_wall_limits_known_free_area(self) -> None:
        wall = {(row, 4) for row in range(9)}
        board = make_board(
            pos=(0, 0),
            trails=tuple(wall),
            visited=all_cells() - wall,
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        escape = analyzer.escape()

        self.assertEqual(escape.known_free_area, 36)
        self.assertEqual(escape.optimistic_area, 36)
        self.assertEqual(escape.reachable_unexplored, 0)

    def test_unexplored_escape_routes_are_exposed(self) -> None:
        board = make_board(visited={(4, 4)})
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        escape = analyzer.escape()

        self.assertEqual(escape.route_count, 8)
        self.assertTrue(all(route.is_unexplored for route in escape.routes))
        self.assertEqual(escape.reachable_unexplored, 80)

    def test_rapid_mobility_decrease_is_detected(self) -> None:
        obstacles = {
            (3, 3), (3, 4), (3, 5),
            (5, 3), (5, 4), (5, 5),
            (3, 2), (4, 2), (5, 2),
            (3, 6), (4, 6), (5, 6),
        }
        board = make_board(
            pos=(4, 4),
            obstacles=tuple(obstacles),
            visited=all_cells() - obstacles,
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        escape = analyzer.escape()

        self.assertEqual(escape.route_count, 2)
        self.assertEqual(escape.onward_mobilities, (0, 0))
        self.assertEqual(escape.max_onward_mobility, 0)
        self.assertEqual(escape.min_onward_mobility, 0)
        self.assertEqual(len(escape.constricted_routes), 2)
        self.assertFalse(escape.can_maneuver)
        self.assertTrue(escape.only_constricted_escapes)
        self.assertTrue(escape.has_sharp_mobility_drop)


class SurvivalAssessmentTests(unittest.TestCase):
    """Combined structured assessment and policy-aware trap indicators."""

    def test_open_position_exposes_structured_information(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        assessment = analyzer.analyze()

        self.assertIsInstance(assessment, SurvivalAssessment)
        self.assertEqual(assessment.position, (4, 4))
        self.assertEqual(assessment.policy, ExplorationPolicy.CONSERVATIVE)
        self.assertIsInstance(assessment.mobility, LocalMobility)
        self.assertIsInstance(assessment.dead_end, DeadEndAnalysis)
        self.assertIsInstance(assessment.escape, EscapeAnalysis)
        self.assertIsInstance(assessment.uncertainty, Uncertainty)

        self.assertEqual(assessment.exit_count, 8)
        self.assertEqual(assessment.known_free_area, 81)
        self.assertEqual(assessment.optimistic_area, 81)
        self.assertEqual(assessment.reachable_space, 81)
        self.assertEqual(assessment.uncertainty.unexplored_exits, 0)
        self.assertEqual(assessment.uncertainty.unexplored_fraction, 0.0)
        self.assertTrue(assessment.uncertainty.is_certain)
        self.assertFalse(assessment.is_dead_end)
        self.assertFalse(assessment.is_near_dead_end)
        self.assertFalse(assessment.is_corridor)
        self.assertFalse(assessment.is_constrained)
        self.assertFalse(assessment.potential_trap)

    def test_policy_changes_selected_reachable_space(self) -> None:
        board = make_board(visited={(4, 4)})
        conservative = SurvivalAnalyzer(
            BoardAnalyzer(board),
            policy=ExplorationPolicy.CONSERVATIVE,
        ).analyze()
        optimistic = SurvivalAnalyzer(
            BoardAnalyzer(board),
            policy=ExplorationPolicy.OPTIMISTIC,
        ).analyze()

        self.assertEqual(conservative.known_free_area, 1)
        self.assertEqual(optimistic.known_free_area, 1)
        self.assertEqual(conservative.optimistic_area, 81)
        self.assertEqual(optimistic.optimistic_area, 81)
        self.assertEqual(conservative.reachable_space, 1)
        self.assertEqual(optimistic.reachable_space, 81)

        self.assertEqual(conservative.uncertainty.unexplored_exits, 8)
        self.assertEqual(conservative.uncertainty.reachable_unexplored, 80)
        self.assertEqual(conservative.uncertainty.reachable_known_free, 1)
        self.assertEqual(conservative.uncertainty.total_space, 81)
        self.assertAlmostEqual(
            conservative.uncertainty.unexplored_fraction, 80 / 81
        )
        self.assertFalse(conservative.uncertainty.is_certain)

        self.assertTrue(conservative.potential_trap)
        self.assertFalse(optimistic.potential_trap)

    def test_defaults_to_board_position(self) -> None:
        board = fully_open_board(pos=(2, 6))
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        assessment = analyzer.analyze()

        self.assertEqual(assessment.position, (2, 6))
        self.assertEqual(assessment.mobility.position, (2, 6))

    def test_out_of_bounds_position_raises(self) -> None:
        analyzer = SurvivalAnalyzer(BoardAnalyzer(fully_open_board()))

        for position in ((-1, 0), (0, -1), (9, 0), (0, 9)):
            with self.subTest(position=position):
                with self.assertRaises(ValueError):
                    analyzer.analyze(position)

    def test_enclosed_chamber_has_small_bounded_area(self) -> None:
        chamber = {(0, 0), (0, 1), (1, 0), (1, 1)}
        obstacles = {(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)}
        board = make_board(
            pos=(0, 0),
            obstacles=tuple(obstacles),
            visited=chamber,
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        assessment = analyzer.analyze()

        self.assertEqual(assessment.mobility.move_count, 3)
        self.assertEqual(assessment.dead_end.exit_count, 3)
        self.assertIs(assessment.dead_end.kind, DeadEndKind.OPEN)
        self.assertEqual(assessment.known_free_area, 4)
        self.assertEqual(assessment.optimistic_area, 4)
        self.assertEqual(assessment.escape.reachable_unexplored, 0)
        self.assertTrue(assessment.uncertainty.is_certain)
        self.assertTrue(assessment.escape.can_maneuver)
        self.assertFalse(assessment.potential_trap)

    def test_position_with_multiple_escape_options(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(5, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
            visited=all_cells(),
        )
        analyzer = SurvivalAnalyzer(BoardAnalyzer(board))

        assessment = analyzer.analyze()

        self.assertEqual(assessment.exit_count, 5)
        self.assertEqual(assessment.escape.route_count, 5)
        self.assertTrue(assessment.escape.can_maneuver)
        self.assertGreaterEqual(assessment.escape.max_onward_mobility, 2)
        self.assertFalse(assessment.potential_trap)
        self.assertFalse(assessment.is_constrained)

    def test_assessment_is_deterministic(self) -> None:
        board = make_board(
            pos=(2, 3),
            opp=(1, 1),
            obstacles={(2, 4), (3, 3)},
            trails={(2, 2)},
            visited=all_cells(),
        )
        first = SurvivalAnalyzer(BoardAnalyzer(board)).analyze()
        second = SurvivalAnalyzer(BoardAnalyzer(board)).analyze()

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
