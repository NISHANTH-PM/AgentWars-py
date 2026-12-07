"""Tests for :mod:`core.board_analysis`."""

from __future__ import annotations

import unittest

from client import BoardState
from core.board_analysis import (
    BoardAnalyzer,
    CellClass,
    LegalMove,
    PositionAnalysis,
)


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    opp_last_seen: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] = (),
    trails: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] = (),
) -> BoardState:
    """Construct a controlled ``BoardState`` for analysis tests."""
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


class CellClassificationTests(unittest.TestCase):
    """Coverage for all five cell categories and precedence."""

    def test_known_free_inside_visited_vision(self) -> None:
        board = make_board(visited={(4, 4), (2, 2)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((4, 4)), CellClass.KNOWN_FREE)
        self.assertIs(analyzer.classify((2, 2)), CellClass.KNOWN_FREE)

    def test_obstacle(self) -> None:
        board = make_board(obstacles={(1, 2)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((1, 2)), CellClass.OBSTACLE)

    def test_trail(self) -> None:
        board = make_board(trails={(6, 7)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((6, 7)), CellClass.TRAIL)

    def test_visible_opponent(self) -> None:
        board = make_board(opp=(3, 5), visited={(3, 5)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((3, 5)), CellClass.OPPONENT)

    def test_unexplored_outside_visited_vision(self) -> None:
        board = make_board(visited={(4, 4)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((0, 0)), CellClass.UNEXPLORED)
        self.assertIs(analyzer.classify((8, 8)), CellClass.UNEXPLORED)

    def test_visited_cell_overrides_unexplored(self) -> None:
        board = make_board(visited={(0, 0)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((0, 0)), CellClass.KNOWN_FREE)

    def test_obstacle_beats_known_free(self) -> None:
        board = make_board(obstacles={(2, 2)}, visited={(2, 2)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((2, 2)), CellClass.OBSTACLE)

    def test_trail_beats_known_free(self) -> None:
        board = make_board(trails={(2, 2)}, visited={(2, 2)})
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((2, 2)), CellClass.TRAIL)

    def test_opponent_beats_trail(self) -> None:
        board = make_board(
            opp=(2, 2),
            trails={(2, 2)},
            visited={(2, 2)},
        )
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((2, 2)), CellClass.OPPONENT)

    def test_last_seen_opponent_is_not_current_opponent(self) -> None:
        board = make_board(opp_last_seen=(1, 1))
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((1, 1)), CellClass.UNEXPLORED)

    def test_known_status_outside_vision_is_respected(self) -> None:
        board = make_board(
            obstacles={(0, 8)},
            trails={(8, 0)},
        )
        analyzer = BoardAnalyzer(board)

        self.assertIs(analyzer.classify((0, 8)), CellClass.OBSTACLE)
        self.assertIs(analyzer.classify((8, 0)), CellClass.TRAIL)


class BoundaryTests(unittest.TestCase):
    """Coordinates at and beyond the board limits."""

    def test_classify_rejects_out_of_bounds(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        for coord in ((-1, 0), (0, -1), (9, 0), (0, 9), (9, 9)):
            with self.subTest(coord=coord):
                with self.assertRaises(ValueError):
                    analyzer.classify(coord)

    def test_neighbors_rejects_out_of_bounds_start(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        with self.assertRaises(ValueError):
            analyzer.neighbors((-1, 4))

    def test_legal_moves_rejects_out_of_bounds_start(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        with self.assertRaises(ValueError):
            analyzer.legal_moves((4, 9))

    def test_corner_has_three_neighbors(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        self.assertEqual(
            set(analyzer.neighbors((0, 0))),
            {(0, 1), (1, 0), (1, 1)},
        )
        self.assertEqual(
            set(analyzer.neighbors((8, 8))),
            {(8, 7), (7, 8), (7, 7)},
        )

    def test_edge_has_five_neighbors(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        self.assertEqual(
            set(analyzer.neighbors((0, 4))),
            {(0, 3), (0, 5), (1, 3), (1, 4), (1, 5)},
        )
        self.assertEqual(
            set(analyzer.neighbors((4, 8))),
            {(3, 7), (3, 8), (4, 7), (5, 7), (5, 8)},
        )

    def test_interior_has_eight_neighbors(self) -> None:
        analyzer = BoardAnalyzer(make_board())

        self.assertEqual(len(analyzer.neighbors((4, 4))), 8)

    def test_corner_legal_moves_are_clipped(self) -> None:
        analyzer = BoardAnalyzer(make_board(pos=(0, 0)))

        self.assertEqual(
            analyzer.legal_moves(),
            (
                LegalMove("E", (0, 1)),
                LegalMove("SE", (1, 1)),
                LegalMove("S", (1, 0)),
            ),
        )

    def test_edge_legal_moves_are_clipped(self) -> None:
        analyzer = BoardAnalyzer(make_board(pos=(0, 4)))

        self.assertEqual(
            {move.direction for move in analyzer.legal_moves()},
            {"E", "SE", "S", "SW", "W"},
        )


class KnownFreeAndUnexploredNeighborTests(unittest.TestCase):
    """Neighbour filters and their interaction with occupancy sets."""

    def setUp(self) -> None:
        self.board = make_board(
            pos=(4, 4),
            opp=(5, 4),
            obstacles={(3, 5)},
            trails={(4, 5)},
            visited={(4, 4), (3, 4), (5, 4)},
        )
        self.analyzer = BoardAnalyzer(self.board)

    def test_known_free_neighbors(self) -> None:
        self.assertEqual(
            set(self.analyzer.known_free_neighbors()),
            {(3, 4)},
        )

    def test_unexplored_neighbors(self) -> None:
        self.assertEqual(
            set(self.analyzer.unexplored_neighbors()),
            {(3, 3), (4, 3), (5, 3), (5, 5)},
        )

    def test_occupied_and_unexplored_neighbors_are_disjoint(self) -> None:
        known_free = set(self.analyzer.known_free_neighbors())
        unexplored = set(self.analyzer.unexplored_neighbors())

        self.assertTrue(known_free.isdisjoint(unexplored))
        self.assertNotIn((3, 5), known_free)  # obstacle
        self.assertNotIn((4, 5), known_free)  # trail
        self.assertNotIn((5, 4), known_free)  # opponent

    def test_corner_known_free_neighbors(self) -> None:
        board = make_board(
            pos=(0, 0),
            visited={(0, 0), (0, 1), (1, 0), (1, 1)},
            obstacles={(1, 1)},
        )
        analyzer = BoardAnalyzer(board)

        self.assertEqual(
            set(analyzer.known_free_neighbors((0, 0))),
            {(0, 1), (1, 0)},
        )
        self.assertEqual(analyzer.unexplored_neighbors((0, 0)), ())


class LegalMovementTests(unittest.TestCase):
    """Legal move destinations must match the client's movement rules."""

    def test_empty_interior_position_has_eight_moves(self) -> None:
        analyzer = BoardAnalyzer(make_board(pos=(4, 4)))

        moves = analyzer.legal_moves()

        self.assertEqual(len(moves), 8)
        self.assertEqual(
            {move.destination for move in moves},
            set(analyzer.neighbors((4, 4))),
        )

    def test_obstacle_and_trail_block_movement(self) -> None:
        board = make_board(
            pos=(4, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
        )
        analyzer = BoardAnalyzer(board)

        moves = analyzer.legal_moves()

        self.assertNotIn("N", {move.direction for move in moves})
        self.assertNotIn("E", {move.direction for move in moves})
        self.assertNotIn((3, 4), analyzer.legal_destinations())
        self.assertNotIn((4, 5), analyzer.legal_destinations())

    def test_visible_opponent_blocks_movement(self) -> None:
        board = make_board(pos=(4, 4), opp=(5, 4))
        analyzer = BoardAnalyzer(board)

        moves = analyzer.legal_moves()

        self.assertNotIn("S", {move.direction for move in moves})
        self.assertNotIn((5, 4), analyzer.legal_destinations())

    def test_destinations_match_simulate_move(self) -> None:
        board = make_board(
            pos=(3, 3),
            obstacles={(2, 2), (4, 4)},
            trails={(3, 2)},
            opp=(2, 3),
            visited={(3, 3), (2, 3), (3, 4)},
        )
        analyzer = BoardAnalyzer(board)

        for move in analyzer.legal_moves():
            with self.subTest(direction=move.direction):
                self.assertEqual(
                    board.simulate_move(move.direction),
                    move.destination,
                )
                self.assertTrue(board.is_legal_move(move.direction))

    def test_destinations_from_explicit_coordinate(self) -> None:
        analyzer = BoardAnalyzer(make_board(pos=(4, 4)))

        moves = analyzer.legal_moves((0, 0))

        self.assertEqual(
            moves,
            (
                LegalMove("E", (0, 1)),
                LegalMove("SE", (1, 1)),
                LegalMove("S", (1, 0)),
            ),
        )

    def test_stale_last_seen_does_not_block_movement(self) -> None:
        board = make_board(pos=(4, 4), opp_last_seen=(4, 5), opp=None)
        analyzer = BoardAnalyzer(board)

        self.assertIn("E", {move.direction for move in analyzer.legal_moves()})


class AnalysisResultTests(unittest.TestCase):
    """Typed result structures and whole-board classification."""

    def test_position_analysis_contents(self) -> None:
        board = make_board(
            pos=(4, 4),
            opp=(5, 4),
            obstacles={(3, 5)},
            trails={(4, 5)},
            visited={(4, 4), (3, 4), (5, 4)},
        )
        analyzer = BoardAnalyzer(board)

        result = analyzer.analyze_position()

        self.assertIsInstance(result, PositionAnalysis)
        self.assertEqual(result.position, (4, 4))
        self.assertEqual(len(result.neighbors), 8)
        self.assertEqual(set(result.known_free_neighbors), {(3, 4)})
        self.assertEqual(
            set(result.unexplored_neighbors),
            {(3, 3), (4, 3), (5, 3), (5, 5)},
        )
        self.assertEqual(
            result.legal_destinations,
            tuple(move.destination for move in result.legal_moves),
        )
        self.assertNotIn((5, 4), result.legal_destinations)

    def test_position_analysis_is_frozen(self) -> None:
        result = BoardAnalyzer(make_board()).analyze_position()

        with self.assertRaises(AttributeError):
            result.position = (0, 0)  # type: ignore[misc]

    def test_classify_all_covers_the_board(self) -> None:
        board = make_board(
            obstacles={(0, 0)},
            trails={(8, 8)},
            opp=(4, 4),
            visited={(4, 4)},
        )
        analyzer = BoardAnalyzer(board)

        classes = analyzer.classify_all()

        self.assertEqual(len(classes), 81)
        self.assertIs(classes[(0, 0)], CellClass.OBSTACLE)
        self.assertIs(classes[(8, 8)], CellClass.TRAIL)
        self.assertIs(classes[(4, 4)], CellClass.OPPONENT)
        self.assertIs(classes[(0, 8)], CellClass.UNEXPLORED)
        self.assertTrue(all(isinstance(key, tuple) for key in classes))

    def test_default_position_uses_board_pos(self) -> None:
        board = make_board(pos=(2, 6))
        analyzer = BoardAnalyzer(board)

        result = analyzer.analyze_position()

        self.assertEqual(result.position, (2, 6))
        self.assertEqual(result.neighbors, analyzer.neighbors((2, 6)))


if __name__ == "__main__":
    unittest.main()
