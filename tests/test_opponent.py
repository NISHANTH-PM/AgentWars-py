"""Tests for :mod:`strategy.opponent`."""

from __future__ import annotations

import unittest

from client import DIRECTIONS, BoardState
from core.board_analysis import CellClass
from strategy.opponent import (
    MovementRecord,
    MovementSummary,
    OpponentEstimate,
    OpponentModel,
    OpponentMove,
    OpponentObservation,
    OpponentSnapshot,
    Visibility,
)


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    opp_last_seen: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] = (),
    trails: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] = (),
    turn: int = 0,
) -> BoardState:
    """Construct a controlled ``BoardState`` for opponent-model tests."""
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


class VisibilityTests(unittest.TestCase):
    """Visible, stale, and unknown opponent states."""

    def test_unknown_before_first_observation(self) -> None:
        model = OpponentModel()

        snapshot = model.snapshot()

        self.assertIsInstance(snapshot, OpponentSnapshot)
        self.assertFalse(snapshot.visible)
        self.assertIs(snapshot.visibility, Visibility.UNKNOWN)
        self.assertIsNone(snapshot.position)
        self.assertIsNone(snapshot.last_seen)
        self.assertIsNone(snapshot.last_seen_turn)
        self.assertIsNone(snapshot.turns_since_seen)
        self.assertIsNone(snapshot.anchor)

    def test_visible_opponent(self) -> None:
        board = make_board(opp=(3, 3), turn=5)
        model = OpponentModel()

        snapshot = model.observe(board)

        self.assertTrue(snapshot.visible)
        self.assertIs(snapshot.visibility, Visibility.VISIBLE)
        self.assertEqual(snapshot.position, (3, 3))
        self.assertEqual(snapshot.last_seen, (3, 3))
        self.assertEqual(snapshot.last_seen_turn, 5)
        self.assertEqual(snapshot.turns_since_seen, 0)
        self.assertEqual(snapshot.anchor, (3, 3))
        self.assertEqual(snapshot.turn, 5)

    def test_opponent_disappearing_from_vision(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(3, 3), turn=1)
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (3, 3)
        board.turn = 2
        snapshot = model.observe(board)

        self.assertFalse(snapshot.visible)
        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertIsNone(snapshot.position)
        self.assertEqual(snapshot.last_seen, (3, 3))
        self.assertEqual(snapshot.last_seen_turn, 1)
        self.assertEqual(snapshot.turns_since_seen, 1)
        self.assertEqual(snapshot.anchor, (3, 3))

    def test_last_seen_seeded_from_board_start_position(self) -> None:
        board = make_board(opp=None, opp_last_seen=(2, 2), turn=0)
        model = OpponentModel()

        snapshot = model.observe(board)

        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertEqual(snapshot.last_seen, (2, 2))
        self.assertEqual(snapshot.last_seen_turn, 0)
        self.assertEqual(snapshot.turns_since_seen, 0)

    def test_seeded_last_seen_becomes_staler(self) -> None:
        board = make_board(opp=None, opp_last_seen=(2, 2), turn=0)
        model = OpponentModel()
        model.observe(board)

        board.turn = 4
        snapshot = model.observe(board)

        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertEqual(snapshot.last_seen, (2, 2))
        self.assertEqual(snapshot.last_seen_turn, 0)
        self.assertEqual(snapshot.turns_since_seen, 4)

    def test_visible_observation_updates_stale_last_seen(self) -> None:
        board = make_board(opp=None, opp_last_seen=(2, 2), turn=0)
        model = OpponentModel()
        model.observe(board)

        board.opp = (6, 6)
        board.opp_last_seen = (6, 6)
        board.turn = 3
        snapshot = model.observe(board)

        self.assertIs(snapshot.visibility, Visibility.VISIBLE)
        self.assertEqual(snapshot.position, (6, 6))
        self.assertEqual(snapshot.last_seen, (6, 6))
        self.assertEqual(snapshot.last_seen_turn, 3)
        self.assertEqual(snapshot.turns_since_seen, 0)

    def test_negative_turn_is_rejected(self) -> None:
        model = OpponentModel()

        with self.assertRaises(ValueError):
            model.observe(make_board(), turn=-1)

    def test_explicit_turn_overrides_board_turn(self) -> None:
        board = make_board(opp=(4, 4), turn=1)
        model = OpponentModel()

        snapshot = model.observe(board, turn=9)

        self.assertEqual(snapshot.turn, 9)
        self.assertEqual(snapshot.last_seen_turn, 9)


class MovementEstimationTests(unittest.TestCase):
    """Candidate next positions and their board constraints."""

    def test_visible_interior_opponent_has_eight_candidates(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)

        self.assertEqual(len(moves), 8)
        self.assertEqual({move.direction for move in moves}, set(DIRECTIONS))
        self.assertEqual(
            {move.destination for move in moves},
            {
                (3, 3),
                (3, 4),
                (3, 5),
                (4, 3),
                (4, 5),
                (5, 3),
                (5, 4),
                (5, 5),
            },
        )
        self.assertTrue(all(isinstance(move, OpponentMove) for move in moves))

    def test_candidates_are_based_on_last_seen_when_stale(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        model = OpponentModel()
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (4, 4)
        board.turn = 2
        snapshot = model.observe(board)
        moves = model.possible_moves(board)

        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertEqual(len(moves), 8)
        self.assertIn((3, 4), {move.destination for move in moves})

    def test_no_known_opponent_has_no_candidates(self) -> None:
        board = make_board(pos=(4, 4), opp=None, opp_last_seen=None)
        model = OpponentModel()

        self.assertIs(model.snapshot().visibility, Visibility.UNKNOWN)
        self.assertEqual(model.possible_moves(board), ())

    def test_board_boundaries_clip_candidates(self) -> None:
        board = make_board(pos=(4, 4), opp=(0, 0), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)

        self.assertEqual(
            {move.direction for move in moves},
            {"E", "SE", "S"},
        )
        self.assertEqual(
            {move.destination for move in moves},
            {(0, 1), (1, 1), (1, 0)},
        )

    def test_opposite_corner_boundaries(self) -> None:
        board = make_board(pos=(4, 4), opp=(8, 8), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)

        self.assertEqual(
            {move.direction for move in moves},
            {"N", "NW", "W"},
        )

    def test_obstacles_and_trails_block_candidates(self) -> None:
        board = make_board(
            pos=(0, 0),
            opp=(4, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
            turn=1,
        )
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)
        directions = {move.direction for move in moves}
        destinations = {move.destination for move in moves}

        self.assertNotIn("N", directions)
        self.assertNotIn("E", directions)
        self.assertNotIn((3, 4), destinations)
        self.assertNotIn((4, 5), destinations)
        self.assertIn("S", directions)
        self.assertIn("W", directions)

    def test_visible_agent_position_is_excluded(self) -> None:
        board = make_board(pos=(5, 4), opp=(4, 4), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)

        self.assertNotIn("S", {move.direction for move in moves})
        self.assertNotIn((5, 4), {move.destination for move in moves})
        self.assertTrue(
            all(not move.from_stale_information for move in moves)
        )

    def test_stale_agent_position_is_not_automatically_excluded(self) -> None:
        board = make_board(pos=(5, 4), opp=(4, 4), turn=1)
        model = OpponentModel()
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (4, 4)
        board.turn = 2
        snapshot = model.observe(board)
        moves = model.possible_moves(board)

        self.assertIs(snapshot.visibility, Visibility.STALE)
        self.assertIn((5, 4), {move.destination for move in moves})
        own_cell = next(
            move for move in moves if move.destination == (5, 4)
        )
        self.assertTrue(own_cell.from_stale_information)
        self.assertTrue(own_cell.is_stale_estimate)
        self.assertTrue(
            all(move.from_stale_information for move in moves)
        )

    def test_stale_candidates_still_respect_known_constraints(self) -> None:
        board = make_board(
            pos=(5, 4),
            opp=(4, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
            turn=1,
        )
        model = OpponentModel()
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (4, 4)
        board.turn = 2
        model.observe(board)
        moves = {move.direction: move for move in model.possible_moves(board)}

        self.assertNotIn("N", moves)
        self.assertNotIn("E", moves)
        self.assertIn("S", moves)
        self.assertEqual(moves["S"].destination, (5, 4))
        self.assertTrue(moves["S"].from_stale_information)

    def test_unexplored_cells_are_candidates(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = model.possible_moves(board)

        self.assertEqual(len(moves), 8)
        self.assertTrue(
            all(move.terrain is CellClass.UNEXPLORED for move in moves)
        )
        self.assertTrue(all(move.is_unexplored for move in moves))

    def test_remembered_free_cells_are_marked_known_free(self) -> None:
        board = make_board(
            pos=(0, 0),
            opp=(4, 4),
            visited={(3, 4), (4, 5)},
            turn=1,
        )
        model = OpponentModel()
        model.observe(board)

        moves = {move.direction: move for move in model.possible_moves(board)}

        self.assertIs(moves["N"].terrain, CellClass.KNOWN_FREE)
        self.assertIs(moves["E"].terrain, CellClass.KNOWN_FREE)
        self.assertFalse(moves["N"].is_unexplored)

    def test_current_vision_flag_distinguishes_fog(self) -> None:
        board = make_board(pos=(4, 4), opp=(4, 6), turn=1)
        model = OpponentModel()
        model.observe(board)

        moves = {move.direction: move for move in model.possible_moves(board)}

        self.assertTrue(moves["W"].in_current_vision)  # (4, 5)
        self.assertFalse(moves["E"].in_current_vision)  # (4, 7)

    def test_candidates_are_deterministic(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        first = OpponentModel()
        second = OpponentModel()
        first.observe(board)
        second.observe(board)

        self.assertEqual(
            first.possible_moves(board),
            second.possible_moves(board),
        )


class MovementHistoryTests(unittest.TestCase):
    """Observed movement recording and compact aggregation."""

    def test_single_turn_move_is_recorded(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = (5, 4)
        board.opp_last_seen = (5, 4)
        board.turn = 2
        model.observe(board)
        summary = model.movement_summary()

        self.assertIsInstance(summary, MovementSummary)
        self.assertEqual(summary.visible_observations, 2)
        self.assertEqual(summary.recorded_moves, 1)
        self.assertEqual(summary.direction_counts["S"], 1)
        self.assertEqual(summary.last_direction, "S")
        record = summary.last_move
        self.assertIsInstance(record, MovementRecord)
        self.assertEqual(record.start, (4, 4))
        self.assertEqual(record.end, (5, 4))
        self.assertEqual(record.direction, "S")
        self.assertEqual(record.elapsed_turns, 1)
        self.assertTrue(record.moved)

    def test_staying_in_place_is_recorded_without_direction(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.turn = 2
        model.observe(board)
        summary = model.movement_summary()

        self.assertEqual(summary.recorded_moves, 1)
        self.assertEqual(summary.direction_counts["S"], 0)
        self.assertIsNone(summary.last_direction)
        self.assertIsNotNone(summary.last_move)
        self.assertFalse(summary.last_move.moved)

    def test_multi_turn_gap_has_no_inferred_direction(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = (5, 4)
        board.opp_last_seen = (5, 4)
        board.turn = 3
        model.observe(board)
        summary = model.movement_summary()

        self.assertEqual(summary.recorded_moves, 1)
        self.assertEqual(summary.direction_counts["S"], 0)
        self.assertIsNone(summary.last_move.direction)
        self.assertEqual(summary.last_move.elapsed_turns, 2)

    def test_gap_with_invisible_turn_still_records_net_transition(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = None
        board.turn = 2
        model.observe(board)

        board.opp = (5, 4)
        board.opp_last_seen = (5, 4)
        board.turn = 3
        model.observe(board)
        summary = model.movement_summary()

        self.assertEqual(summary.recorded_moves, 1)
        self.assertEqual(summary.last_move.start, (4, 4))
        self.assertEqual(summary.last_move.end, (5, 4))
        self.assertEqual(summary.last_move.elapsed_turns, 2)
        self.assertIsNone(summary.last_move.direction)

    def test_repeated_observation_is_idempotent(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)

        first = model.observe(board)
        second = model.observe(board)
        summary = model.movement_summary()

        self.assertEqual(first, second)
        self.assertEqual(summary.visible_observations, 1)
        self.assertEqual(summary.recorded_moves, 0)
        self.assertEqual(model.last_observation, OpponentObservation(1, (4, 4), True))

    def test_stale_observation_does_not_advance_last_seen_turn(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (4, 4)
        board.turn = 2
        snapshot = model.observe(board)

        self.assertEqual(snapshot.last_seen_turn, 1)
        self.assertEqual(snapshot.turns_since_seen, 1)
        self.assertEqual(model.movement_summary().recorded_moves, 0)

    def test_movements_property_returns_all_records(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = (5, 4)
        board.opp_last_seen = (5, 4)
        board.turn = 2
        model.observe(board)

        board.opp = (6, 4)
        board.opp_last_seen = (6, 4)
        board.turn = 3
        model.observe(board)

        movements = model.movements

        self.assertEqual(len(movements), 2)
        self.assertEqual(movements[0].direction, "S")
        self.assertEqual(movements[1].direction, "S")
        self.assertEqual(model.movement_summary().direction_counts["S"], 2)

    def test_direction_counts_include_zero_for_unobserved_directions(self) -> None:
        model = OpponentModel()

        counts = model.movement_summary().direction_counts

        self.assertEqual(set(counts), set(DIRECTIONS))
        self.assertTrue(all(count == 0 for count in counts.values()))


class EstimateTests(unittest.TestCase):
    """End-to-end estimate construction and reset behaviour."""

    def test_estimate_combines_snapshot_moves_and_movement(self) -> None:
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        model = OpponentModel()

        estimate = model.estimate(board)

        self.assertIsInstance(estimate, OpponentEstimate)
        self.assertTrue(estimate.snapshot.visible)
        self.assertEqual(estimate.anchor, (4, 4))
        self.assertEqual(len(estimate.possible_moves), 8)
        self.assertEqual(
            estimate.possible_destinations,
            tuple(move.destination for move in estimate.possible_moves),
        )
        self.assertEqual(estimate.movement.visible_observations, 1)

    def test_estimate_reports_stale_information(self) -> None:
        model = OpponentModel()
        board = make_board(pos=(0, 0), opp=(4, 4), turn=1)
        model.observe(board)

        board.opp = None
        board.opp_last_seen = (4, 4)
        board.turn = 2
        estimate = model.estimate(board)

        self.assertFalse(estimate.snapshot.visible)
        self.assertIs(estimate.snapshot.visibility, Visibility.STALE)
        self.assertEqual(estimate.snapshot.turns_since_seen, 1)
        self.assertEqual(estimate.anchor, (4, 4))

    def test_reset_clears_observations_and_history(self) -> None:
        model = OpponentModel()
        board = make_board(opp=(4, 4), turn=1)
        model.observe(board)
        board.opp = (5, 4)
        board.opp_last_seen = (5, 4)
        board.turn = 2
        model.observe(board)

        model.reset()

        snapshot = model.snapshot()
        summary = model.movement_summary()
        self.assertIs(snapshot.visibility, Visibility.UNKNOWN)
        self.assertIsNone(snapshot.last_seen)
        self.assertIsNone(model.last_observation)
        self.assertEqual(model.movements, ())
        self.assertEqual(summary.visible_observations, 0)
        self.assertEqual(summary.recorded_moves, 0)
        self.assertEqual(summary.direction_counts["S"], 0)

    def test_estimate_is_deterministic(self) -> None:
        board = make_board(
            pos=(2, 2),
            opp=(4, 4),
            obstacles={(3, 4)},
            trails={(4, 5)},
            visited={(3, 3)},
            turn=7,
        )
        first = OpponentModel().estimate(board)
        second = OpponentModel().estimate(board)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
