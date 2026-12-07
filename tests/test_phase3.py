"""Focused tests for Phase 3 improvements.

Covers active-bomb danger awareness, opponent-aware territory competition,
and the safer runtime fallback. Each test targets one behaviour and avoids
re-testing existing contracts.
"""

from __future__ import annotations

import unittest

import play
from client import BoardState, PlacedBomb
from core.decision_types import RiskIndicator
from strategy.movement import MovementEvaluator, bomb_danger_at
from strategy.opponent import OpponentSnapshot, Visibility


def all_cells() -> set[tuple[int, int]]:
    """Return every coordinate on the 9x9 board."""
    return {(row, col) for row in range(9) for col in range(9)}


def make_board(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    obstacles: tuple[tuple[int, int], ...] = (),
    visited: tuple[tuple[int, int], ...] | set[tuple[int, int]] = (),
    placed: PlacedBomb | None = None,
    turn: int = 0,
) -> BoardState:
    """Construct a controlled ``BoardState`` for Phase 3 tests."""
    board = BoardState(size=9, pos=pos, opp=opp, turn=turn, placed=placed)
    board.obstacles.update(obstacles)
    board.visited_vision.update(visited)
    return board


def by_direction(results):
    """Index evaluation results by candidate direction."""
    return {result.candidate.direction: result for result in results}


def visible(position: tuple[int, int]) -> OpponentSnapshot:
    """Build a snapshot for a currently visible opponent."""
    return OpponentSnapshot(
        turn=1,
        position=position,
        last_seen=position,
        last_seen_turn=1,
        turns_since_seen=0,
    )


def stale(position: tuple[int, int]) -> OpponentSnapshot:
    """Build a snapshot for a stale (not currently visible) opponent."""
    return OpponentSnapshot(
        turn=5,
        position=None,
        last_seen=position,
        last_seen_turn=2,
        turns_since_seen=3,
    )


class BombDangerTimingTests(unittest.TestCase):
    """Blast coverage and detonation timing for an active placed bomb."""

    def test_imminent_bomb_penalizes_center_destination(self) -> None:
        board = make_board(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=0, cd=2),
            visited=all_cells(),
        )

        results = by_direction(MovementEvaluator().evaluate_all(board))

        east = results["E"]  # destination (4, 5) is the blast centre (2 steps out)
        self.assertTrue(east.metadata["bomb_danger"])
        self.assertIn(RiskIndicator.BOMB_DANGER, east.risk_flags)
        self.assertEqual(east.metadata["bomb_position"], (4, 5))
        self.assertEqual(east.metadata["bomb_turns_until"], 2)
        self.assertLess(east.final_score, results["W"].final_score)

    def test_distant_countdown_leaves_blast_radius_safe(self) -> None:
        board = make_board(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=0, cd=5),
            visited=all_cells(),
        )

        results = by_direction(MovementEvaluator().evaluate_all(board))

        east = results["E"]
        self.assertFalse(east.metadata["bomb_danger"])
        self.assertNotIn(RiskIndicator.BOMB_DANGER, east.risk_flags)

    def test_unknown_countdown_is_treated_conservatively(self) -> None:
        board = make_board(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=0, cd=None),
            visited=all_cells(),
        )

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertTrue(result.metadata["bomb_danger"])
        self.assertIsNone(result.metadata["bomb_turns_until"])

    def test_edge_cell_is_safe_when_countdown_allows_escape(self) -> None:
        board = make_board(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=0, cd=2),
            visited=all_cells(),
        )

        # (3, 4) is an edge cell of the blast (one step from outside).
        self.assertFalse(bomb_danger_at(board, (3, 4)))

    def test_obstacles_do_not_stop_the_blast(self) -> None:
        board = make_board(
            pos=(4, 4),
            obstacles=((4, 6),),
            placed=PlacedBomb(pos=(4, 5), pt=0, cd=1),
            visited=all_cells() - {(4, 6)},
        )

        # (4, 6) holds an obstacle and is one step from safety, yet a
        # one-turn fuse still catches an agent that stops there: the blast
        # covers the cell regardless of the obstacle sitting on it.
        self.assertTrue(bomb_danger_at(board, (4, 6)))

    def test_no_bomb_means_no_danger(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertFalse(result.metadata["bomb_danger"])
        self.assertNotIn("bomb_position", result.metadata)


class OpponentTerritoryTests(unittest.TestCase):
    """Territory competition uses only reliable (visible) opponent data."""

    def test_visible_opponent_territory_is_measured_and_scored(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())
        snapshot = visible((0, 0))

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )["E"]

        self.assertIn("opponent_reachable_territory", result.metadata)
        own = result.metadata["territory_lower_bound"]
        opponent_territory = result.metadata["opponent_reachable_territory"]
        distance = result.measurements.opponent_distance
        proximity = 1.0 - min(distance, 8) / 8.0
        expected = max(
            -1.0,
            min(0.0, -proximity + (own - opponent_territory) / 81.0),
        )
        self.assertAlmostEqual(result.scores.opponent, expected)

    def test_stale_opponent_does_not_score_territory(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())

        result = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=stale((0, 0)))
        )["E"]

        self.assertNotIn("opponent_reachable_territory", result.metadata)
        self.assertIsNone(result.scores.opponent)
        self.assertIs(result.metadata["opponent_visibility"], "STALE")

    def test_unknown_opponent_does_not_score_territory(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())

        result = by_direction(MovementEvaluator().evaluate_all(board))["E"]

        self.assertNotIn("opponent_reachable_territory", result.metadata)
        self.assertIsNone(result.scores.opponent)

    def test_component_stays_in_penalty_range(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())
        snapshot = visible((0, 0))

        for result in MovementEvaluator().evaluate_all(board, opponent=snapshot):
            component = result.scores.opponent
            self.assertIsNotNone(component)
            self.assertLessEqual(component, 0.0)
            self.assertGreaterEqual(component, -1.0)

    def test_closer_opponent_is_not_rewarded(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())
        snapshot = visible((0, 4))

        results = by_direction(
            MovementEvaluator().evaluate_all(board, opponent=snapshot)
        )

        near = results["N"]  # destination (3, 4), distance 1
        far = results["S"]  # destination (5, 4), distance 3
        self.assertLess(near.scores.opponent, far.scores.opponent)


class SaferFallbackTests(unittest.TestCase):
    """The runtime fallback is safe, deterministic, and never invalid."""

    def test_unreachable_board_returns_deterministic_north(self) -> None:
        neighbours = [
            (4 + dr, 4 + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr, dc) != (0, 0)
        ]
        board = make_board(pos=(4, 4), obstacles=tuple(neighbours))
        self.assertEqual(board.legal_moves(), [])

        self.assertEqual(play._fallback_action(board).dir, "N")
        self.assertEqual(
            play._fallback_action(board), play._fallback_action(board)
        )

    def test_fallback_picks_legal_move(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())

        action = play._fallback_action(board)

        self.assertIn(action.dir, board.legal_moves())

    def test_fallback_avoids_dangerous_first_direction(self) -> None:
        board = make_board(
            pos=(4, 4),
            placed=PlacedBomb(pos=(3, 4), pt=0, cd=2),
            visited=all_cells(),
        )
        self.assertIn("N", board.legal_moves())
        self.assertTrue(bomb_danger_at(board, (3, 4)))

        action = play._fallback_action(board)

        self.assertNotEqual(action.dir, "N")

    def test_fallback_is_deterministic(self) -> None:
        board = make_board(pos=(2, 3), visited=all_cells())

        first = play._fallback_action(board)
        second = play._fallback_action(board)

        self.assertEqual(first, second)

    def test_fallback_does_not_mutate_board(self) -> None:
        board = make_board(pos=(4, 4), visited=all_cells())
        before = (
            set(board.trails),
            set(board.obstacles),
            board.pos,
            board.opp,
        )

        play._fallback_action(board)

        self.assertEqual(
            (set(board.trails), set(board.obstacles), board.pos, board.opp),
            before,
        )


if __name__ == "__main__":
    unittest.main()
